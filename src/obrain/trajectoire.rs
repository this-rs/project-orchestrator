//! The trajectories of the neural routing on obrain: what a session decided, step by step, what each
//! decision used and touched, and what it was worth. Reference: `src/neo4j/trajectory_store.rs`.
//!
//! # Layout (the Neo4j one)
//!
//! - `(:Trajectory)-[:CONTAINS]->(:TrajectoryNode)`, and each decision to the next: `NEXT_DECISION`, that a
//!   causal walk follows (`causes.rs`);
//! - `(:TrajectoryNode)-[:USED_TOOL {params_hash, duration_ms, success}]->(:ToolNode {tool_name, action})`,
//!   `(:TrajectoryNode)-[:TOUCHED_ENTITY {access_mode, relevance}]->(:TouchedNode {entity_type, entity_id})`;
//! - `(:Trajectory)-[:DURING_RUN]->(:ProtocolRun)`.
//!
//! The vector of a question and that of the context of a decision are one property each ([`QUESTION`],
//! [`CONTEXTE`]): see `vecteur.rs`. The properties of an import are read too.
//!
//! # Rules
//!
//! - **A trajectory is whole or absent**: a draft until its last decision. Opening deletes a draft with its
//!   decisions, and finishes a deletion.
//! - **The index holds what a list, a search and the statistics read**: the trajectories without their
//!   decisions, that are read from the engine with the one trajectory that is asked for.
//! - What opening could not read makes a list, a search, a count and the statistics refuse, by name, rather
//!   than answer without it.
//!
//! # Differences with the Neo4j adapter
//!
//! - A trajectory or a decision whose identifier is taken is refused; Neo4j writes a second one.
//! - A question without a direction (a null vector) is kept, and is near nothing.
//! - The order of a decision is on its node alone, and its delay too: Neo4j writes them on the edges as
//!   well, where nothing reads them.
//! - A tool or an entity that a deletion leaves without a link goes with it. A stop between the two leaves
//!   it there, and the next decision that uses it takes it up.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use neural_routing_core::error::Result as Reponse;
use neural_routing_core::RewardDistribution;
use neural_routing_runtime::{
    ToolUsage, TouchedEntity, Trajectory, TrajectoryFilter, TrajectoryNode, TrajectoryStats,
    TrajectoryStore,
};
use obrain_common::types::{NodeId, PropertyKey, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::task::{detacher, ecritures, supprimer_a_l_ouverture};
use super::trigger::creer_noeud;
use super::vecteur::{self, Embedding};
use super::vues::{en_nombre, texte, voisins};
use super::{etiquettes, trace, Ecriture, ObrainGraphStore, RapportOuverture};
use crate::graph::models::DistributionSummary;
use crate::neo4j::unsigned::unsigned;

const TRAJECTOIRE: &str = "Trajectory";
/// A decision, that a causal walk may start from.
pub(super) const DECISION: &str = "TrajectoryNode";
const OUTIL: &str = "ToolNode";
const ENTITE: &str = "TouchedNode";
const CONTIENT: &str = "CONTAINS";
const SUIVIE_DE: &str = "NEXT_DECISION";
const UTILISE: &str = "USED_TOOL";
const TOUCHE: &str = "TOUCHED_ENTITY";
const PENDANT: &str = "DURING_RUN";
const BROUILLON: &str = "_brouillon";
const SUPPRESSION: &str = "_suppression";
const QUESTION: &str = "_po_trajectory_embedding_v1";
const CONTEXTE: &str = "_po_trajectory_context_embedding_v1";

/// What a decision has a link to, besides the next one.
#[derive(Clone, Copy)]
enum Genre {
    Outil,
    Entite,
}

/// Its label, the two properties that name it, and the link.
type Forme = (&'static str, [&'static str; 2], &'static str);

/// The two names of a tool, or of an entity that was touched.
type Noms = [String; 2];

impl Genre {
    fn forme(self) -> Forme {
        match self {
            Self::Outil => (OUTIL, ["tool_name", "action"], UTILISE),
            Self::Entite => (ENTITE, ["entity_type", "entity_id"], TOUCHE),
        }
    }

    fn noms(self, db: &ObrainDB, noeud: NodeId) -> Noms {
        let (_, noms, _) = self.forme();
        noms.map(|nom| texte(db, noeud, nom).unwrap_or_default())
    }
}

fn proprietes(t: &Trajectory) -> Vec<(&'static str, Value)> {
    let run = t.protocol_run_id.map(|id| Value::from(id.to_string()));
    let siennes = [
        ("id", Value::from(t.id.to_string())),
        ("session_id", Value::from(t.session_id.clone())),
        ("total_reward", Value::from(t.total_reward)),
        ("step_count", entier(t.step_count as u64)),
        ("duration_ms", entier(t.duration_ms)),
        ("created_at", Value::from(t.created_at.to_rfc3339())),
        (QUESTION, vecteur::bloc(&t.query_embedding, String::new())),
    ];
    let run = run.map(|run| ("protocol_run_id", run));
    siennes.into_iter().chain(run).collect()
}

fn proprietes_de_decision(d: &TrajectoryNode) -> [(&'static str, Value); 11] {
    [
        ("id", Value::from(d.id.to_string())),
        ("action_type", Value::from(d.action_type.clone())),
        ("action_params", Value::from(d.action_params.to_string())),
        ("alternatives_count", entier(d.alternatives_count as u64)),
        ("chosen_index", entier(d.chosen_index as u64)),
        ("confidence", Value::from(d.confidence)),
        ("local_reward", Value::from(d.local_reward)),
        ("cumulative_reward", Value::from(d.cumulative_reward)),
        ("delta_ms", entier(d.delta_ms)),
        ("order_idx", entier(d.order as u64)),
        (CONTEXTE, vecteur::bloc(&d.context_embedding, String::new())),
    ]
}

fn entier(n: u64) -> Value {
    Value::from(i64::try_from(n).unwrap_or(i64::MAX))
}

/// What is written on a node, property by property.
struct Lue<'a> {
    db: &'a ObrainDB,
    noeud: NodeId,
}

impl Lue<'_> {
    fn valeur(&self, cle: &str) -> Option<Value> {
        let valeur = self.db.store();
        let valeur = valeur.get_node_property(self.noeud, &PropertyKey::new(cle));
        valeur.filter(|v| !matches!(v, Value::Null))
    }

    fn texte(&self, cle: &str) -> String {
        texte(self.db, self.noeud, cle).unwrap_or_default()
    }

    fn id(&self) -> Result<Uuid> {
        let id = self.texte("id");
        id.parse().map_err(|e| anyhow!("`id` « {id} » : {e}"))
    }

    fn nombre(&self, cle: &str) -> f64 {
        let valeur = self.valeur(cle);
        valeur.and_then(|v| en_nombre(&v)).unwrap_or(0.0)
    }

    fn entier(&self, cle: &str) -> i64 {
        self.valeur(cle).and_then(|v| v.as_int64()).unwrap_or(0)
    }

    /// The vector of this property, or the one that an import wrote under the other.
    fn vecteur(&self, bloc: &str, importe: &str) -> Result<Vec<f32>> {
        let valeurs = vecteur::valeurs(bloc, importe, |cle| self.valeur(cle))?;
        Ok(valeurs.map(|(v, _)| v.to_vec()).unwrap_or_default())
    }

    fn trajectoire(&self) -> Result<Trajectory> {
        let run = Some(self.texte("protocol_run_id")).filter(|run| !run.is_empty());
        let date = super::date_propriete(&|cle| self.valeur(cle), "created_at")?;
        Ok(Trajectory {
            id: self.id()?,
            session_id: self.texte("session_id"),
            query_embedding: self.vecteur(QUESTION, "query_embedding")?,
            total_reward: self.nombre("total_reward"),
            step_count: unsigned(self.entier("step_count"), usize::MAX),
            duration_ms: unsigned(self.entier("duration_ms"), u64::MAX),
            nodes: Vec::new(),
            created_at: date.ok_or_else(|| anyhow!("sans `created_at`"))?,
            protocol_run_id: run.map(|run| run.parse()).transpose()?,
        })
    }

    fn decision(&self) -> Result<TrajectoryNode> {
        let parametres = self.texte("action_params");
        Ok(TrajectoryNode {
            id: self.id()?,
            context_embedding: self.vecteur(CONTEXTE, "context_embedding")?,
            action_type: self.texte("action_type"),
            action_params: serde_json::from_str(&parametres).unwrap_or_default(),
            alternatives_count: unsigned(self.entier("alternatives_count"), usize::MAX),
            chosen_index: unsigned(self.entier("chosen_index"), usize::MAX),
            confidence: self.nombre("confidence"),
            local_reward: self.nombre("local_reward"),
            cumulative_reward: self.nombre("cumulative_reward"),
            delta_ms: unsigned(self.entier("delta_ms"), u64::MAX),
            order: unsigned(self.entier("order_idx"), usize::MAX),
        })
    }
}

/// A trajectory without its decisions, its node, and its question when it has a direction.
struct Fiche {
    trajectoire: Trajectory,
    noeud: NodeId,
    question: Option<Embedding>,
}

/// The trajectories of the base, rebuilt at open.
#[derive(Default)]
pub(super) struct IndexTrajectoires {
    par_id: HashMap<Uuid, Fiche>,
    /// The newest first.
    par_date: BTreeSet<Reverse<(DateTime<Utc>, Uuid)>>,
    decisions: HashMap<Uuid, NodeId>,
    outils: HashMap<Noms, NodeId>,
    entites: HashMap<Noms, NodeId>,
    /// Those that opening could not read: the identifier that each says, and why.
    ecartees: BTreeMap<String, String>,
}

impl IndexTrajectoires {
    fn inscrire(&mut self, trajectoire: Trajectory, noeud: NodeId) {
        let question = Embedding::nouveau(trajectoire.query_embedding.as_slice().into()).ok();
        let date = (trajectoire.created_at, trajectoire.id);
        self.par_date.insert(Reverse(date));
        let fiche = Fiche {
            trajectoire,
            noeud,
            question,
        };
        self.par_id.insert(date.1, fiche);
    }

    pub(super) fn noeud_de_la_decision(&self, id: &str) -> Option<NodeId> {
        self.decisions.get(&id.parse::<Uuid>().ok()?).copied()
    }

    fn connus(&self, genre: Genre) -> &HashMap<Noms, NodeId> {
        match genre {
            Genre::Outil => &self.outils,
            Genre::Entite => &self.entites,
        }
    }

    fn connus_mut(&mut self, genre: Genre) -> &mut HashMap<Noms, NodeId> {
        match genre {
            Genre::Outil => &mut self.outils,
            Genre::Entite => &mut self.entites,
        }
    }

    /// The trajectory of this identifier. One that opening could not read is a refusal.
    fn tenue(&self, id: Uuid) -> Result<Option<&Fiche>> {
        if let Some(raison) = self.ecartees.get(&id.to_string()) {
            bail!("la trajectoire {id} est en quarantaine : {raison}");
        }
        Ok(self.par_id.get(&id))
    }

    /// Every trajectory, the newest first.
    fn toutes(&self) -> Result<impl Iterator<Item = &Fiche> + '_> {
        if let Some((_, raison)) = self.ecartees.first_key_value() {
            bail!(
                "{} trajectoire(s) en quarantaine ({raison}) : la réponse serait partielle, elle est \
                 refusée",
                self.ecartees.len()
            );
        }
        let dates = self.par_date.iter();
        Ok(dates.filter_map(|Reverse((_, id))| self.par_id.get(id)))
    }

    /// Rebuilds the index: see the module header for what a stop left.
    pub(super) fn reconstruire(db: &ObrainDB, rapport: &mut RapportOuverture) -> Self {
        let store = db.store();
        let mut index = Self::default();
        for noeud in etiquettes::noeuds(db, TRAJECTOIRE) {
            let n = db.get_node(noeud);
            let porte = |cle| n.as_ref().is_some_and(|n| n.get_property(cle).is_some());
            let vide = n.as_ref().is_some_and(|n| n.properties.is_empty());
            if porte(SUPPRESSION) || porte(BROUILLON) || (vide && store.out_degree(noeud) == 0) {
                supprimer_a_l_ouverture(db, noeud);
                match porte(SUPPRESSION) {
                    true => rapport.suppressions_achevees += 1,
                    false => rapport.brouillons_supprimes += 1,
                }
                continue;
            }
            let lue = Lue { db, noeud }.trajectoire();
            match lue.and_then(|t| match index.par_id.contains_key(&t.id) {
                true => bail!("id {} déjà pris", t.id),
                false => Ok(t),
            }) {
                Ok(trajectoire) => index.inscrire(trajectoire, noeud),
                Err(e) => {
                    let ecartee = format!("nœud Trajectory {noeud:?} : {e}");
                    let id = texte(db, noeud, "id").unwrap_or_default();
                    index.ecartees.insert(id, ecartee.clone());
                    rapport.en_quarantaine.push(ecartee);
                }
            }
        }
        for genre in [Genre::Outil, Genre::Entite] {
            for noeud in etiquettes::noeuds(db, genre.forme().0) {
                let n = db.get_node(noeud);
                if n.is_none_or(|n| n.properties.is_empty() || n.get_property(BROUILLON).is_some())
                {
                    supprimer_a_l_ouverture(db, noeud);
                    rapport.brouillons_supprimes += 1;
                    continue;
                }
                let noms = genre.noms(db, noeud);
                index.connus_mut(genre).entry(noms).or_insert(noeud);
            }
        }
        // A decision is linked before it says anything, and a deletion takes this link first: one that has
        // none is what a stop left, or what a trajectory that went above held.
        for noeud in etiquettes::noeuds(db, DECISION) {
            if voisins(db, noeud, Direction::Incoming, CONTIENT).is_empty() {
                supprimer_a_l_ouverture(db, noeud);
                continue;
            }
            trace::achever(db, noeud, rapport);
            if let Ok(id) = (Lue { db, noeud }).id() {
                index.decisions.insert(id, noeud);
            }
        }
        index
    }
}

/// Writes a trajectory: its node, a draft, then its decisions in their order, each whole with its link.
fn ecrire_une_trajectoire(w: &mut Ecriture<'_>, t: &Trajectory) -> Result<Ecrite> {
    w.etape()?;
    let noeud = etiquettes::creer(w.db, TRAJECTOIRE);
    w.etape()?;
    w.poser(noeud, BROUILLON, Value::from(true));
    for (cle, valeur) in proprietes(t) {
        w.etape()?;
        w.poser(noeud, cle, valeur);
    }
    let mut ordonnees: Vec<&TrajectoryNode> = t.nodes.iter().collect();
    ordonnees.sort_by_key(|d| d.order);
    let mut decisions: Vec<(Uuid, NodeId)> = Vec::with_capacity(ordonnees.len());
    for d in ordonnees {
        w.etape()?;
        let decision = etiquettes::creer(w.db, DECISION);
        w.etape()?;
        w.db.create_edge(noeud, decision, CONTIENT);
        if let Some((_, precedente)) = decisions.last() {
            w.etape()?;
            w.db.create_edge(*precedente, decision, SUIVIE_DE);
        }
        for (cle, valeur) in proprietes_de_decision(d) {
            w.etape()?;
            w.poser(decision, cle, valeur);
        }
        decisions.push((d.id, decision));
    }
    w.etape()?;
    // The commit point.
    w.db.remove_node_property(noeud, BROUILLON);
    Ok(Ecrite { noeud, decisions })
}

struct Ecrite {
    noeud: NodeId,
    decisions: Vec<(Uuid, NodeId)>,
}

/// What a deletion took with a trajectory.
#[derive(Default)]
struct Parties {
    decisions: Vec<Uuid>,
    outils: Vec<Noms>,
    entites: Vec<Noms>,
}

/// Takes a trajectory with its decisions, then the tools and the entities that no other decision used.
fn supprimer_une_trajectoire(w: &mut Ecriture<'_>, noeud: NodeId) -> Result<Parties> {
    let mut parties = Parties::default();
    let mut tenus = Vec::new();
    w.etape()?;
    w.poser(noeud, SUPPRESSION, Value::from(true));
    for (decision, _) in voisins(w.db, noeud, Direction::Outgoing, CONTIENT) {
        for genre in [Genre::Outil, Genre::Entite] {
            let siens = voisins(w.db, decision, Direction::Outgoing, genre.forme().2);
            tenus.extend(siens.into_iter().map(|(tenu, _)| (genre, tenu)));
        }
        let id = (Lue {
            db: w.db,
            noeud: decision,
        })
        .id();
        parties.decisions.extend(id.ok());
        detacher(w, decision)?;
    }
    detacher(w, noeud)?;
    let mut vus = HashSet::new();
    for (genre, tenu) in tenus {
        let sien = voisins(w.db, tenu, Direction::Incoming, genre.forme().2);
        if !sien.is_empty() || !vus.insert(tenu) {
            continue;
        }
        let noms = genre.noms(w.db, tenu);
        match genre {
            Genre::Outil => parties.outils.push(noms),
            Genre::Entite => parties.entites.push(noms),
        }
        detacher(w, tenu)?;
    }
    Ok(parties)
}

/// The trajectories of a base: the engine, the writer and the durability of the graph store that they come
/// from ([`ObrainGraphStore::trajectoires`]).
pub struct ObrainTrajectoryStore(ObrainGraphStore);

impl ObrainGraphStore {
    pub fn trajectoires(&self) -> ObrainTrajectoryStore {
        ObrainTrajectoryStore(Self {
            interne: Arc::clone(&self.interne),
        })
    }

    async fn ecrire_des_trajectoires(&self, trajectoires: Vec<Trajectory>) -> Result<usize> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                {
                    let etat = w.index()?;
                    let tenues = &etat.trajectoires;
                    let (mut ids, mut decisions) = (HashSet::new(), HashSet::new());
                    for t in &trajectoires {
                        if !t.total_reward.is_finite() {
                            bail!("la trajectoire {} vaut {} : refusée", t.id, t.total_reward);
                        }
                        if tenues.tenue(t.id)?.is_some() || !ids.insert(t.id) {
                            bail!("la trajectoire {} existe déjà", t.id);
                        }
                        for d in &t.nodes {
                            if tenues.decisions.contains_key(&d.id) || !decisions.insert(d.id) {
                                bail!("la décision {} existe déjà", d.id);
                            }
                        }
                    }
                }
                let mut ecrites = Vec::with_capacity(trajectoires.len());
                ecritures(w, |w| {
                    for t in &trajectoires {
                        ecrites.push(ecrire_une_trajectoire(w, t)?);
                    }
                    Ok(())
                })?;
                w.rendre_durable()?;
                let nombre = trajectoires.len();
                let mut etat = w.index_mut()?;
                let index = &mut etat.trajectoires;
                for (mut t, ecrite) in trajectoires.into_iter().zip(ecrites) {
                    t.nodes = Vec::new();
                    index.decisions.extend(ecrite.decisions);
                    index.inscrire(t, ecrite.noeud);
                }
                Ok(nombre)
            },
        )
        .await
    }

    /// Links a decision to what it used or touched, that is found by its names, or written. A link that is
    /// there takes these properties. A decision that is not there is linked to nothing.
    async fn relier_la_decision(
        &self,
        decision: Uuid,
        genre: Genre,
        liens: Vec<(Noms, Vec<(&'static str, Value)>)>,
    ) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (label, noms, relation) = genre.forme();
                let decision = w.index()?.trajectoires.decisions.get(&decision).copied();
                let Some(decision) = decision else {
                    return Ok(());
                };
                let mut nouveaux: HashMap<Noms, NodeId> = HashMap::new();
                for (siens, proprietes) in liens {
                    let connu = w.index()?.trajectoires.connus(genre).get(&siens).copied();
                    let vers = match connu.or_else(|| nouveaux.get(&siens).copied()) {
                        Some(connu) => connu,
                        None => {
                            let valeurs = siens.iter().cloned().map(Value::from);
                            let nommes = noms.into_iter().zip(valeurs).collect();
                            let nouveau = ecritures(w, |w| creer_noeud(w, label, nommes))?;
                            nouveaux.insert(siens, nouveau);
                            nouveau
                        }
                    };
                    let tenus = voisins(w.db, decision, Direction::Outgoing, relation);
                    let tenu = tenus.into_iter().find(|(tenu, _)| *tenu == vers);
                    let arete = tenu.map(|(_, arete)| arete);
                    trace::tracer(w, decision, vers, relation, arete, proprietes)?;
                }
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                etat.trajectoires.connus_mut(genre).extend(nouveaux);
                Ok(())
            },
        )
        .await
    }
}

#[async_trait]
impl TrajectoryStore for ObrainTrajectoryStore {
    async fn store_trajectory(&self, trajectory: &Trajectory) -> Reponse<()> {
        let trajectoire = vec![trajectory.clone()];
        self.0.ecrire_des_trajectoires(trajectoire).await?;
        Ok(())
    }

    async fn store_trajectories_batch(&self, trajectories: &[Trajectory]) -> Reponse<usize> {
        if trajectories.is_empty() {
            return Ok(0);
        }
        let trajectoires = trajectories.to_vec();
        Ok(self.0.ecrire_des_trajectoires(trajectoires).await?)
    }

    async fn get_trajectory(&self, id: &Uuid) -> Reponse<Option<Trajectory>> {
        let trajectoire = self.0.lire(|db, etat| {
            let Some(fiche) = etat.trajectoires.tenue(*id)? else {
                return Ok(None);
            };
            let siennes = voisins(db, fiche.noeud, Direction::Outgoing, CONTIENT);
            let siennes = siennes.into_iter();
            let decisions = siennes.map(|(noeud, _)| Lue { db, noeud }.decision());
            let mut nodes = decisions.collect::<Result<Vec<_>>>()?;
            nodes.sort_by_key(|d| (d.order, d.id));
            Ok(Some(Trajectory {
                nodes,
                ..fiche.trajectoire.clone()
            }))
        });
        Ok(trajectoire?)
    }

    async fn list_trajectories(&self, filter: &TrajectoryFilter) -> Reponse<Vec<Trajectory>> {
        let page = self.0.lire(|_, etat| {
            let toutes = etat.trajectoires.toutes()?.map(|f| &f.trajectoire);
            let (debut, taille) = filter.page();
            let page = toutes.filter(|t| filter.keeps(t)).skip(debut).take(taille);
            Ok(page.cloned().collect())
        });
        Ok(page?)
    }

    async fn search_similar(
        &self,
        query_embedding: &[f32],
        top_k: usize,
        min_similarity: f32,
    ) -> Reponse<Vec<(Trajectory, f64)>> {
        let question = Embedding::nouveau(query_embedding.into())?;
        let proches = self.0.lire(|_, etat| {
            let mut proches: Vec<(&Trajectory, f64)> = Vec::new();
            for fiche in etat.trajectoires.toutes()? {
                let score = fiche.question.as_ref().and_then(|la| la.score(&question));
                let proche = score.filter(|score| *score >= f64::from(min_similarity));
                proches.extend(proche.map(|score| (&fiche.trajectoire, score)));
            }
            proches.sort_by(|(t, a), (u, b)| b.total_cmp(a).then(u.id.cmp(&t.id)));
            proches.truncate(top_k);
            let proches = proches.into_iter().map(|(t, score)| (t.clone(), score));
            Ok(proches.collect())
        });
        Ok(proches?)
    }

    async fn get_stats(&self) -> Reponse<TrajectoryStats> {
        let bilan = self.0.lire(|_, etat| {
            let toutes = etat.trajectoires.toutes()?.map(|f| &f.trajectoire);
            let toutes: Vec<&Trajectory> = toutes.collect();
            let valeurs: Vec<f64> = toutes.iter().map(|t| t.total_reward).collect();
            let Some(valeurs) = DistributionSummary::from_values(&valeurs) else {
                return Ok(TrajectoryStats::default());
            };
            let nombre = toutes.len() as f64;
            let etapes: f64 = toutes.iter().map(|t| t.step_count as f64).sum();
            let durees: f64 = toutes.iter().map(|t| t.duration_ms as f64).sum();
            Ok(TrajectoryStats {
                total_count: toutes.len(),
                avg_reward: valeurs.mean,
                avg_step_count: etapes / nombre,
                avg_duration_ms: durees / nombre,
                reward_distribution: RewardDistribution {
                    min: valeurs.min,
                    max: valeurs.max,
                    p25: valeurs.p25,
                    p50: valeurs.median,
                    p75: valeurs.p75,
                    p90: valeurs.p90,
                },
            })
        });
        Ok(bilan?)
    }

    async fn count(&self) -> Reponse<usize> {
        let nombre = self
            .0
            .lire(|_, etat| Ok(etat.trajectoires.toutes()?.count()));
        Ok(nombre?)
    }

    async fn delete_trajectory(&self, id: &Uuid) -> Reponse<bool> {
        let id = *id;
        let supprimer = move |(), w: &mut Ecriture<'_>| {
            let tenue = w.index()?.trajectoires.tenue(id)?.map(|f| f.noeud);
            let Some(noeud) = tenue else {
                return Ok(false);
            };
            let parties = ecritures(w, |w| supprimer_une_trajectoire(w, noeud))?;
            w.rendre_durable()?;
            let mut etat = w.index_mut()?;
            let index = &mut etat.trajectoires;
            if let Some(fiche) = index.par_id.remove(&id) {
                let date = fiche.trajectoire.created_at;
                index.par_date.remove(&Reverse((date, id)));
            }
            for decision in parties.decisions {
                index.decisions.remove(&decision);
            }
            for noms in parties.outils {
                index.outils.remove(&noms);
            }
            for noms in parties.entites {
                index.entites.remove(&noms);
            }
            Ok(true)
        };
        Ok(self.0.ecrire(|| (), supprimer).await?)
    }

    async fn link_trajectory_to_run(&self, trajectory_id: &Uuid, run_id: &Uuid) -> Reponse<()> {
        let (id, run) = (*trajectory_id, *run_id);
        let relier = move |(), w: &mut Ecriture<'_>| {
            let bouts = {
                let etat = w.index()?;
                let trajectoire = etat.trajectoires.tenue(id)?.map(|f| f.noeud);
                trajectoire.zip(etat.runs.noeud_de(run))
            };
            let Some((trajectoire, run)) = bouts else {
                return Ok(());
            };
            let tenus = voisins(w.db, trajectoire, Direction::Outgoing, PENDANT);
            if tenus.iter().all(|(tenu, _)| *tenu != run) {
                w.etape()?;
                w.db.create_edge(trajectoire, run, PENDANT);
                w.rendre_durable()?;
            }
            Ok(())
        };
        Ok(self.0.ecrire(|| (), relier).await?)
    }

    async fn link_tool_usages_batch(&self, node_id: &Uuid, usages: &[ToolUsage]) -> Reponse<()> {
        let liens = usages.iter().map(|u| {
            let duree = u.duration_ms.map(|duree| ("duration_ms", entier(duree)));
            let siennes = [
                ("params_hash", Value::from(u.params_hash.clone())),
                ("success", Value::from(u.success)),
            ];
            let siennes = siennes.into_iter().chain(duree).collect();
            ([u.tool_name.clone(), u.action.clone()], siennes)
        });
        let relier = self
            .0
            .relier_la_decision(*node_id, Genre::Outil, liens.collect());
        Ok(relier.await?)
    }

    async fn link_touched_entities_batch(
        &self,
        node_id: &Uuid,
        entities: &[TouchedEntity],
    ) -> Reponse<()> {
        let liens = entities.iter().map(|e| {
            let poids = e.relevance.map(|poids| ("relevance", Value::from(poids)));
            let acces = ("access_mode", Value::from(e.access_mode.clone()));
            let siennes = [acces].into_iter().chain(poids).collect();
            ([e.entity_type.clone(), e.entity_id.clone()], siennes)
        });
        let relier = self
            .0
            .relier_la_decision(*node_id, Genre::Entite, liens.collect());
        Ok(relier.await?)
    }
}
