//! `AnalyticsStore` on obrain, sub-lot A2 ("the neural layer of the notes"): the
//! `SYNAPSE` edges between notes (and decisions), the energy and the scars of a
//! note, the deep-maintenance clock of a project. The methods are declared in
//! `analytics.rs`, which delegates here.
//!
//! # What serves (23)
//!
//! - synapses: `create_synapses`, `get_synapses`, `delete_synapses`,
//!   `get_all_synapse_weights`, `get_project_note_synapses`, `get_synapse_graph`,
//!   `reinforce_synapses`, `coactivate_session`, `weaken_node_synapses`,
//!   `create_cross_entity_synapses`, `get_cross_entity_synapses`;
//! - what a note or a decision has not got yet: `list_notes_needing_synapses`,
//!   `list_decisions_needing_synapses`, `get_project_note_entity_links`;
//! - energy and scars: `update_energy_scores`, `boost_energy`, `track_reactivation`,
//!   `init_note_energy`, `apply_scars`, `heal_scars`, `rate_limited_energy_boost`
//!   (a persona's);
//! - `get_deep_maintenance_times`, `mark_deep_maintenance`.
//!
//! # Why this batch
//!
//! One storage mechanism: a `SYNAPSE` edge between two `Note` (or `Decision`) nodes,
//! with its properties on the edge, and numeric/date properties on the node of a note.
//! One dependency set: the note, decision, persona, project and chat indexes, all
//! ported. No Cypher or GQL, no aggregate pushed to the engine: the edges of a node
//! are read from the engine (`edges_from`), so there is no second index to keep in step
//! with the base, and `delete_note` (a `DETACH DELETE`) already takes its `SYNAPSE`
//! edges with it.
//!
//! # Dates
//!
//! Every date read goes through `date_propriete` / `date_valeur` (the three stored
//! forms: ISO string, `Timestamp`, `ZonedDatetime`); a present but unreadable date
//! refuses the call, it is never read as "no date". Dates are WRITTEN as RFC 3339
//! strings (as `note.rs` does), which the decoder reads back.
//!
//! # Differences with the Neo4j adapter, all named
//!
//! - **Reserved ids refuse.** A note or a decision whose node was quarantined at open
//!   (unreadable, or an id taken twice) is neither read nor written by id: the call
//!   refuses by name, as `note.rs` does. A scan of every note (`update_energy_scores`,
//!   `init_note_energy`, the two `*_needing_synapses`, the per-project reads) refuses
//!   when a note was quarantined, as `count_notes_by_consent` does: it would miss it.
//! - **A weight that is absent or not a number refuses the call.** Neo4j skips the row
//!   (`get_all_synapse_weights`, `get_project_note_synapses` with a null weight) or
//!   writes a null (`reinforce`, `weaken`).
//! - **A write that would touch two parallel edges refuses.** Neo4j's `MERGE` never
//!   writes two `SYNAPSE` edges in one direction between two nodes; a migrated base
//!   could carry them, and the count a `MERGE` would then answer is not reproduced.
//!   The reads answer what is there.
//! - **Several `FORGOTTEN` edges in one direction are ONE archive for a revival.** Neo4j
//!   used to stack them, and a forgetting pass cut before it deletes the old ones leaves
//!   them (`memoire.rs`). The pair comes back at the highest weight of the direction, what
//!   the next pass would have merged them into, and all of them go. Neo4j's
//!   `OPTIONAL MATCH` answers one row per archive there, and its `MERGE` reinforces the
//!   pair it has just revived at each extra row: not reproduced.
//! - **A `source` that is not a string, and a `path` that is not a string, refuse.**
//!   `reinforce_synapses` / `coactivate_session` would otherwise read the `source` as
//!   absent and rewrite it `coactivation`; `get_project_note_entity_links` would otherwise
//!   answer the id in place of an unreadable `path`. Both are refused by name, before any
//!   write.
//! - **A coactivation's provenance is bounded** (`rule`, `measure`, `at`: 4096 bytes each):
//!   `AccountableProvenance` bounds nothing, and an edge holds small values only.
//! - **An unreadable chat session blocks `update_energy_scores`, as a CHOICE.** The dormant
//!   projects (energy frozen) are computed from the last chat activity of each project; a
//!   session that cannot be read could belong to any project and make it look dormant, so
//!   it would be frozen without a word. The whole pass refuses until the session is fixed,
//!   rather than guess a project for it. A decay pass is a maintenance that can wait; a
//!   silently frozen project cannot be told from a healthy one.
//! - **Non-finite numbers refuse** (`boost`, `increment`, `half_life`, a weight):
//!   Neo4j would store them. `update_energy_scores` refuses a `half_life` that is not
//!   strictly positive.
//! - **Unordered Cypher results are sorted** (`get_all_synapse_weights`,
//!   `get_project_note_entity_links`, `get_synapse_graph`): by weight then ids, so two
//!   reads agree. `get_synapse_graph` keeps Neo4j's `LIMIT 10000` after that order.
//! - **The degree ceiling holds exactly.** `reinforce_synapses` and `coactivate_session` decide
//!   their pairs with `crate::notes::coactivation::plan_pairs`, the rule every store shares: a
//!   pair creates (or revives) an edge only when both notes have fewer than
//!   `DecayPolicy::max_degree` outgoing synapses, an edge that exists is reinforced whatever the
//!   degree. Neo4j reads the plan and writes in separate statements, so concurrent callers can
//!   overshoot it (named in `plan_synapse_pairs`); here both happen under the writer lock.
//! - **Not ported, refused by name** (`analytics.rs`): the forgetting passes
//!   (`decay_synapses`, `decay_project_synapses`, which archive an edge as
//!   `FORGOTTEN` under a cap and a degree floor, and for which the reference store
//!   has no comparable model) and `consolidate_memory` (the note lifecycle sweep).
//!   `reinforce_synapses` and `coactivate_session` do revive a `FORGOTTEN` edge a
//!   migrated base carries, at the weight it had.
//!
//! # Atomicity
//!
//! The engine does NOT write an edge and its properties in one record:
//! `Ecriture::creer_arete` journals the edge, then each property, in the order given. The
//! weight is given FIRST, so a process killed inside that call, or a value that the files
//! of the engine refuse, leaves one of two things:
//!
//! - a `SYNAPSE` edge with NO property. Without a weight every read that meets it would
//!   refuse, for good, and with it the forgetting pass of the whole base. It was never
//!   acknowledged: opening deletes it ([`creation_coupee`]), where it already reads the
//!   edges of the notes (`note.rs`) and of the decisions (`decision.rs`), and counts it in
//!   `RapportOuverture::brouillons_supprimes`;
//! - an edge with its weight and without some of the rest. It reads as it is: every other
//!   property is optional to its readers.
//!
//! A multi-property update of an edge or of a note is a
//! sequence of engine writes under `ecritures`: a cut leaves a prefix of them, the
//! store refuses everything until reopened (`indetermine`), and each property of the
//! prefix is valid on its own (a weight stays in range, a counter only grows). The
//! property a reinforcement carries the meaning of (the weight) is written last.
//!
//! ONE rule for what is counted: a cut may LOSE an effect, never apply it twice or past its
//! bound. So the stamp or the counter that bounds an effect is written BEFORE the value it
//! guards: `energy_updated_at` before `energy` (a cut loses one decay, the next pass starts
//! from the new stamp; the reverse would decay the same days twice, and the floor could
//! fix 0.0 for good), `energy_boost_accumulated` before `energy` (a cut loses one boost,
//! never exceeds the cap), the counters of an edge before its weight. Archived `FORGOTTEN`
//! edges are deleted AFTER the live edges exist: a cut keeps the archive.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use anyhow::{anyhow, bail, Result};
use chrono::{DateTime, Duration, SecondsFormat, Utc};
use obrain_common::types::{EdgeId, NodeId, PropertyKey, Value};
use obrain_core::graph::lpg::Edge;
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::task::ecritures;
use super::{
    decision, etiquettes, note, persona, project, Ecriture, Etat, ObrainGraphStore,
    RapportOuverture,
};
use crate::neo4j::models::DecisionNode;
use crate::neurons::forgetting::DecayPolicy;
use crate::notes::coactivation::plan_pairs;
use crate::notes::{Note, PROJECT_DORMANT_AFTER_DAYS};

pub(super) const SYNAPSE: &str = "SYNAPSE";
pub(super) const OUBLIE: &str = "FORGOTTEN";
/// The longest `rule`, `measure` or `at` of a coactivation's provenance, in bytes.
const BORNE_PROVENANCE: usize = 4096;
/// What a revived archived edge never starts under: `DecayPolicy::default().forget_threshold`.
const PLANCHER_REVIVAL: f64 = 0.02;
/// The property of a `Project` node that holds when its deep maintenance last ran.
const PROJET_DEEP: &str = "last_deep_maintenance_at";
/// How many notes one call of the writer decays the energy of.
const ENERGIE_PAR_LOT: usize = 1024;

// ============================================================================
// The ends of an edge, and the edges themselves
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Genre {
    Note,
    Decision,
}

impl Genre {
    fn nom(self) -> &'static str {
        match self {
            Genre::Note => "Note",
            Genre::Decision => "Decision",
        }
    }
}

/// A `Note` or `Decision` this backend holds.
#[derive(Clone, Copy, Debug)]
struct Bout {
    noeud: NodeId,
}

/// A note this backend holds: refused when its node was quarantined at open.
pub(super) fn noeud_de_note(etat: &Etat, id: Uuid, methode: &str) -> Result<Option<NodeId>> {
    if etat.notes.est_reservee(id) {
        bail!(
            "{methode} de la note {id} refusé : un nœud Note de cet id est sur disque, illisible \
             ou en double à l'ouverture (quarantaine). Il n'est ni lu ni modifié"
        );
    }
    Ok(etat.notes.noeud_de(id))
}

pub(super) fn noeud_de_decision(etat: &Etat, id: Uuid, methode: &str) -> Result<Option<NodeId>> {
    if etat.decisions.est_reservee(id) {
        bail!(
            "{methode} de la décision {id} refusé : un nœud Decision de cet id est sur disque, \
             illisible ou en double à l'ouverture (quarantaine). Il n'est ni lu ni modifié"
        );
    }
    Ok(etat.decisions.noeud_de(id))
}

/// A note or a decision by id (`MATCH (n {id: $id}) WHERE n:Note OR n:Decision`).
fn bout(etat: &Etat, id: Uuid, methode: &str) -> Result<Option<Bout>> {
    let n = noeud_de_note(etat, id, methode)?;
    let d = noeud_de_decision(etat, id, methode)?;
    match (n, d) {
        (Some(_), Some(_)) => bail!(
            "{methode} : l'id {id} est celui d'une note ET d'une décision ; Neo4j visiterait les \
             deux, ce backend ne devine pas laquelle"
        ),
        (Some(noeud), None) | (None, Some(noeud)) => Ok(Some(Bout { noeud })),
        (None, None) => Ok(None),
    }
}

/// One edge as the engine holds it: its ends and a copy of its properties.
#[derive(Clone, Debug)]
pub(super) struct Arete {
    pub(super) id: EdgeId,
    pub(super) de: NodeId,
    pub(super) vers: NodeId,
    pub(super) p: HashMap<String, Value>,
}

impl Arete {
    pub(super) fn get(&self, cle: &str) -> Option<&Value> {
        self.p.get(cle).filter(|v| !matches!(v, Value::Null))
    }

    /// The weight: a number, or an error (never a default).
    pub(super) fn poids(&self) -> Result<f64> {
        poids_lu(self.get("weight"), self.de, self.vers)
    }

    /// An optional number property: absent is `None`, a non-number is an error.
    pub(super) fn nombre(&self, cle: &str) -> Result<Option<f64>> {
        match self.get(cle) {
            None => Ok(None),
            Some(v) => v
                .as_float64()
                .or_else(|| v.as_int64().map(|i| i as f64))
                .map(Some)
                .ok_or_else(|| {
                    anyhow!("arête {:?} : `{cle}` n'est pas un nombre ({v:?})", self.id)
                }),
        }
    }

    pub(super) fn texte(&self, cle: &str) -> Option<&str> {
        self.get(cle).and_then(Value::as_str)
    }
}

pub(super) fn lire_arete(db: &ObrainDB, id: EdgeId) -> Result<Arete> {
    let e = db
        .get_edge(id)
        .ok_or_else(|| anyhow!("arête {id:?} listée par le moteur mais illisible"))?;
    Ok(Arete {
        id,
        de: e.src,
        vers: e.dst,
        p: e.properties
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect(),
    })
}

/// The weight of a synapse: a number, or an error (never a default).
fn poids_lu(poids: Option<&Value>, de: NodeId, vers: NodeId) -> Result<f64> {
    let Some(poids) = poids else {
        bail!("arête {SYNAPSE} {de:?} → {vers:?} sans propriété `weight`");
    };
    super::vues::en_nombre(poids).ok_or_else(|| {
        anyhow!("arête {SYNAPSE} {de:?} → {vers:?} : `weight` n'est pas un nombre ({poids:?})")
    })
}

/// A synapse, of which only the ends are read: its weight is when it is asked for, and the rest is
/// left where it is. A project has a hundred thousand of them, and most readings want no more.
pub(super) struct Synapse<'a> {
    db: &'a ObrainDB,
    id: EdgeId,
    pub(super) de: NodeId,
    pub(super) vers: NodeId,
}

impl Synapse<'_> {
    /// The weight: a number, or an error (never a default).
    pub(super) fn poids(&self) -> Result<f64> {
        let cle = PropertyKey::new("weight");
        let poids = self.db.store().get_edge_property(self.id, &cle);
        let poids = poids.filter(|v| !matches!(v, Value::Null));
        poids_lu(poids.as_ref(), self.de, self.vers)
    }

    /// The end that is not `noeud`.
    pub(super) fn autre_que(&self, noeud: NodeId) -> NodeId {
        match self.de == noeud {
            true => self.vers,
            false => self.de,
        }
    }
}

/// The edges of `type_` at `noeud`, each with its other end. The engine tells the type of an edge
/// without reading the edge.
fn du_type(
    db: &ObrainDB,
    noeud: NodeId,
    sens: Direction,
    type_: &str,
) -> Result<Vec<(NodeId, EdgeId)>> {
    let store = db.store();
    let mut v = Vec::new();
    for (autre, id) in store.edges_from(noeud, sens) {
        match store.edge_type(id) {
            None => bail!("arête {id:?} listée par le moteur mais illisible"),
            Some(t) if &*t == type_ => v.push((autre, id)),
            Some(_) => {}
        }
    }
    Ok(v)
}

/// The synapses leaving `noeud` (`Outgoing`) or arriving at it (`Incoming`).
pub(super) fn synapses_de(
    db: &ObrainDB,
    noeud: NodeId,
    sens: Direction,
) -> Result<Vec<Synapse<'_>>> {
    let synapse = |(autre, id)| {
        let (de, vers) = match sens {
            Direction::Incoming => (autre, noeud),
            _ => (noeud, autre),
        };
        Synapse { db, id, de, vers }
    };
    let synapses = du_type(db, noeud, sens, SYNAPSE)?.into_iter();
    Ok(synapses.map(synapse).collect())
}

/// Every synapse touching `noeud`, in both directions, each once.
pub(super) fn synapses_autour(db: &ObrainDB, noeud: NodeId) -> Result<Vec<Synapse<'_>>> {
    let mut synapses = synapses_de(db, noeud, Direction::Outgoing)?;
    let entrantes = synapses_de(db, noeud, Direction::Incoming)?;
    // One that goes from a note to itself is already among those that leave it.
    synapses.extend(entrantes.into_iter().filter(|s| s.de != noeud));
    Ok(synapses)
}

/// The edges of `type_` leaving `noeud` (`Outgoing`) or arriving at it (`Incoming`), whole.
pub(super) fn aretes_de(
    db: &ObrainDB,
    noeud: NodeId,
    sens: Direction,
    type_: &str,
) -> Result<Vec<Arete>> {
    let aretes = du_type(db, noeud, sens, type_)?.into_iter();
    aretes.map(|(_, id)| lire_arete(db, id)).collect()
}

/// Every `SYNAPSE` edge touching `noeud`, in both directions, each once.
pub(super) fn incidentes(db: &ObrainDB, noeud: NodeId) -> Result<Vec<Arete>> {
    let mut vues: HashSet<EdgeId> = HashSet::new();
    let mut v = Vec::new();
    for sens in [Direction::Outgoing, Direction::Incoming] {
        for a in aretes_de(db, noeud, sens, SYNAPSE)? {
            if vues.insert(a.id) {
                v.push(a);
            }
        }
    }
    Ok(v)
}

/// The edges of `type_` from `de` to `vers`. The others that `de` has are not read: a note may have
/// thousands of synapses, and a new one looks for its own among them.
pub(super) fn entre(db: &ObrainDB, de: NodeId, vers: NodeId, type_: &str) -> Result<Vec<Arete>> {
    let store = db.store();
    let (bout, autre, sens) = match store.out_degree(de) <= store.in_degree(vers) {
        true => (de, vers, Direction::Outgoing),
        false => (vers, de, Direction::Incoming),
    };
    let entre_eux = |(n, id): (NodeId, EdgeId)| (n == autre).then_some(id);
    let aretes = store.edges_from(bout, sens).into_iter();
    aretes
        .filter_map(entre_eux)
        .filter_map(|id| match store.edge_type(id) {
            None => Some(Err(anyhow!(
                "arête {id:?} listée par le moteur mais illisible"
            ))),
            Some(t) => (&*t == type_).then(|| lire_arete(db, id)),
        })
        .collect()
}

/// Whether the creation of a synapse was cut inside the engine, before its first property.
/// Every writer gives a synapse a weight, here and in Neo4j: one without any property was never
/// acknowledged, and holds nothing.
pub(super) fn creation_coupee(db: &ObrainDB, synapse: EdgeId) -> bool {
    let poids = db
        .store()
        .get_edge_property(synapse, &PropertyKey::new("weight"));
    let vide = |e: Edge| &*e.edge_type == SYNAPSE && e.properties.is_empty();
    poids.is_none() && db.get_edge(synapse).is_some_and(vide)
}

/// At open: delete the synapses leaving `noeud` whose creation was cut ([`creation_coupee`]).
pub(super) fn supprimer_creations_coupees(
    db: &ObrainDB,
    noeud: NodeId,
    rapport: &mut RapportOuverture,
) {
    for (_, id) in db.store().edges_from(noeud, Direction::Outgoing) {
        if creation_coupee(db, id) {
            db.delete_edge(id);
            rapport.brouillons_supprimes += 1;
        }
    }
}

/// Refuse, before any write, a pair that carries parallel edges of `type_` in one direction.
pub(super) fn sans_doublon(db: &ObrainDB, de: NodeId, vers: NodeId, type_: &str) -> Result<()> {
    let n = entre(db, de, vers, type_)?.len();
    if n > 1 {
        bail!(
            "{n} arêtes {type_} parallèles de {de:?} vers {vers:?} : le `MERGE` de Neo4j n'en \
             écrit jamais qu'une, ce backend ne devine pas laquelle réécrire"
        );
    }
    Ok(())
}

/// The kind of a node: `None` for a node that is neither a note nor a decision. A node the
/// engine cannot give the labels of (a dangling edge) is an error, never a skipped neighbour.
pub(super) fn genre_de(db: &ObrainDB, noeud: NodeId) -> Result<Option<Genre>> {
    let etiquette = etiquettes::de(db, noeud).ok_or_else(|| {
        anyhow!("nœud {noeud:?} voisin d'une arête SYNAPSE mais illisible (arête pendante)")
    })?;
    Ok(match etiquette.as_str() {
        "Note" => Some(Genre::Note),
        "Decision" => Some(Genre::Decision),
        _ => None,
    })
}

/// The `id` property of a node, as a UUID: an error when it is absent or unreadable.
pub(super) fn id_du_noeud(db: &ObrainDB, noeud: NodeId) -> Result<Uuid> {
    super::vues::texte(db, noeud, "id")
        .ok_or_else(|| anyhow!("nœud {noeud:?} sans propriété `id` lisible"))?
        .parse()
        .map_err(|e| anyhow!("nœud {noeud:?} : `id` n'est pas un UUID : {e}"))
}

/// A property of a node, as the engine holds it (never from an index).
pub(super) fn propriete(db: &ObrainDB, noeud: NodeId, cle: &str) -> Result<Option<Value>> {
    let valeur = super::vues::valeur(db, noeud, cle);
    if valeur.is_none() && etiquettes::de(db, noeud).is_none() {
        bail!("nœud {noeud:?} indexé mais absent de la base");
    }
    Ok(valeur.filter(|v| !matches!(v, Value::Null)))
}

pub(super) fn nombre_du_noeud(db: &ObrainDB, noeud: NodeId, cle: &str) -> Result<Option<f64>> {
    match propriete(db, noeud, cle)? {
        None => Ok(None),
        Some(v) => v
            .as_float64()
            .or_else(|| v.as_int64().map(|i| i as f64))
            .map(Some)
            .ok_or_else(|| anyhow!("nœud {noeud:?} : `{cle}` n'est pas un nombre ({v:?})")),
    }
}

/// The `project_id` property of a node, `None` when absent or empty.
pub(super) fn projet_du_noeud(db: &ObrainDB, noeud: NodeId) -> Result<Option<String>> {
    match propriete(db, noeud, "project_id")? {
        None => Ok(None),
        Some(v) => match v.as_str() {
            Some("") => Ok(None),
            Some(s) => Ok(Some(s.to_string())),
            None => bail!("nœud {noeud:?} : `project_id` n'est pas une chaîne ({v:?})"),
        },
    }
}

pub(super) fn maintenant() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Nanos, true)
}

pub(super) fn instant(d: DateTime<Utc>) -> Value {
    Value::from(d.to_rfc3339_opts(SecondsFormat::Nanos, true))
}

pub(super) fn fini(valeur: f64, nom: &str) -> Result<()> {
    if !valeur.is_finite() {
        bail!("`{nom}` non fini ({valeur}) refusé : Neo4j le stockerait ; divergence assumée");
    }
    Ok(())
}

/// Create the edge `de → vers` with `creation` (the weight FIRST: module doc, "Atomicity"), or
/// update the one that exists with what `mise_a_jour` says of it (one engine write per property,
/// in order). Neo4j's `MERGE … ON CREATE SET … ON MATCH SET`.
fn fusionner(
    w: &mut Ecriture<'_>,
    de: NodeId,
    vers: NodeId,
    creation: Vec<(&'static str, Value)>,
    mise_a_jour: impl FnOnce(&Arete) -> Result<Vec<(&'static str, Value)>>,
) -> Result<()> {
    debug_assert_eq!(creation.first().map(|(cle, _)| *cle), Some("weight"));
    let existantes = entre(w.db, de, vers, SYNAPSE)?;
    match existantes.as_slice() {
        [] => {
            w.etape()?;
            w.creer_arete(de, vers, SYNAPSE, creation);
        }
        [a] => {
            for (cle, valeur) in mise_a_jour(a)? {
                w.etape()?;
                w.poser_arete(a.id, cle, valeur);
            }
        }
        _ => bail!("arêtes {SYNAPSE} parallèles de {de:?} vers {vers:?} : refusé"),
    }
    Ok(())
}

/// Update the one edge `de → vers` that the plan read: never a creation, never a revival.
fn mettre_a_jour(
    w: &mut Ecriture<'_>,
    de: NodeId,
    vers: NodeId,
    mise_a_jour: impl FnOnce(&Arete) -> Result<Vec<(&'static str, Value)>>,
) -> Result<()> {
    let existantes = entre(w.db, de, vers, SYNAPSE)?;
    let [a] = existantes.as_slice() else {
        bail!(
            "{} arête(s) {SYNAPSE} de {de:?} vers {vers:?} là où le plan en a lu une",
            existantes.len()
        );
    };
    for (cle, valeur) in mise_a_jour(a)? {
        w.etape()?;
        w.poser_arete(a.id, cle, valeur);
    }
    Ok(())
}

/// `s.reinforcement_count = coalesce(s.reinforcement_count, 0) + 1`.
fn compte_suivant(s: &Arete) -> Result<Value> {
    let compte = s.nombre("reinforcement_count")?.map_or(0, |c| c as i64);
    Ok(Value::from(compte.saturating_add(1)))
}

/// The weight a reinforcement writes: `boost` more, at most 1.0.
fn poids_renforce(s: &Arete, boost: f64) -> Result<Value> {
    let p = s.poids()?;
    Ok(Value::from(if p + boost > 1.0 { 1.0 } else { p + boost }))
}

/// What `reinforce_synapses` writes on an edge that exists (its `ON MATCH SET`), the weight last.
fn renforcement(s: &Arete, boost: f64, now: &str) -> Result<Vec<(&'static str, Value)>> {
    let source = match s.texte("source") {
        None | Some("cosine") => "coactivation".to_string(),
        Some(autre) => autre.to_string(),
    };
    Ok(vec![
        ("last_reinforced_at", Value::from(now.to_string())),
        ("decayed_at", Value::from(now.to_string())),
        ("reinforcement_count", compte_suivant(s)?),
        ("source", Value::from(source)),
        ("weight", poids_renforce(s, boost)?),
    ])
}

/// What a co-activation writes, decided before the first engine write.
struct PlanDePaires {
    /// Pairs allowed to CREATE what they miss: both directions are written.
    ecrire: Vec<(NodeId, NodeId)>,
    /// DIRECTED edges that exist and are only reinforced: the pair is complete, or the degree
    /// ceiling refuses the direction it misses. Never a creation, never a revival.
    renforcer: Vec<(NodeId, NodeId)>,
}

impl PlanDePaires {
    /// The directed synapses the plan writes: what the call answers.
    fn synapses(&self) -> usize {
        self.ecrire.len() * 2 + self.renforcer.len()
    }
}

pub(super) fn supprimer_arete(w: &mut Ecriture<'_>, id: EdgeId, methode: &str) -> Result<()> {
    w.etape()?;
    let supprimee = !w.suppression_d_arete_refusee() && w.db.delete_edge(id);
    if !supprimee {
        w.interne
            .indetermine
            .store(true, std::sync::atomic::Ordering::Release);
        bail!(
            "obrain a refusé la suppression de l'arête {id:?} ({methode}) : base indéterminée, \
             redémarrer"
        );
    }
    Ok(())
}

/// The weight the archives of ONE direction stand for: the highest, as `memoire.rs` merges them.
/// `None`: no archive, or none that has a weight (one whose writing was cut has none).
fn poids_archive(archives: &[Arete]) -> Result<Option<f64>> {
    let mut plus_fort: Option<f64> = None;
    for a in archives {
        if let Some(p) = a.nombre("weight")? {
            plus_fort = Some(plus_fort.map_or(p, |m| m.max(p)));
        }
    }
    Ok(plus_fort)
}

/// What reviving a pair reads, BEFORE any write: the weight the pair starts from (the one an
/// archived edge had, never under the forget threshold) and the archive rows to delete once
/// the live edges exist (`FOREACH (x IN stale | DELETE x)`).
fn lire_reveil(db: &ObrainDB, a: NodeId, b: NodeId) -> Result<(f64, Vec<EdgeId>)> {
    let f1 = entre(db, a, b, OUBLIE)?;
    let f2 = entre(db, b, a, OUBLIE)?;
    // `coalesce(f1.weight, f2.weight, 0.5)`.
    let (aller, retour) = (poids_archive(&f1)?, poids_archive(&f2)?);
    let archive = aller.or(retour).unwrap_or(0.5);
    let depart = if archive < PLANCHER_REVIVAL {
        PLANCHER_REVIVAL
    } else {
        archive
    };
    Ok((depart, f1.iter().chain(f2.iter()).map(|x| x.id).collect()))
}

/// Delete the archive rows of a revived pair: LAST, after the live edges, so that a cut
/// leaves the archive (and a retry revives it) rather than neither.
fn oublier_archives(w: &mut Ecriture<'_>, stale: &[EdgeId], methode: &str) -> Result<()> {
    for id in stale {
        supprimer_arete(w, *id, methode)?;
    }
    Ok(())
}

/// Everything a write on the edges of a pair reads, validated BEFORE the first engine write
/// (an error inside `ecritures` would make the whole store indeterminate): every weight
/// readable, the counter a number, `source` a string, the archived weight a number.
fn valider_pair(db: &ObrainDB, a: NodeId, b: NodeId) -> Result<()> {
    for (x, y) in [(a, b), (b, a)] {
        valider_sens(db, x, y)?;
    }
    lire_reveil(db, a, b)?;
    Ok(())
}

/// The same for the `SYNAPSE` edges of ONE direction: what a reinforcement reads of them.
fn valider_sens(db: &ObrainDB, de: NodeId, vers: NodeId) -> Result<()> {
    for e in entre(db, de, vers, SYNAPSE)? {
        e.poids()?;
        e.nombre("reinforcement_count")?;
        if let Some(v) = e.get("source") {
            if v.as_str().is_none() {
                bail!(
                    "arête {SYNAPSE} {:?} → {:?} : `source` n'est pas une chaîne ({v:?}) ; \
                     refusé plutôt que réécrit",
                    e.de,
                    e.vers
                );
            }
        }
    }
    Ok(())
}

/// The per-pair checks done before any write: no parallel `SYNAPSE` edge.
/// `avec_oubli`: also that what a reinforcement or a revival reads is readable, the archived
/// `FORGOTTEN` edges included ([`valider_pair`]); `create_synapses` reads none of it.
fn pair_sans_doublon(db: &ObrainDB, a: NodeId, b: NodeId, avec_oubli: bool) -> Result<()> {
    for (x, y) in [(a, b), (b, a)] {
        sans_doublon(db, x, y, SYNAPSE)?;
    }
    if avec_oubli {
        valider_pair(db, a, b)?;
    }
    Ok(())
}

// ============================================================================
// Dormant projects
// ============================================================================

/// The projects with no human activity (code sync nor chat session) for
/// [`PROJECT_DORMANT_AFTER_DAYS`] days: their energy is frozen. As Neo4j's
/// `dormant_project_ids`, from the project and chat indexes.
pub(super) fn projets_endormis(etat: &Etat, now: DateTime<Utc>) -> Result<HashSet<Uuid>> {
    let n = etat.chat.sessions_en_quarantaine();
    if n > 0 {
        bail!(
            "{n} session(s) de chat en quarantaine (illisibles à l'ouverture) : l'activité d'un \
             projet pourrait être sous-estimée, et son énergie gelée à tort"
        );
    }
    let chat = etat.chat.derniere_activite_par_projet();
    let limite = now - Duration::days(PROJECT_DORMANT_AFTER_DAYS);
    let mut v = HashSet::new();
    for p in etat.projets.tous() {
        let active = match (chat.get(&p.slug).copied(), p.last_synced) {
            (None, s) => s,
            (Some(c), None) => Some(c),
            (Some(c), Some(s)) => Some(c.max(s)),
        };
        if active.is_none_or(|a| a < limite) {
            v.insert(p.id);
        }
    }
    Ok(v)
}

pub(super) fn refus_si_notes_en_quarantaine(etat: &Etat, methode: &str) -> Result<()> {
    let n = etat.notes.en_quarantaine();
    if n > 0 {
        bail!(
            "{methode} : {n} nœud(s) Note en quarantaine (illisibles à l'ouverture) : le résultat \
             les manquerait. Neo4j les traite"
        );
    }
    Ok(())
}

pub(super) fn statut_brut_actif(db: &ObrainDB, noeud: NodeId) -> Result<bool> {
    Ok(propriete(db, noeud, "status")?
        .as_ref()
        .and_then(Value::as_str)
        .is_some_and(|s| s == "active"))
}

// ============================================================================
// The methods
// ============================================================================

/// `update_energy_scores` for these notes: what each holds now, decayed since its own stamp. Answers how
/// many changed.
fn energies(
    w: &mut Ecriture<'_>,
    lot: &[Uuid],
    endormis: &HashSet<Uuid>,
    demi_vie: f64,
    now: DateTime<Utc>,
) -> Result<usize> {
    let mut a_faire: Vec<(Uuid, f64, f64)> = Vec::new();
    {
        let etat = w.index()?;
        for id in lot {
            let Some((n, noeud)) = etat.notes.avec_noeud(*id) else {
                continue;
            };
            // `n.status = 'active' AND n.energy > 0.0` on the raw properties.
            if !statut_brut_actif(w.db, noeud)? {
                continue;
            }
            let Some(energie) = nombre_du_noeud(w.db, noeud, "energy")? else {
                continue;
            };
            if energie.is_nan() || energie <= 0.0 {
                continue;
            }
            let get = |cle: &str| {
                super::vues::valeur(w.db, noeud, cle).filter(|v| !matches!(v, Value::Null))
            };
            let stampe = super::date_propriete(&get, "energy_updated_at")?;
            let dort = n.project_id.is_some_and(|p| endormis.contains(&p));
            let jours = match stampe {
                Some(s) if !dort => (now - s).num_milliseconds() as f64 / 86_400_000.0,
                _ => 0.0,
            };
            let nouvelle = energie * (-jours / demi_vie).exp();
            let ramenee = if nouvelle < 0.05 { 0.0 } else { nouvelle };
            a_faire.push((n.id, energie, ramenee));
        }
    }
    let mut publiees = Vec::new();
    let mut mises_a_jour = 0;
    ecritures(w, |w| {
        for (id, avant, apres) in &a_faire {
            // The stamp first, the energy last (the one rule, see the header): a cut between the two
            // loses this decay, the next pass takes it from the new stamp; it can never decay the same
            // days twice.
            let mut p = vec![("energy_updated_at", Value::from(now.to_rfc3339()))];
            if (avant - apres).abs() > 0.001 {
                p.push(("energy", Value::from(*apres)));
                mises_a_jour += 1;
            }
            publiees.extend(note::poser_proprietes_de_note(w, *id, p)?);
        }
        Ok(())
    })?;
    w.rendre_durable()?;
    let mut etat = w.index_mut()?;
    for e in publiees {
        etat.notes.publier_entree(e);
    }
    Ok(mises_a_jour)
}

impl ObrainGraphStore {
    // ---- synapses ----------------------------------------------------------

    pub(super) async fn synapses_creer(
        &self,
        note_id: Uuid,
        voisins: &[(Uuid, f64)],
    ) -> Result<usize> {
        self.synapses_creer_entre(note_id, voisins, false).await
    }

    /// `create_synapses` (`croise: false`, two `Note`s) and `create_cross_entity_synapses`
    /// (`croise: true`, a `Note` or a `Decision` at each end).
    pub(super) async fn synapses_creer_entre(
        &self,
        source: Uuid,
        voisins: &[(Uuid, f64)],
        croise: bool,
    ) -> Result<usize> {
        if voisins.is_empty() {
            return Ok(0);
        }
        if let Some((nid, p)) = voisins.iter().find(|(_, p)| !p.is_finite()) {
            bail!("non-finite synapse weight {p} for neighbor {nid}");
        }
        let voisins = voisins.to_vec();
        let methode = if croise {
            "create_cross_entity_synapses"
        } else {
            "create_synapses"
        };
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (src, cibles) = {
                    let etat = w.index()?;
                    let trouver = |id: Uuid| -> Result<Option<NodeId>> {
                        if croise {
                            Ok(bout(&etat, id, methode)?.map(|b| b.noeud))
                        } else {
                            noeud_de_note(&etat, id, methode)
                        }
                    };
                    let Some(src) = trouver(source)? else {
                        return Ok(0);
                    };
                    let mut cibles = Vec::new();
                    for (id, p) in &voisins {
                        if let Some(n) = trouver(*id)? {
                            cibles.push((n, *p));
                        }
                    }
                    (src, cibles)
                };
                for (n, _) in &cibles {
                    pair_sans_doublon(w.db, src, *n, false)?;
                }
                let mut lignes = 0usize;
                ecritures(w, |w| {
                    for (cible, p) in &cibles {
                        for (de, vers) in [(src, *cible), (*cible, src)] {
                            fusionner(
                                w,
                                de,
                                vers,
                                vec![
                                    ("weight", Value::from(*p)),
                                    ("created_at", Value::from(maintenant())),
                                    ("source", Value::from("cosine")),
                                ],
                                |_| Ok(vec![("weight", Value::from(*p))]),
                            )?;
                            lignes += 1;
                        }
                    }
                    Ok(())
                })?;
                w.rendre_durable()?;
                Ok(lignes)
            },
        )
        .await
    }

    pub(super) async fn synapses_lire(&self, note_id: Uuid) -> Result<Vec<(Uuid, f64)>> {
        self.lire(move |db, etat| {
            let Some(n) = noeud_de_note(etat, note_id, "get_synapses")? else {
                return Ok(Vec::new());
            };
            // `DISTINCT neighbor.id, s.weight`: a neighbour linked in both directions with
            // two different weights answers twice.
            let mut lignes: BTreeSet<(Uuid, u64)> = BTreeSet::new();
            let mut poids: BTreeMap<u64, f64> = BTreeMap::new();
            for a in synapses_autour(db, n)? {
                let autre = a.autre_que(n);
                if genre_de(db, autre)? != Some(Genre::Note) {
                    continue;
                }
                let p = a.poids()?;
                lignes.insert((id_du_noeud(db, autre)?, p.to_bits()));
                poids.insert(p.to_bits(), p);
            }
            let mut v: Vec<(Uuid, f64)> =
                lignes.into_iter().map(|(id, b)| (id, poids[&b])).collect();
            // ORDER BY weight DESC, neighbor_id DESC.
            v.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
            Ok(v)
        })
    }

    pub(super) async fn synapses_supprimer(&self, note_id: Uuid) -> Result<usize> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let aretes = {
                    let etat = w.index()?;
                    let Some(n) = noeud_de_note(&etat, note_id, "delete_synapses")? else {
                        return Ok(0);
                    };
                    incidentes(w.db, n)?
                };
                let total = aretes.len();
                ecritures(w, |w| {
                    for a in &aretes {
                        supprimer_arete(w, a.id, "delete_synapses")?;
                    }
                    Ok(())
                })?;
                w.rendre_durable()?;
                Ok(total)
            },
        )
        .await
    }

    pub(super) async fn synapses_poids(&self, projet: Option<Uuid>) -> Result<Vec<f64>> {
        self.lire(move |db, etat| {
            let mut v = Vec::new();
            match projet {
                Some(pid) => {
                    refus_si_notes_en_quarantaine(etat, "get_all_synapse_weights")?;
                    if etat.projets.noeud_de(pid).is_none() {
                        return Ok(v);
                    }
                    // (p:Project)-[:HAS_NOTE]->(n1:Note)-[s:SYNAPSE]->(n2:Note)
                    for (_, noeud) in etat.notes.du_projet(pid) {
                        for a in synapses_de(db, noeud, Direction::Outgoing)? {
                            if genre_de(db, a.vers)? == Some(Genre::Note) {
                                v.push(a.poids()?);
                            }
                        }
                    }
                }
                None => {
                    // MATCH ()-[s:SYNAPSE]->(): every SYNAPSE edge. Only a note or a
                    // decision carries one.
                    for etiquette in ["Note", "Decision"] {
                        for noeud in etiquettes::noeuds(db, etiquette) {
                            for a in synapses_de(db, noeud, Direction::Outgoing)? {
                                v.push(a.poids()?);
                            }
                        }
                    }
                }
            }
            v.sort_by(|a, b| a.total_cmp(b));
            Ok(v)
        })
    }

    pub(super) async fn synapses_du_projet(
        &self,
        projet: Uuid,
        poids_min: f64,
    ) -> Result<Vec<(String, String, f64)>> {
        self.lire(move |db, etat| {
            refus_si_notes_en_quarantaine(etat, "get_project_note_synapses")?;
            let notes = etat.notes.du_projet(projet);
            let dans: HashMap<NodeId, Uuid> = notes.iter().map(|(id, n)| (*n, *id)).collect();
            let mut v: Vec<(String, String, f64)> = Vec::new();
            for (a_id, noeud) in &notes {
                for s in synapses_de(db, *noeud, Direction::Outgoing)? {
                    let Some(b_id) = dans.get(&s.vers) else {
                        continue;
                    };
                    let p = s.poids()?;
                    // `s.weight >= $min_weight AND a.id < b.id`
                    if p >= poids_min && a_id.to_string() < b_id.to_string() {
                        v.push((a_id.to_string(), b_id.to_string(), p));
                    }
                }
            }
            // ORDER BY s.weight DESC, source_id DESC, target_id DESC.
            v.sort_by(|a, b| {
                b.2.total_cmp(&a.2)
                    .then_with(|| b.0.cmp(&a.0))
                    .then_with(|| b.1.cmp(&a.1))
            });
            Ok(v)
        })
    }

    /// The `SYNAPSE` graph skill detection reads: current notes of one project, from the
    /// edge to the edge, weight over `poids_min`, the audit-trail notes of skill evolution
    /// left out.
    pub(super) async fn synapses_graphe(
        &self,
        projet: Uuid,
        poids_min: f64,
    ) -> Result<Vec<(String, String, f64)>> {
        self.lire(move |db, etat| {
            refus_si_notes_en_quarantaine(etat, "get_synapse_graph")?;
            let notes = etat.notes.du_projet(projet);
            let mut admis: HashMap<NodeId, Uuid> = HashMap::new();
            for (id, noeud) in &notes {
                let Some((n, _, _)) = etat.notes.consulter(*id) else {
                    continue;
                };
                // The raw status and `superseded_by`, as the Cypher reads them.
                let courant = propriete(db, *noeud, "status")?
                    .as_ref()
                    .and_then(Value::as_str)
                    .is_some_and(|s| s == "active" || s == "needs_review");
                let remplacee = propriete(db, *noeud, "superseded_by")?.is_some();
                if courant && !remplacee && n.created_by != "skill-evolution" {
                    admis.insert(*noeud, *id);
                }
            }
            let mut v: Vec<(String, String, f64)> = Vec::new();
            for (a_id, noeud) in admis.iter().map(|(n, i)| (*i, *n)) {
                for s in synapses_de(db, noeud, Direction::Outgoing)? {
                    let Some(b_id) = admis.get(&s.vers) else {
                        continue;
                    };
                    let p = s.poids()?;
                    if p > poids_min {
                        v.push((a_id.to_string(), b_id.to_string(), p));
                    }
                }
            }
            v.sort_by(|a, b| {
                b.2.total_cmp(&a.2)
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.1.cmp(&b.1))
            });
            v.truncate(10_000);
            Ok(v)
        })
    }

    pub(super) async fn synapses_renforcer(&self, ids: &[Uuid], boost: f64) -> Result<usize> {
        if ids.len() < 2 {
            bail!(
                "reinforce_synapses needs at least 2 note ids (got {})",
                ids.len()
            );
        }
        fini(boost, "boost")?;
        let ids = ids.to_vec();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let plan = Self::plan_de_notes(w, &ids, "reinforce_synapses", |a, b| {
                    // `a.project_id IS NOT NULL AND a.project_id <> '' AND
                    // a.project_id = b.project_id AND a.id <> b.id`
                    a.0 != b.0 && a.1.is_some() && a.1 == b.1
                })?;
                ecritures(w, |w| {
                    for (de, vers) in &plan.renforcer {
                        let now = maintenant();
                        mettre_a_jour(w, *de, *vers, |s| renforcement(s, boost, &now))?;
                    }
                    for (a, b) in &plan.ecrire {
                        let (depart, stale) = lire_reveil(w.db, *a, *b)?;
                        let now = maintenant();
                        for (de, vers) in [(*a, *b), (*b, *a)] {
                            fusionner(
                                w,
                                de,
                                vers,
                                vec![
                                    ("weight", Value::from(depart)),
                                    ("created_at", Value::from(now.clone())),
                                    ("last_reinforced_at", Value::from(now.clone())),
                                    ("reinforcement_count", Value::from(1_i64)),
                                    ("source", Value::from("coactivation")),
                                ],
                                |s| renforcement(s, boost, &now),
                            )?;
                        }
                        oublier_archives(w, &stale, "reinforce_synapses")?;
                    }
                    Ok(())
                })?;
                w.rendre_durable()?;
                Ok(plan.synapses())
            },
        )
        .await
    }

    /// `coactivate_session`: the pair logic of `reinforce_synapses`, scoped to `projet`, with a
    /// fixed `+0.2` and the provenance on each edge.
    pub(super) async fn synapses_coactiver(
        &self,
        projet: Uuid,
        notes: &[Uuid],
        session: Uuid,
        regle: String,
        mesure: String,
        date: String,
    ) -> Result<usize> {
        if notes.len() < 2 {
            return Ok(0);
        }
        // `AccountableProvenance` proves the three are non-empty and bounds nothing; an edge is
        // created outside `poser`, so its values must stay small (never out of the WAL).
        for (nom, v) in [("rule", &regle), ("measure", &mesure), ("at", &date)] {
            if v.len() > BORNE_PROVENANCE {
                bail!(
                    "coactivate_session : `{nom}` de la provenance fait {} octets, au plus \
                     {BORNE_PROVENANCE} sont admis (la provenance est une courte déclaration)",
                    v.len()
                );
            }
        }
        let notes = notes.to_vec();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let plan = Self::plan_de_notes(w, &notes, "coactivate_session", |a, b| {
                    // `a.project_id = $project AND b.project_id = $project AND a.id <> b.id`
                    a.0 != b.0 && a.1 == Some(projet) && b.1 == Some(projet)
                })?;
                let provenance = |mut v: Vec<(&'static str, Value)>| {
                    v.push(("rule", Value::from(regle.clone())));
                    v.push(("measure", Value::from(mesure.clone())));
                    v.push(("at", Value::from(date.clone())));
                    v.push(("last_session", Value::from(session.to_string())));
                    v
                };
                // What it writes on an edge that exists. `decayed_at` on BOTH directions: the
                // next forgetting pass must not charge one for the time before this call.
                let renforcee = |s: &Arete, now: &str| -> Result<Vec<(&'static str, Value)>> {
                    let mut v = provenance(vec![
                        ("reinforcement_count", compte_suivant(s)?),
                        ("last_reinforced_at", Value::from(now.to_string())),
                        ("decayed_at", Value::from(now.to_string())),
                    ]);
                    v.push(("weight", poids_renforce(s, 0.2)?));
                    Ok(v)
                };
                ecritures(w, |w| {
                    for (de, vers) in &plan.renforcer {
                        let now = maintenant();
                        mettre_a_jour(w, *de, *vers, |s| renforcee(s, &now))?;
                    }
                    for (a, b) in &plan.ecrire {
                        let (depart, stale) = lire_reveil(w.db, *a, *b)?;
                        let now = maintenant();
                        for (de, vers) in [(*a, *b), (*b, *a)] {
                            let creation = provenance(vec![
                                ("weight", Value::from(depart)),
                                ("created_at", Value::from(now.clone())),
                                ("reinforcement_count", Value::from(1_i64)),
                                ("source", Value::from("coactivation")),
                                ("last_reinforced_at", Value::from(now.clone())),
                                ("decayed_at", Value::from(now.clone())),
                            ]);
                            fusionner(w, de, vers, creation, |s| renforcee(s, &now))?;
                        }
                        oublier_archives(w, &stale, "coactivate_session")?;
                    }
                    Ok(())
                })?;
                w.rendre_durable()?;
                Ok(plan.synapses())
            },
        )
        .await
    }

    /// What the pairs `i < j` of `ids` that both exist as notes and satisfy `garde` (given each
    /// side's `(id, project)`) may write under the degree ceiling, after the checks that must
    /// precede any write. The rule is [`plan_pairs`], shared by every store; a pair it refuses
    /// keeps its archive.
    #[allow(clippy::type_complexity)]
    fn plan_de_notes(
        w: &Ecriture<'_>,
        ids: &[Uuid],
        methode: &str,
        garde: impl Fn((Uuid, Option<Uuid>), (Uuid, Option<Uuid>)) -> bool,
    ) -> Result<PlanDePaires> {
        let etat = w.index()?;
        let mut tenues: HashMap<Uuid, (NodeId, Option<Uuid>)> = HashMap::new();
        for id in ids {
            if let Some(n) = noeud_de_note(&etat, *id, methode)? {
                let projet = etat.notes.consulter(*id).and_then(|(n, _, _)| n.project_id);
                tenues.insert(*id, (n, projet));
            }
        }
        let mut candidates: Vec<(Uuid, Uuid)> = Vec::new();
        for i in 0..ids.len() {
            for j in (i + 1)..ids.len() {
                let (Some(a), Some(b)) = (tenues.get(&ids[i]), tenues.get(&ids[j])) else {
                    continue;
                };
                if garde((ids[i], a.1), (ids[j], b.1)) {
                    candidates.push((ids[i], ids[j]));
                }
            }
        }

        // The outgoing degree of each candidate (every `SYNAPSE` leaving it, towards a note or a
        // decision) and the directed edges already drawn inside the set.
        let noeuds: HashMap<Uuid, NodeId> = candidates
            .iter()
            .flat_map(|(a, b)| [*a, *b])
            .filter_map(|id| tenues.get(&id).map(|(n, _)| (id, *n)))
            .collect();
        let ids_par_noeud: HashMap<NodeId, Uuid> = noeuds.iter().map(|(id, n)| (*n, *id)).collect();
        let mut degre: HashMap<Uuid, usize> = HashMap::new();
        let mut existantes: HashSet<(Uuid, Uuid)> = HashSet::new();
        for (id, noeud) in &noeuds {
            let sortantes = aretes_de(w.db, *noeud, Direction::Outgoing, SYNAPSE)?;
            degre.insert(*id, sortantes.len());
            existantes.extend(
                sortantes
                    .iter()
                    .filter_map(|a| ids_par_noeud.get(&a.vers))
                    .map(|vers| (*id, *vers)),
            );
        }
        let max_degree = DecayPolicy::default().max_degree;
        let plan = plan_pairs(&candidates, &mut degre, &existantes, max_degree);

        let en_noeuds = |v: Vec<(Uuid, Uuid)>| -> Vec<(NodeId, NodeId)> {
            v.iter().map(|(a, b)| (noeuds[a], noeuds[b])).collect()
        };
        let plan = PlanDePaires {
            ecrire: en_noeuds(plan.write),
            renforcer: en_noeuds(plan.reinforce),
        };
        for (a, b) in &plan.ecrire {
            pair_sans_doublon(w.db, *a, *b, true)?;
        }
        for (de, vers) in &plan.renforcer {
            sans_doublon(w.db, *de, *vers, SYNAPSE)?;
            valider_sens(w.db, *de, *vers)?;
        }
        Ok(plan)
    }

    pub(super) async fn synapses_affaiblir(
        &self,
        id: Uuid,
        quantite: f64,
        seuil: f64,
    ) -> Result<usize> {
        fini(quantite, "amount")?;
        fini(seuil, "prune_threshold")?;
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (noeud, aretes) = {
                    let etat = w.index()?;
                    let Some(b) = bout(&etat, id, "weaken_node_synapses")? else {
                        return Ok(0);
                    };
                    (b.noeud, incidentes(w.db, b.noeud)?)
                };
                let mien = projet_du_noeud(w.db, noeud)?;
                // A synapse that crosses two known projects is left alone.
                let mut retenues: Vec<(Arete, f64)> = Vec::new();
                for a in aretes {
                    let autre = if a.de == noeud { a.vers } else { a.de };
                    let leur = projet_du_noeud(w.db, autre)?;
                    let permis = match (&mien, &leur) {
                        (Some(x), Some(y)) => x == y,
                        _ => true,
                    };
                    if permis {
                        let p = a.poids()?;
                        retenues.push((a, p));
                    }
                }
                let n = retenues.len();
                ecritures(w, |w| {
                    for (a, p) in &retenues {
                        let nouveau = p - quantite;
                        if nouveau < seuil {
                            supprimer_arete(w, a.id, "weaken_node_synapses")?;
                        } else {
                            w.etape()?;
                            w.poser_arete(a.id, "weight", Value::from(nouveau));
                        }
                    }
                    Ok(())
                })?;
                w.rendre_durable()?;
                Ok(n)
            },
        )
        .await
    }

    pub(super) async fn synapses_croisees(&self, id: Uuid) -> Result<Vec<(Uuid, f64, String)>> {
        self.lire(move |db, etat| {
            let Some(b) = bout(etat, id, "get_cross_entity_synapses")? else {
                return Ok(Vec::new());
            };
            let mut lignes: BTreeSet<(Uuid, u64, &'static str)> = BTreeSet::new();
            for a in synapses_autour(db, b.noeud)? {
                let autre = a.autre_que(b.noeud);
                let Some(genre) = genre_de(db, autre)? else {
                    continue;
                };
                lignes.insert((id_du_noeud(db, autre)?, a.poids()?.to_bits(), genre.nom()));
            }
            let mut v: Vec<(Uuid, f64, String)> = lignes
                .into_iter()
                .map(|(i, p, g)| (i, f64::from_bits(p), g.to_string()))
                .collect();
            v.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
            Ok(v)
        })
    }

    pub(super) async fn notes_sans_synapse(
        &self,
        limite: usize,
        decalage: usize,
        projet: Option<Uuid>,
    ) -> Result<(Vec<Note>, usize)> {
        self.lire(move |db, etat| {
            refus_si_notes_en_quarantaine(etat, "list_notes_needing_synapses")?;
            if projet.is_some_and(|p| etat.projets.noeud_de(p).is_none()) {
                return Ok((Vec::new(), 0));
            }
            let mut v: Vec<&Note> = Vec::new();
            for (n, noeud) in etat.notes.toutes_avec_noeud() {
                if projet.is_some() && n.project_id != projet {
                    continue;
                }
                // Use the published index for the current status and embedding.
                if !etat.notes.avec_vecteur_actif(n.id) {
                    continue;
                }
                if !synapses_de(db, noeud, Direction::Outgoing)?.is_empty() {
                    continue;
                }
                v.push(n);
            }
            v.sort_by(|a, b| {
                a.created_at
                    .cmp(&b.created_at)
                    .then_with(|| a.id.cmp(&b.id))
            });
            let total = v.len();
            if total == 0 || limite == 0 {
                return Ok((Vec::new(), total));
            }
            Ok((
                v.into_iter().skip(decalage).take(limite).cloned().collect(),
                total,
            ))
        })
    }

    pub(super) async fn decisions_sans_synapse(
        &self,
        limite: usize,
        decalage: usize,
    ) -> Result<(Vec<DecisionNode>, usize)> {
        self.lire(move |db, etat| {
            let n = etat.decisions.en_quarantaine();
            if n > 0 {
                bail!(
                    "list_decisions_needing_synapses : {n} nœud(s) Decision en quarantaine \
                     (illisibles à l'ouverture) : le résultat les manquerait"
                );
            }
            let mut v: Vec<&DecisionNode> = Vec::new();
            for (d, noeud) in etat.decisions.avec_vecteur() {
                if synapses_de(db, noeud, Direction::Outgoing)?.is_empty() {
                    v.push(d);
                }
            }
            v.sort_by(|a, b| {
                a.decided_at
                    .cmp(&b.decided_at)
                    .then_with(|| a.id.cmp(&b.id))
            });
            let total = v.len();
            if total == 0 || limite == 0 {
                return Ok((Vec::new(), total));
            }
            Ok((
                v.into_iter().skip(decalage).take(limite).cloned().collect(),
                total,
            ))
        })
    }

    pub(super) async fn liens_de_notes_du_projet(
        &self,
        projet: Uuid,
    ) -> Result<Vec<(String, String, String)>> {
        self.lire_le_graphe_indexe(move |db, etat| {
            refus_si_notes_en_quarantaine(etat, "get_project_note_entity_links")?;
            let mut v: Vec<(String, String, String)> = Vec::new();
            for (note, genre, cible, entite) in etat.notes.liens_du_projet(db, etat, projet)? {
                // `COALESCE(e.path, e.id, e.hash)`: the target's `path` property when it has
                // one, else its id (the hash of a commit).
                let id = match propriete(db, cible, "path")? {
                    Some(p) => p
                        .as_str()
                        .map(str::to_string)
                        .ok_or_else(|| anyhow!("nœud {cible:?} : `path` n'est pas une chaîne"))?,
                    None => entite,
                };
                // Neo4j drops a row with an empty id or entity id.
                if !id.is_empty() {
                    v.push((note.to_string(), genre.to_string(), id));
                }
            }
            v.sort();
            Ok(v)
        })
        .await
    }

    // ---- energy and scars --------------------------------------------------

    pub(super) async fn energie_mettre_a_jour(&self, demi_vie: f64) -> Result<usize> {
        if !(demi_vie.is_finite() && demi_vie > 0.0) {
            bail!(
                "update_energy_scores : `half_life_days` doit être un nombre strictement positif \
                 (reçu {demi_vie})"
            );
        }
        let now = Utc::now();
        let (notes, endormis) = self.lire(|_, etat| {
            refus_si_notes_en_quarantaine(etat, "update_energy_scores")?;
            let notes: Vec<Uuid> = etat.notes.toutes_avec_noeud().map(|(n, _)| n.id).collect();
            Ok((notes, projets_endormis(etat, now)?))
        })?;
        let endormis = Arc::new(endormis);
        let mut mises_a_jour = 0;
        // Every note of the base: by batches, so that nobody waits for the whole.
        for lot in notes.chunks(ENERGIE_PAR_LOT) {
            let (lot, endormis) = (lot.to_vec(), endormis.clone());
            let lot = self.un_lot(move |s| {
                s.ecrire(
                    || (),
                    move |(), w: &mut Ecriture<'_>| energies(w, &lot, &endormis, demi_vie, now),
                )
            });
            mises_a_jour += lot.await?;
        }
        Ok(mises_a_jour)
    }

    pub(super) async fn energie_renforcer(&self, id: Uuid, quantite: f64) -> Result<()> {
        fini(quantite, "amount")?;
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let noeud = {
                    let etat = w.index()?;
                    match noeud_de_note(&etat, id, "boost_energy")? {
                        Some(n) => n,
                        None => return Ok(()),
                    }
                };
                // `coalesce(n.energy, 1.0)`: the raw property, not the index.
                let courante = nombre_du_noeud(w.db, noeud, "energy")?.unwrap_or(1.0);
                let nouvelle = if courante + quantite > 1.0 {
                    1.0
                } else {
                    courante + quantite
                };
                let now = Utc::now().to_rfc3339();
                let entree = ecritures(w, |w| {
                    note::poser_proprietes_de_note(
                        w,
                        id,
                        vec![
                            ("last_activated", Value::from(now.clone())),
                            ("energy_updated_at", Value::from(now.clone())),
                            ("energy", Value::from(nouvelle)),
                        ],
                    )
                })?;
                w.rendre_durable()?;
                if let Some(e) = entree {
                    w.index_mut()?.notes.publier_entree(e);
                }
                Ok(())
            },
        )
        .await
    }

    pub(super) async fn reactivations_suivre(&self, ids: &[Uuid]) -> Result<usize> {
        if ids.is_empty() {
            return Ok(0);
        }
        let mut fois: BTreeMap<Uuid, i64> = BTreeMap::new();
        for id in ids {
            *fois.entry(*id).or_insert(0) += 1;
        }
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let mut a_faire: Vec<(Uuid, i64, i64)> = Vec::new();
                {
                    let etat = w.index()?;
                    for (id, n) in &fois {
                        if noeud_de_note(&etat, *id, "track_reactivation")?.is_some() {
                            let courant = etat
                                .notes
                                .consulter(*id)
                                .map_or(0, |(note, _, _)| note.reactivation_count);
                            a_faire.push((*id, *n, courant));
                        }
                    }
                }
                let now = Utc::now().to_rfc3339();
                let mut publiees = Vec::new();
                let mut lignes = 0usize;
                ecritures(w, |w| {
                    for (id, n, courant) in &a_faire {
                        // One row per id of the list: a repeated id counts, and adds, each time.
                        let e = note::poser_proprietes_de_note(
                            w,
                            *id,
                            vec![
                                ("last_reactivated", Value::from(now.clone())),
                                ("reactivation_count", Value::from(courant + n)),
                            ],
                        )?;
                        if let Some(e) = e {
                            publiees.push(e);
                            lignes += *n as usize;
                        }
                    }
                    Ok(())
                })?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                for e in publiees {
                    etat.notes.publier_entree(e);
                }
                Ok(lignes)
            },
        )
        .await
    }

    pub(super) async fn energie_initialiser(&self, projet: Option<Uuid>) -> Result<usize> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let mut a_faire: Vec<(Uuid, Value)> = Vec::new();
                {
                    let etat = w.index()?;
                    refus_si_notes_en_quarantaine(&etat, "init_note_energy")?;
                    for (n, noeud) in etat.notes.toutes_avec_noeud() {
                        if projet.is_some() && n.project_id != projet {
                            continue;
                        }
                        // `n.energy IS NULL`: absent on the node, which the decoded note
                        // (energy defaults to 1.0) cannot tell.
                        if propriete(w.db, noeud, "energy")?.is_some() {
                            continue;
                        }
                        // `coalesce(n.last_confirmed_at, n.created_at, datetime())`, as stored.
                        let depart = match propriete(w.db, noeud, "last_confirmed_at")? {
                            Some(v) => v,
                            None => match propriete(w.db, noeud, "created_at")? {
                                Some(v) => v,
                                None => instant(Utc::now()),
                            },
                        };
                        a_faire.push((n.id, depart));
                    }
                }
                let n = a_faire.len();
                let mut publiees = Vec::new();
                ecritures(w, |w| {
                    for (id, depart) in &a_faire {
                        // The energy last: a cut leaves a note that the next call finishes.
                        let e = note::poser_proprietes_de_note(
                            w,
                            *id,
                            vec![
                                ("last_activated", depart.clone()),
                                ("energy", Value::from(1.0_f64)),
                            ],
                        )?;
                        publiees.extend(e);
                    }
                    Ok(())
                })?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                for e in publiees {
                    etat.notes.publier_entree(e);
                }
                Ok(n)
            },
        )
        .await
    }

    pub(super) async fn cicatrices_appliquer(&self, ids: &[Uuid], increment: f64) -> Result<usize> {
        if ids.is_empty() {
            return Ok(0);
        }
        fini(increment, "increment")?;
        let mut fois: BTreeMap<Uuid, usize> = BTreeMap::new();
        for id in ids {
            *fois.entry(*id).or_insert(0) += 1;
        }
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let mut notes: Vec<(Uuid, f64, usize)> = Vec::new();
                let mut decisions: Vec<(Uuid, f64, usize)> = Vec::new();
                {
                    let etat = w.index()?;
                    for (id, n) in &fois {
                        if noeud_de_note(&etat, *id, "apply_scars")?.is_some() {
                            let s = etat
                                .notes
                                .consulter(*id)
                                .map_or(0.0, |(x, _, _)| x.scar_intensity);
                            notes.push((*id, s, *n));
                        }
                        if noeud_de_decision(&etat, *id, "apply_scars")?.is_some() {
                            let s = etat
                                .decisions
                                .decision(*id)
                                .map_or(0.0, |d| d.scar_intensity);
                            decisions.push((*id, s, *n));
                        }
                    }
                }
                // One row per id of the list: a repeated id is scarred each time, capped at 1.0.
                let monter = |depart: f64, n: usize| {
                    let mut s = depart;
                    for _ in 0..n {
                        s = if s + increment > 1.0 {
                            1.0
                        } else {
                            s + increment
                        };
                    }
                    s
                };
                let total = notes.iter().chain(decisions.iter()).map(|x| x.2).sum();
                let mut pub_notes = Vec::new();
                let mut pub_decisions = Vec::new();
                ecritures(w, |w| {
                    for (id, s, n) in &notes {
                        let e = note::poser_proprietes_de_note(
                            w,
                            *id,
                            vec![("scar_intensity", Value::from(monter(*s, *n)))],
                        )?;
                        pub_notes.extend(e);
                    }
                    for (id, s, n) in &decisions {
                        let e = decision::poser_proprietes_de_decision(
                            w,
                            *id,
                            vec![("scar_intensity", Value::from(monter(*s, *n)))],
                        )?;
                        pub_decisions.extend(e);
                    }
                    Ok(())
                })?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                for e in pub_notes {
                    etat.notes.publier_entree(e);
                }
                for e in pub_decisions {
                    etat.decisions.publier_entree(e);
                }
                Ok(total)
            },
        )
        .await
    }

    pub(super) async fn cicatrices_guerir(&self, id: Uuid) -> Result<bool> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (note_tenue, decision_tenue) = {
                    let etat = w.index()?;
                    (
                        noeud_de_note(&etat, id, "heal_scars")?.is_some(),
                        noeud_de_decision(&etat, id, "heal_scars")?.is_some(),
                    )
                };
                // Note first; the decision only when it is not a note.
                if note_tenue {
                    let e = ecritures(w, |w| {
                        note::poser_proprietes_de_note(
                            w,
                            id,
                            vec![("scar_intensity", Value::from(0.0_f64))],
                        )
                    })?;
                    w.rendre_durable()?;
                    if let Some(e) = e {
                        w.index_mut()?.notes.publier_entree(e);
                    }
                    return Ok(true);
                }
                if decision_tenue {
                    let e = ecritures(w, |w| {
                        decision::poser_proprietes_de_decision(
                            w,
                            id,
                            vec![("scar_intensity", Value::from(0.0_f64))],
                        )
                    })?;
                    w.rendre_durable()?;
                    if let Some(e) = e {
                        w.index_mut()?.decisions.publier_entree(e);
                    }
                    return Ok(true);
                }
                Ok(false)
            },
        )
        .await
    }

    pub(super) async fn persona_energie_limitee(
        &self,
        persona_id: Uuid,
        boost: f64,
        plafond: f64,
    ) -> Result<bool> {
        fini(boost, "boost")?;
        fini(plafond, "max_per_cycle")?;
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(e) = Self::entree_persona(w, persona_id)? else {
                    return Ok(false);
                };
                let accumule = e.persona.energy_boost_accumulated;
                // `COALESCE(acc, 0.0) + $boost <= $max`
                if accumule + boost > plafond {
                    return Ok(false);
                }
                let energie = e.persona.energy;
                let proprietes = vec![
                    ("updated_at", Value::from(Utc::now().to_rfc3339())),
                    // The accumulator BEFORE the energy: a cut charges a boost that was not
                    // given (a boost lost), and can never give a boost that is not charged
                    // (the cap exceeded).
                    ("energy_boost_accumulated", Value::from(accumule + boost)),
                    (
                        "energy",
                        Value::from(if energie + boost > 1.0 {
                            1.0
                        } else {
                            energie + boost
                        }),
                    ),
                ];
                ecritures(w, |w| {
                    persona::ecrire_proprietes_de_persona(w, persona_id, proprietes)
                })?;
                Ok(true)
            },
        )
        .await
    }

    // ---- deep maintenance ----------------------------------------------------

    pub(super) async fn maintenance_profonde_lire(&self) -> Result<Vec<(Uuid, DateTime<Utc>)>> {
        self.lire(|db, _| {
            // Every `Project` node of the base, readable or not: an unreadable one refuses.
            let mut v = Vec::new();
            for noeud in etiquettes::noeuds(db, "Project") {
                let get = |cle: &str| {
                    db.get_node(noeud).and_then(|n| {
                        n.get_property(cle)
                            .filter(|v| !matches!(v, Value::Null))
                            .cloned()
                    })
                };
                let Some(at) = super::date_propriete(&get, PROJET_DEEP)? else {
                    continue;
                };
                v.push((id_du_noeud(db, noeud)?, at));
            }
            v.sort();
            Ok(v)
        })
    }

    pub(super) async fn maintenance_profonde_marquer(&self, projet: Uuid) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                project::ecrire_propriete_de_projet(w, projet, PROJET_DEEP, instant(Utc::now()))?;
                Ok(())
            },
        )
        .await
    }
}

// ============================================================================
// C05 — tranche PO, TEST SEULEMENT : le vrai `spread` sur les synapses de PO
// ============================================================================

/// C05 (plan bf3ab074). Le rappel par propagation sur les arêtes `SYNAPSE` que
/// PO écrit aujourd'hui, par le VRAI `obrain_cognitive::activation::spread`
/// (dépendance de DEV, feature `synapse` seule). Rien n'est branché en
/// production, rien n'écrit la colonne native.
///
/// # Contrat de conversion et de validation (lecture)
///
/// - **Source du poids** : la propriété d'arête `weight` (f64) écrite par
///   `synapses_creer_entre`, rendue telle quelle (aucune quantification).
/// - **Jamais la colonne native** : `SynapseStore` lit `EdgeRecord.weight_u16`,
///   que PO n'écrit pas. Mesuré au même pin (banc C05 `decalage_poids.rs`,
///   14d03cc08) : propriété `0.9`, lecteur natif `0.0`.
/// - **Validation** : un poids absent, non numérique, non fini ou hors `[0, 1]`
///   est une erreur nommée, jamais un zéro ni une borne.
/// - **Orientation** : PO écrit une arête par sens ; le port lit `Outgoing`
///   seul, chaque voisin une fois, avec le poids DE CE SENS.
/// - **Portée avant production** : le `project_id` du voisin est lu au nœud et
///   comparé AVANT de lire le poids et de rendre le voisin. La graine elle-même
///   est vérifiée avant `spread`.
/// - **Pas de carte partielle** : `ActivationSource::neighbors` rend un `Vec`.
///   Le port garde, par appel de `rappeler`, la première erreur ; ensuite il ne
///   rend plus rien, et `rappeler` refuse la carte entière.
///
/// # Limites d'`aretes_de` (ce que « filtrer avant » veut dire)
///
/// `aretes_de` HYDRATE chaque arête `SYNAPSE` du nœud (`lire_arete` copie toutes
/// les propriétés, `weight` compris) AVANT que la portée du voisin soit connue.
/// Le vrai filtre précède la VALIDATION du poids et la PROPAGATION, pas sa
/// LECTURE : le poids d'une arête hors périmètre est lu en mémoire, jamais
/// validé, jamais rendu à `spread`. Conséquence nommée : une arête listée mais
/// illisible (arête pendante) fait échouer le parcours même si son voisin est hors
/// périmètre — la portée n'est pas un bouclier contre une erreur de lecture.
/// Prouvé par `le_poids_hors_perimetre_est_hydrate_mais_jamais_valide`.
///
/// # Conversion vers le natif : pas de conversion globale muette
///
/// L'ancienne lecture peut porter DEUX poids f64 directionnels distincts pour
/// une paire ; `SynapseKey` natif ne garde qu'une paire NON DIRIGÉE en Q0.16.
/// L'essai (`essai_sur_copie_*`) ne fait que classer, sur une COPIE jetable :
/// candidates = paires réciproques de même poids, les deux bouts dans le projet
/// autorisé ; tout le reste est compté par motif (asymétrie, périmètre, données
/// invalides). Il n'écrit ni colonne ni propriété : la représentation durable
/// des paires directionnelles n'est pas choisie ici (besoin amont).
///
/// # Critères de parité (non atteints)
///
/// 1. même ensemble de voisins, au périmètre près ;
/// 2. `q16(w) = round_demi_hors_zéro(f32(w) · 65535)` (règle mesurée au banc,
///    verdict 3faafcef), écart `≤ 1/(2·65535)` ;
/// 3. aucune arête PO à colonne nulle quand `weight > 0` — ROUGE aujourd'hui.
///
/// # Défaut amont connu
///
/// `mark_visited` (activation.rs, pin 345d5ea7) indexe `id + hop·max_hop` : un
/// rappel borné en sauts dépend de l'ordre des NodeId. Le trajet n'est prouvé
/// ici que sur une fixture dont les bits sont vérifiés distincts ; le témoin
/// d'invariance reste ROUGE (`#[ignore]`) jusqu'au correctif amont.
#[cfg(test)]
mod c05_port {
    use std::path::Path;
    use std::sync::Mutex;

    use obrain_cognitive::activation::{spread, ActivationMap, ActivationSource, SpreadConfig};

    use super::*;
    use crate::neo4j::models::{ProjectNode, ProjectProfile};
    use crate::neo4j::traits::{AnalyticsStore, NoteStore, ProjectStore};
    use crate::notes::NoteType;
    use crate::obrain::Creation;

    /// La configuration du banc C05 (`c05-native-witness`, `recall::config`).
    fn config() -> SpreadConfig {
        SpreadConfig {
            max_hops: 3,
            min_propagated_energy: 0.01,
            decay_factor: 0.6,
            activation_threshold: 0.0,
            max_activated_nodes: 0,
            causal_boost: 1.0,
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    struct Avis {
        voisin: NodeId,
        projet: Option<String>,
        admis: bool,
    }

    /// Le poids d'une arête PO, validé : nombre fini dans `[0, 1]`.
    fn poids_valide(a: &Arete) -> Result<f64> {
        let w = a.poids()?;
        if !w.is_finite() || !(0.0..=1.0).contains(&w) {
            bail!(
                "arête {SYNAPSE} {:?} → {:?} : `weight` {w} hors [0, 1]",
                a.de,
                a.vers
            );
        }
        Ok(w)
    }

    /// Le helper PO, FAILLIBLE : les voisins admis de `n`, triés par UUID.
    /// La portée est lue et journalisée avant toute lecture de poids.
    fn voisins_admis(
        db: &ObrainDB,
        n: NodeId,
        perimetre: &str,
        journal: &mut Vec<Avis>,
    ) -> Result<Vec<(NodeId, f64)>> {
        let mut admis: Vec<(Uuid, NodeId, f64)> = Vec::new();
        for a in aretes_de(db, n, Direction::Outgoing, SYNAPSE)? {
            let autre = a.vers;
            if autre == n {
                continue;
            }
            let projet = projet_du_noeud(db, autre)?;
            let ok = projet.as_deref() == Some(perimetre);
            journal.push(Avis {
                voisin: autre,
                projet,
                admis: ok,
            });
            if !ok {
                continue;
            }
            admis.push((id_du_noeud(db, autre)?, autre, poids_valide(&a)?));
        }
        admis.sort_by_key(|(u, _, _)| *u);
        Ok(admis.into_iter().map(|(_, n, w)| (n, w)).collect())
    }

    /// L'état d'UN rappel. `Mutex` et non `RefCell` : le trait impose
    /// `Send + Sync`. Pas d'instantané préconstruit : il lirait le poids de
    /// voisins que la portée refuse, et au-delà de ce que `spread` visite.
    #[derive(Default)]
    struct EtatRappel {
        journal: Vec<Avis>,
        erreur: Option<anyhow::Error>,
        appels_apres_erreur: usize,
    }

    struct PortPo<'a> {
        db: &'a ObrainDB,
        perimetre: String,
        etat: Mutex<EtatRappel>,
    }

    impl ActivationSource for PortPo<'_> {
        fn neighbors(&self, n: NodeId) -> Vec<(NodeId, f64)> {
            let mut e = self.etat.lock().unwrap_or_else(|p| p.into_inner());
            if e.erreur.is_some() {
                e.appels_apres_erreur += 1;
                return Vec::new();
            }
            let EtatRappel {
                journal, erreur, ..
            } = &mut *e;
            match voisins_admis(self.db, n, &self.perimetre, journal) {
                Ok(v) => v,
                Err(x) => {
                    *erreur = Some(x);
                    Vec::new()
                }
            }
        }
    }

    /// LA porte de sortie : graine autorisée vérifiée AVANT `spread`, carte
    /// refusée entière si une lecture a échoué pendant le parcours.
    fn rappeler(
        db: &ObrainDB,
        graine: NodeId,
        perimetre: &str,
    ) -> Result<(ActivationMap, EtatRappel)> {
        if genre_de(db, graine)? != Some(Genre::Note) {
            bail!("graine {graine:?} refusée : pas une note");
        }
        match projet_du_noeud(db, graine)? {
            Some(p) if p == perimetre => {}
            autre => bail!("graine {graine:?} refusée : projet {autre:?} hors du périmètre"),
        }
        let port = PortPo {
            db,
            perimetre: perimetre.to_string(),
            etat: Mutex::default(),
        };
        let carte = spread(&[(graine, 1.0)], &port, &config());
        let mut etat = port.etat.into_inner().unwrap_or_else(|p| p.into_inner());
        if let Some(e) = etat.erreur.take() {
            let mut cles: Vec<NodeId> = carte.keys().copied().collect();
            cles.sort_unstable();
            return Err(e.context(format!(
                "carte partielle de {} nœuds {cles:?} refusée ({} appels après l'erreur)",
                carte.len(),
                etat.appels_apres_erreur
            )));
        }
        Ok((carte, etat))
    }

    fn projet(nom: &str) -> ProjectNode {
        let id = Uuid::new_v4();
        ProjectNode {
            id,
            name: nom.into(),
            slug: format!("c05-{nom}-{id}"),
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
            profile: ProjectProfile::Software,
        }
    }

    fn note(p: Option<Uuid>, t: &str) -> Note {
        Note::new(p, NoteType::Observation, t.into(), "c05".into())
    }

    /// Le NodeId d'une note, résolu par son UUID dans l'index de ce backend.
    fn noeud(store: &ObrainGraphStore, id: Uuid) -> NodeId {
        store
            .lire(|_, etat| Ok(noeud_de_note(etat, id, "c05")?.expect("note indexée")))
            .unwrap()
    }

    /// Réécrit le poids d'UN sens, par le point de passage unique.
    async fn poser_poids(store: &ObrainGraphStore, de: Uuid, vers: Uuid, v: Value) {
        let (a, b) = (noeud(store, de), noeud(store, vers));
        let e = store
            .lire(|db, _| Ok(entre(db, a, b, SYNAPSE)?[0].id))
            .unwrap();
        store
            .ecrire(
                || (),
                move |(), w: &mut Ecriture<'_>| {
                    w.poser_arete(e, "weight", v);
                    Ok(())
                },
            )
            .await
            .unwrap();
    }

    struct Monde {
        store: ObrainGraphStore,
        alpha: Uuid,
        graine: Uuid,
        f1: Uuid,
        f2: Uuid,
        b1: Uuid,
        globale: Uuid,
    }

    /// Deux projets, de vraies notes (UUID, `project_id`), les synapses posées
    /// par l'adaptateur (`create_synapses`, les deux sens). `f1–b1` traverse
    /// vers beta ; `f1–globale` vise une note sans projet.
    async fn monde() -> Monde {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let (pa, pb) = (projet("alpha"), projet("beta"));
        store.create_project(&pa).await.unwrap();
        store.create_project(&pb).await.unwrap();
        let (graine, f1, f2) = (
            note(Some(pa.id), "graine"),
            note(Some(pa.id), "f1"),
            note(Some(pa.id), "f2"),
        );
        let b1 = note(Some(pb.id), "pont b1");
        let globale = note(None, "globale");
        for n in [&graine, &f1, &f2, &b1, &globale] {
            store.create_note(n).await.unwrap();
        }
        store
            .create_synapses(graine.id, &[(f1.id, 0.9), (f2.id, 0.8)])
            .await
            .unwrap();
        store
            .create_synapses(f1.id, &[(b1.id, 0.95), (globale.id, 0.7)])
            .await
            .unwrap();
        Monde {
            store,
            alpha: pa.id,
            graine: graine.id,
            f1: f1.id,
            f2: f2.id,
            b1: b1.id,
            globale: globale.id,
        }
    }

    // ---- le helper faillible --------------------------------------------

    #[tokio::test]
    async fn le_poids_rendu_est_la_propriete_weight_exacte() {
        let m = monde().await;
        let (g, f1, f2) = (
            noeud(&m.store, m.graine),
            noeud(&m.store, m.f1),
            noeud(&m.store, m.f2),
        );
        let v = m
            .store
            .lire(|db, _| voisins_admis(db, g, &m.alpha.to_string(), &mut Vec::new()))
            .unwrap();
        let mut attendu = vec![(m.f1, f1, 0.9), (m.f2, f2, 0.8)];
        attendu.sort_by_key(|(u, _, _)| *u);
        assert_eq!(
            v,
            attendu
                .into_iter()
                .map(|(_, n, w)| (n, w))
                .collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    async fn le_projet_est_filtre_avant_de_produire_un_voisin() {
        let m = monde().await;
        let (f1, g, b1, gl) = (
            noeud(&m.store, m.f1),
            noeud(&m.store, m.graine),
            noeud(&m.store, m.b1),
            noeud(&m.store, m.globale),
        );
        let (v, journal, sortantes) = m
            .store
            .lire(|db, _| {
                let sortantes: Vec<NodeId> = aretes_de(db, f1, Direction::Outgoing, SYNAPSE)?
                    .iter()
                    .map(|a| a.vers)
                    .collect();
                let mut journal = Vec::new();
                let v = voisins_admis(db, f1, &m.alpha.to_string(), &mut journal)?;
                Ok((v, journal, sortantes))
            })
            .unwrap();
        assert!(
            sortantes.contains(&b1) && sortantes.contains(&gl),
            "{sortantes:?}"
        );
        assert_eq!(v, vec![(g, 0.9)], "seule la graine alpha est produite");
        let avis = |n: NodeId| journal.iter().find(|a| a.voisin == n).cloned();
        assert_eq!(
            avis(b1).map(|a| (a.projet.is_some(), a.admis)),
            Some((true, false))
        );
        assert_eq!(avis(gl).map(|a| (a.projet, a.admis)), Some((None, false)));
    }

    #[tokio::test]
    async fn un_voisin_par_paire_malgre_les_deux_sens_ecrits() {
        let m = monde().await;
        let (g, f1) = (noeud(&m.store, m.graine), noeud(&m.store, m.f1));
        let (sortant, entrant) = m
            .store
            .lire(|db, _| {
                Ok((
                    entre(db, g, f1, SYNAPSE)?.len(),
                    entre(db, f1, g, SYNAPSE)?.len(),
                ))
            })
            .unwrap();
        assert_eq!((sortant, entrant), (1, 1));
        let v = m
            .store
            .lire(|db, _| voisins_admis(db, g, &m.alpha.to_string(), &mut Vec::new()))
            .unwrap();
        assert_eq!(v.iter().filter(|(n, _)| *n == f1).count(), 1);
        // Poids DIFFÉRENTS dans les deux sens : chaque sens rend le sien, sans
        // moyenne ni choix (le port ne lit que le sens sortant).
        poser_poids(&m.store, m.f1, m.graine, Value::Float64(0.5)).await;
        let (de_g, de_f1) = m
            .store
            .lire(|db, _| {
                let p = m.alpha.to_string();
                Ok((
                    voisins_admis(db, g, &p, &mut Vec::new())?,
                    voisins_admis(db, f1, &p, &mut Vec::new())?,
                ))
            })
            .unwrap();
        let poids =
            |v: &[(NodeId, f64)], n: NodeId| v.iter().find(|(x, _)| *x == n).map(|(_, w)| *w);
        assert_eq!(poids(&de_g, f1), Some(0.9), "graine → f1");
        assert_eq!(poids(&de_f1, g), Some(0.5), "f1 → graine");
    }

    /// `aretes_de` lit la propriété d'une arête hors périmètre ; la validation du
    /// poids et la propagation viennent après la portée, et ne la voient jamais.
    #[tokio::test]
    async fn le_poids_hors_perimetre_est_hydrate_mais_jamais_valide() {
        let m = monde().await;
        poser_poids(&m.store, m.f1, m.b1, Value::from("illisible")).await;
        let (f1, g, b1) = (
            noeud(&m.store, m.f1),
            noeud(&m.store, m.graine),
            noeud(&m.store, m.b1),
        );
        let v = m
            .store
            .lire(|db, _| {
                let brutes = aretes_de(db, f1, Direction::Outgoing, SYNAPSE)?;
                let pont = brutes
                    .iter()
                    .find(|a| a.vers == b1)
                    .expect("arête du pont hydratée par aretes_de");
                assert!(pont.poids().is_err(), "la propriété illisible a été lue");
                voisins_admis(db, f1, &m.alpha.to_string(), &mut Vec::new())
            })
            .unwrap();
        assert_eq!(v, vec![(g, 0.9)], "le pont n'est ni validé ni rendu");
    }

    #[test]
    fn un_poids_absent_non_numerique_ou_hors_borne_refuse() {
        let arete = |w: Option<Value>| Arete {
            id: EdgeId(1),
            de: NodeId(1),
            vers: NodeId(2),
            p: w.into_iter().map(|v| ("weight".to_string(), v)).collect(),
        };
        assert_eq!(poids_valide(&arete(Some(Value::from(0.7)))).unwrap(), 0.7);
        for refus in [
            None,
            Some(Value::from("0.7")),
            Some(Value::from(f64::NAN)),
            Some(Value::from(1.5)),
            Some(Value::from(-0.1)),
        ] {
            assert!(
                poids_valide(&arete(refus.clone())).is_err(),
                "{refus:?} accepté"
            );
        }
    }

    // ---- le vrai spread -----------------------------------------------------

    /// Trajet prouvé sur une fixture SANS collision de bit, vérifiée avant :
    /// si les NodeId alloués collisionnent, le test le dit au lieu de changer
    /// l'attendu. Énergies calculées à la main avec les poids f64 DIRECTIONNELS
    /// (q16 donnerait f1 = 0,540004… : écart ≥ 4e-6, très au-dessus de 1e-12).
    #[tokio::test]
    async fn spread_reel_sur_fixture_sans_collision() {
        let m = monde().await;
        let (g, f1, f2, b1, gl) = (
            noeud(&m.store, m.graine),
            noeud(&m.store, m.f1),
            noeud(&m.store, m.f2),
            noeud(&m.store, m.b1),
            noeud(&m.store, m.globale),
        );
        // Les (nœud, saut) que spread marque ici : graine/0, f1/1, f2/1, graine/2.
        let bits: Vec<u64> = [(g, 0u64), (f1, 1), (f2, 1), (g, 2)]
            .iter()
            .map(|(n, h)| n.0 + h * 3)
            .collect();
        let mut uniques = bits.clone();
        uniques.sort_unstable();
        uniques.dedup();
        assert_eq!(
            uniques.len(),
            bits.len(),
            "fixture en collision de bit {bits:?} : ce trajet ne prouverait rien (défaut amont)"
        );

        let (carte, etat) = m
            .store
            .lire(|db, _| rappeler(db, g, &m.alpha.to_string()))
            .unwrap();
        let mut cles: Vec<NodeId> = carte.keys().copied().collect();
        cles.sort_unstable();
        let mut attendu = vec![g, f1, f2];
        attendu.sort_unstable();
        assert_eq!(
            cles, attendu,
            "b1 et la note globale ne doivent jamais entrer"
        );
        assert!(!carte.contains_key(&b1) && !carte.contains_key(&gl));
        let (e_f1, e_f2) = (0.9 * 0.6, 0.8 * 0.6);
        // La file suit le tri par UUID : le PREMIER de f1/f2 réempile la graine au
        // saut 2 ; l'autre n'ajoute que son énergie (bit graine/2 déjà marqué).
        let retour = if m.f1 < m.f2 {
            e_f1 * 0.9 * 0.6
        } else {
            e_f2 * 0.8 * 0.6
        };
        let attendu_g = 1.0 + e_f1 * 0.9 * 0.6 + e_f2 * 0.8 * 0.6;
        for (n, e) in [
            (g, attendu_g),
            (f1, e_f1 + retour * 0.9 * 0.6),
            (f2, e_f2 + retour * 0.8 * 0.6),
        ] {
            assert!(
                (carte[&n] - e).abs() < 1e-12,
                "{n:?} : {} vs {e}",
                carte[&n]
            );
        }
        assert!(etat.journal.iter().any(|a| a.voisin == b1 && !a.admis));
        assert!(etat
            .journal
            .iter()
            .any(|a| a.voisin == gl && a.projet.is_none() && !a.admis));
    }

    #[tokio::test]
    async fn une_graine_hors_perimetre_est_refusee_avant_spread() {
        let m = monde().await;
        let alpha = m.alpha.to_string();
        for graine in [m.b1, m.globale] {
            let n = noeud(&m.store, graine);
            let err = m
                .store
                .lire(|db, _| rappeler(db, n, &alpha))
                .err()
                .expect("graine hors périmètre acceptée");
            assert!(err.to_string().contains("graine"), "{err:#}");
        }
    }

    /// Une lecture invalide AU MILIEU du parcours, sur une chaîne
    /// graine → f1 → f2 → f3 dont l'arête f2 → f3 est illisible. À l'erreur,
    /// la carte tient EXACTEMENT les trois nœuds {graine, f1, f2} (f3 n'est
    /// jamais atteint) : elle est refusée entière, ses trois clés nommées. Une
    /// carte « non vide » (la graine seule) ne suffirait pas à le prouver.
    #[tokio::test]
    async fn une_erreur_en_cours_de_parcours_refuse_la_carte_partielle() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let pa = projet("alpha");
        store.create_project(&pa).await.unwrap();
        let (graine, f1, f2, f3) = (
            note(Some(pa.id), "graine"),
            note(Some(pa.id), "f1"),
            note(Some(pa.id), "f2"),
            note(Some(pa.id), "f3"),
        );
        for n in [&graine, &f1, &f2, &f3] {
            store.create_note(n).await.unwrap();
        }
        store
            .create_synapses(graine.id, &[(f1.id, 0.9)])
            .await
            .unwrap();
        store.create_synapses(f1.id, &[(f2.id, 0.8)]).await.unwrap();
        store.create_synapses(f2.id, &[(f3.id, 0.7)]).await.unwrap();
        poser_poids(&store, f2.id, f3.id, Value::from("illisible")).await;
        let (g, n1, n2) = (
            noeud(&store, graine.id),
            noeud(&store, f1.id),
            noeud(&store, f2.id),
        );
        // Les (nœud, saut) marqués avant l'erreur : graine/0, f1/1, graine/2,
        // f2/2, f1/3. Une collision de bit rendrait le décompte sans valeur.
        let bits: Vec<u64> = [(g, 0u64), (n1, 1), (g, 2), (n2, 2), (n1, 3)]
            .iter()
            .map(|(n, h)| n.0 + h * 3)
            .collect();
        let mut uniques = bits.clone();
        uniques.sort_unstable();
        uniques.dedup();
        assert_eq!(
            uniques.len(),
            bits.len(),
            "fixture en collision de bit {bits:?} : ce trajet ne prouverait rien (défaut amont)"
        );

        let err = store
            .lire(|db, _| rappeler(db, g, &pa.id.to_string()))
            .err()
            .expect("carte partielle acceptée");
        let texte = format!("{err:#}");
        let mut attendu = vec![g, n1, n2];
        attendu.sort_unstable();
        assert!(
            texte.contains(&format!("carte partielle de 3 nœuds {attendu:?} refusée")),
            "trois nœuds exacts attendus : {texte}"
        );
        assert!(texte.contains("n'est pas un nombre"), "{texte}");
        // Après l'erreur, au plus l'expansion de la graine réempilée au saut 2
        // (selon l'ordre des UUID) : jamais d'autre lecture.
        assert!(
            texte.contains("(0 appels après") || texte.contains("(1 appels après"),
            "{texte}"
        );
    }

    /// ROUGE attendu au pin, même collision qu'au banc C05 (`collision_visite`,
    /// ca3e1f192), par le vrai `spread` lié à PO. Ne pas l'« arranger » :
    /// il passe au vert avec le correctif amont, pas avant.
    #[test]
    #[ignore = "défaut amont obrain mark_visited (id + hop·max_hop) : rouge au pin 345d5ea7"]
    fn invariance_amont_du_parcours_a_l_ordre_des_ids() {
        struct Chaine(Vec<(u64, u64)>);
        impl ActivationSource for Chaine {
            fn neighbors(&self, n: NodeId) -> Vec<(NodeId, f64)> {
                self.0
                    .iter()
                    .filter(|(a, _)| *a == n.0)
                    .map(|(_, b)| (NodeId(*b), 1.0))
                    .collect()
            }
        }
        let atteint = |a: u64, b: u64| {
            spread(
                &[(NodeId(7), 1.0)],
                &Chaine(vec![(7, a), (a, b), (b, 100)]),
                &config(),
            )
            .contains_key(&NodeId(100))
        };
        assert!(atteint(6, 30), "témoin sans collision");
        assert!(
            atteint(6, 3),
            "b=3 au saut 2 masqué par a=6 au saut 1 (bit 9)"
        );
    }

    // ---- l'essai de conversion, sur copie jetable, sans écriture -------------

    #[derive(Debug, Default, PartialEq)]
    struct Essai {
        /// (uuid min, uuid max, poids f64 commun, q16).
        candidates: Vec<(Uuid, Uuid, f64, u16)>,
        asymetrie: usize,
        perimetre: usize,
        invalides: usize,
    }

    /// La règle mesurée au banc : f32, produit en f32, arrondi demi hors zéro.
    fn q16(w: f64) -> u16 {
        f64::from((w as f32) * 65535.0_f32).round() as u16
    }

    /// Classe les paires `SYNAPSE` touchant `noeuds` (qui doit être TOUTES les
    /// notes de la base : un bout absent ferait voir une paire à un seul sens).
    fn classer(db: &ObrainDB, noeuds: &[NodeId], perimetre: &str) -> Result<Essai> {
        let mut paires: BTreeMap<(u64, u64), (Vec<Arete>, Vec<Arete>)> = BTreeMap::new();
        for &n in noeuds {
            for a in aretes_de(db, n, Direction::Outgoing, SYNAPSE)? {
                if a.vers == a.de {
                    continue;
                }
                let cle = (a.de.0.min(a.vers.0), a.de.0.max(a.vers.0));
                let cote = paires.entry(cle).or_default();
                if a.de.0 == cle.0 {
                    cote.0.push(a);
                } else {
                    cote.1.push(a);
                }
            }
        }
        let mut essai = Essai::default();
        for ((x, y), (ab, ba)) in paires {
            let (x, y) = (NodeId(x), NodeId(y));
            // Périmètre d'abord : aucun poids d'une paire refusée n'est lu.
            let dedans = |n| projet_du_noeud(db, n).map(|p| p.as_deref() == Some(perimetre));
            if !(dedans(x)? && dedans(y)?) {
                essai.perimetre += 1;
                continue;
            }
            if ab.len() > 1 || ba.len() > 1 {
                essai.invalides += 1; // arêtes parallèles : aucune n'est choisie
                continue;
            }
            let (Some(a), Some(b)) = (ab.first(), ba.first()) else {
                essai.asymetrie += 1; // un seul sens
                continue;
            };
            let (Ok(wa), Ok(wb)) = (poids_valide(a), poids_valide(b)) else {
                essai.invalides += 1;
                continue;
            };
            if wa.to_bits() != wb.to_bits() {
                essai.asymetrie += 1; // deux poids directionnels distincts
                continue;
            }
            let (ux, uy) = (id_du_noeud(db, x)?, id_du_noeud(db, y)?);
            let (u1, u2) = if ux < uy { (ux, uy) } else { (uy, ux) };
            essai.candidates.push((u1, u2, wa, q16(wa)));
        }
        essai.candidates.sort_by_key(|(a, b, _, _)| (*a, *b));
        Ok(essai)
    }

    async fn ouvrir(chemin: &Path) -> ObrainGraphStore {
        let chemin = chemin.to_path_buf();
        tokio::task::spawn_blocking(move || ObrainGraphStore::open(chemin, Creation::Permise))
            .await
            .unwrap()
            .unwrap()
    }

    fn copier(de: &Path, vers: &Path) {
        std::fs::create_dir_all(vers).unwrap();
        for e in std::fs::read_dir(de).unwrap() {
            let e = e.unwrap();
            let cible = vers.join(e.file_name());
            if e.file_type().unwrap().is_dir() {
                copier(&e.path(), &cible);
            } else {
                std::fs::copy(e.path(), &cible).unwrap();
            }
        }
    }

    /// Chaque arête SYNAPSE des notes, (de, vers, valeur brute de `weight`).
    fn poids_bruts(store: &ObrainGraphStore, notes: &[Uuid]) -> Vec<(Uuid, Uuid, Option<Value>)> {
        let mut v = Vec::new();
        for &u in notes {
            let n = noeud(store, u);
            for a in store
                .lire(|db, _| aretes_de(db, n, Direction::Outgoing, SYNAPSE))
                .unwrap()
            {
                let vers = store.lire(|db, _| id_du_noeud(db, a.vers)).unwrap();
                v.push((u, vers, a.get("weight").cloned()));
            }
        }
        v.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
        v
    }

    #[tokio::test]
    async fn essai_sur_copie_classe_les_paires_sans_rien_ecrire() {
        let dir = tempfile::tempdir().unwrap();
        let (source, copie) = (dir.path().join("source"), dir.path().join("copie"));
        let (pa, pb) = (projet("alpha"), projet("beta"));
        let (g, f1, f2, f3) = (
            note(Some(pa.id), "g"),
            note(Some(pa.id), "f1"),
            note(Some(pa.id), "f2"),
            note(Some(pa.id), "f3"),
        );
        let (b1, gl) = (note(Some(pb.id), "b1"), note(None, "globale"));
        let notes = [g.id, f1.id, f2.id, f3.id, b1.id, gl.id];
        {
            let s = ouvrir(&source).await;
            s.create_project(&pa).await.unwrap();
            s.create_project(&pb).await.unwrap();
            for n in [&g, &f1, &f2, &f3, &b1, &gl] {
                s.create_note(n).await.unwrap();
            }
            // 2 candidates, 2 hors périmètre, 1 asymétrique, 1 invalide.
            s.create_synapses(g.id, &[(f1.id, 0.9), (f2.id, 0.8), (f3.id, 0.5)])
                .await
                .unwrap();
            s.create_synapses(f1.id, &[(b1.id, 0.95), (gl.id, 0.7)])
                .await
                .unwrap();
            s.create_synapses(f2.id, &[(f3.id, 0.6)]).await.unwrap();
            poser_poids(&s, f3.id, f2.id, Value::from(0.65)).await;
            poser_poids(&s, g.id, f3.id, Value::from("illisible")).await;
            s.close().await.unwrap();
        }
        let avant = {
            let s = ouvrir(&source).await;
            let p = poids_bruts(&s, &notes);
            s.close().await.unwrap();
            p
        };
        copier(&source, &copie);

        let mut essais = Vec::new();
        for _ in 0..2 {
            // Rejeu : fermer, rouvrir la COPIE, reclasser.
            let s = ouvrir(&copie).await;
            let ids: Vec<NodeId> = notes.iter().map(|u| noeud(&s, *u)).collect();
            essais.push(
                s.lire(|db, _| classer(db, &ids, &pa.id.to_string()))
                    .unwrap(),
            );
            s.close().await.unwrap();
        }
        assert_eq!(
            essais[0], essais[1],
            "rejeu non idempotent après réouverture"
        );
        let e = &essais[0];
        let paire = |a: Uuid, b: Uuid| if a < b { (a, b) } else { (b, a) };
        let mut attendu = vec![
            (paire(g.id, f1.id), 0.9, 58982u16),
            (paire(g.id, f2.id), 0.8, 52428u16),
        ];
        attendu.sort_by_key(|(p, _, _)| *p);
        assert_eq!(
            e.candidates,
            attendu
                .into_iter()
                .map(|((a, b), w, q)| (a, b, w, q))
                .collect::<Vec<_>>()
        );
        assert_eq!((e.perimetre, e.asymetrie, e.invalides), (2, 1, 1), "{e:?}");

        // Les f64 d'origine, source ET copie, sont intacts : l'essai n'écrit rien.
        for base in [&source, &copie] {
            let s = ouvrir(base).await;
            assert_eq!(poids_bruts(&s, &notes), avant, "{base:?} modifiée");
            s.close().await.unwrap();
        }
    }
}
