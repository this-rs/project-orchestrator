//! The epistemic layer on obrain: what was read (`Source`, `Ingestion`, `Observation`), what
//! was concluded from it (`Deduction`), how both were revised (`RevisionEntry`), the
//! consultations (`ConsultRun`) and the reasoning trees they activate
//! (`PersistedReasoningTree`). The trait `impl`s are in `note.rs` (14 methods of `NoteStore`)
//! and `protocolrun.rs` (2 of `ProtocolRunStore`); each one calls the function written here.
//! The reference is `src/neo4j/epistemic.rs`, with `persona.rs`, `protocol.rs` and
//! `reasoning.rs` beside it for the last four.
//!
//! # Layout
//!
//! The nodes, the properties and the edges Neo4j writes (the drawing at the top of
//! `src/neo4j/epistemic.rs`), plus `(:PersistedReasoningTree)-[:REASONING_FOR]->(:ProtocolRun |
//! :Note)`. An absent option is an absent property.
//!
//! What a read answers is held in [`IndexEpistemique`], rebuilt at open and published once a
//! write is durable: a read never sees half of a write. The scopes and the ranking of the
//! personas also walk, in the engine, the edges between an entity, the code and a persona. A
//! deletion takes those edges away before its fsync, and the index forgets the entity after it:
//! these two reads wait for the writer and see ONE state (`lire_instantane`). Three rules follow.
//! - The far end of an edge to ANOTHER domain (a session, a persona, a project, a workspace, a
//!   protocol run) is held as its id and its engine node ([`Lien`]), and counts only while that
//!   domain still serves this id on this node. Deleting a session or a persona takes its edges
//!   with it, and no deletion has to come here and say so.
//! - An edge whose far end is on disk but not served (quarantined at open) is kept as such: the
//!   answers it would shorten refuse by name (`irresolues`).
//! - The deductions a revision reaches are walked in the engine, not in the index: a deduction
//!   this backend cannot decode is still named, as Neo4j names it.
//!
//! # A revision and its journal are one change
//!
//! Neo4j writes the `retracted` flag (or the `CONTRADICTS` edge) and its `RevisionEntry` in one
//! statement. The engine has no multi-record write, so the journal entry goes first, marked
//! [`EN_COURS`], the change second, the mark last. Opening finishes what a cut left:
//! - a marked withdrawal or restoration sets the flag it names, then loses its mark;
//! - a marked contradiction whose twin entry (the other node's journal) is there draws or
//!   deletes the edge, then loses its mark; without its twin nothing had been changed yet, and
//!   the entry is deleted.
//!
//! So a change is on disk whole, with both its entries, or not at all. An entry without the mark
//! is never acted upon: a migrated base is only read.
//!
//! # The other writes
//!
//! A creation carries its edges under the draft marker (`chat.rs` pattern): a deduction without
//! its premises, or a run without its parent, is a draft that opening deletes. A replay (the
//! same id again) rewrites properties one by one and draws the missing edges: a cut leaves some
//! of the new values, and the retry ends on the same state. `update_consult_run` writes the
//! status LAST: a run is never final without the digest and the spend it was closed with, and a
//! cut update can be sent again. `record_persona_outcome` moves two metrics from what they were,
//! so sending it again adds up: its five properties are one change, under the update marker of
//! `analytics.rs`, which opening finishes (`persona.rs`).
//!
//! # Differences with the Neo4j adapter, all named
//!
//! - **An id is taken once for both labels.** An `Observation` and a `Deduction` of one id are
//!   refused; Neo4j would write the second node, and `MATCH (n {id: …})` would then reach both.
//! - **A quarantined node refuses by name** where Neo4j would match it: as the target of a write
//!   (a source, a premise, a session, a scope) and in the answers it takes part in.
//! - **`epistemic_standing`** refuses only when the answer would be `Valid` while a premise could
//!   not be read: `Retracted` and `ToRevalidate` hold whatever that premise is.
//! - **Orders are total**: the ids `set_retracted` and `set_contradiction` return are sorted
//!   (Neo4j states no order), and two journal entries of one instant keep their creation order.
//! - **`scope_entities` for a persona, and `personas_for_entities`,** walk `KNOWS`, `LINKED_TO`
//!   and `AFFECTS` through files and functions. This backend writes files and functions, and none of
//!   these links to them yet. On a base where no persona knows any, "this persona knows nothing" and
//!   "this could not be stored" would read the same, so both refuse by name; on a base where one
//!   does (a migrated one) they answer what Neo4j answers on that graph. The scope of a
//!   project or of a workspace is served on every base.
//! - **`scope_entities` leaves out what is quarantined** (a note or a decision unreadable at
//!   open), with a warning that gives the count, as the lists do: an allowed set that is short
//!   allows less. What GRANTS a decision to a scope is read on the indexes, what EXCLUDES it on
//!   the base itself: a project, a plan or a task in quarantine grants nothing, and attaches the
//!   decision all the same. Only a project whose id does not read refuses, when some project is
//!   excluded: it could be that one.
//! - **`record_persona_outcome` refuses a `success_rate` that is not a number** (Neo4j would
//!   remove it). An absent one counts as 0.5, as in Neo4j, though a persona without it reads 0.0.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use anyhow::{anyhow, bail, Result};
use chrono::{DateTime, Utc};
use obrain_common::types::{EdgeId, NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::constraint::A_LE_PLAN;
use super::decision::{APPARTIENT, ECLAIRE};
use super::persona::changer_une_persona;
use super::synapse::{aretes_de, entre, id_du_noeud, nombre_du_noeud, propriete, supprimer_arete};
use super::task::{ecritures, poser, A_TACHE, BROUILLON};
use super::trigger::{
    booleen, borne, charger, cle_reservee, date_facultative, date_requise, entier, facultative,
    indexer, instant, json_facultatif, refus_reserve, relire, requise, texte, uuid_facultatif,
    uuid_requis, Lecteur,
};
use super::{Ecriture, Etat, NonPorte, ObrainGraphStore, RapportOuverture};
use crate::epistemic::model::{
    non_finite_spend, persona_after_outcome, CitedNode, ConsultOutcome, ConsultRun,
    ConsultRunUpdate, ConsultScope, ConsultStatus, ConsultTrace, ScopeEntities, TracedDeduction,
};
use crate::epistemic::{
    Change, Deduction, Ingestion, Observation, RevisionRecord, Source, Standing,
};
use crate::neo4j::epistemic::{flag_str, graph_node_of, kind_str, status_str};
use crate::reasoning::ReasoningTree;

const SOURCE: &str = "Source";
const INGESTION: &str = "Ingestion";
const OBSERVATION: &str = "Observation";
const DEDUCTION: &str = "Deduction";
const REVISION: &str = "RevisionEntry";
const CONSULTATION: &str = "ConsultRun";
const ARBRE: &str = "PersistedReasoningTree";

/// The labels this domain writes (`project.rs`, `LABELS_PAR_DOMAINE`).
pub(super) const LABELS: &[&str] = &[
    SOURCE,
    INGESTION,
    OBSERVATION,
    DEDUCTION,
    REVISION,
    CONSULTATION,
    ARBRE,
];

const MOTIVE: &str = "MOTIVATED_BY";
const PORTE_SUR: &str = "OF";
const EXTRAITE: &str = "EXTRACTED_FROM";
const INGEREE: &str = "INGESTED_BY";
const CONTREDIT: &str = "CONTRADICTS";
const DERIVE: &str = "DERIVED_FROM";
const PRODUITE: &str = "PRODUCED_BY";
const CONSULTE: &str = "CONSULTED";
const ACTIVE: &str = "ACTIVATED";
const VOIX: &str = "VOICED_BY";
const RAISONNE: &str = "REASONING_FOR";
const SAIT: &str = "KNOWS";
const LIE: &str = "LINKED_TO";
const AFFECTE: &str = "AFFECTS";

/// On a `RevisionEntry`: the change it records is not known to be applied yet (module doc).
/// Never seen by a reader: a write removes it before it is acknowledged, opening before it
/// serves.
const EN_COURS: &str = "_en_cours";

// ============================================================================
// The other domains
// ============================================================================

/// A domain an edge of this one reaches.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Voisin {
    Session,
    Persona,
    Projet,
    Espace,
    Run,
    Note,
}

impl Voisin {
    fn label(self) -> &'static str {
        match self {
            Voisin::Session => "ChatSession",
            Voisin::Persona => "Persona",
            Voisin::Projet => "Project",
            Voisin::Espace => "Workspace",
            Voisin::Run => "ProtocolRun",
            Voisin::Note => "Note",
        }
    }

    fn du_perimetre(scope: &ConsultScope) -> Self {
        match scope {
            ConsultScope::Persona(_) => Voisin::Persona,
            ConsultScope::Project(_) => Voisin::Projet,
            ConsultScope::Workspace(_) => Voisin::Espace,
        }
    }

    fn perimetre(self, id: Uuid) -> Option<ConsultScope> {
        match self {
            Voisin::Persona => Some(ConsultScope::Persona(id)),
            Voisin::Projet => Some(ConsultScope::Project(id)),
            Voisin::Espace => Some(ConsultScope::Workspace(id)),
            Voisin::Session | Voisin::Run | Voisin::Note => None,
        }
    }

    /// The node on which this domain serves `id`.
    fn sert(self, etat: &Etat, id: Uuid) -> Option<NodeId> {
        match self {
            Voisin::Session => etat.chat.noeud_de_session(id),
            Voisin::Persona => etat.personas.noeud_de(id),
            Voisin::Projet => etat.projets.noeud_de(id),
            Voisin::Espace => etat.espaces.noeud_d_espace(id),
            Voisin::Run => etat.runs.noeud_de(id),
            Voisin::Note => etat.notes.noeud_de(id),
        }
    }

    /// The node of `id`, for a write that draws an edge to it or a read that starts from it.
    /// `Ok(None)`: the base holds no such node. One on disk that its domain does not serve
    /// (quarantined at open) refuses by name; the scan is paid only when nothing is served.
    fn trouver(self, db: &ObrainDB, etat: &Etat, id: Uuid) -> Result<Option<NodeId>> {
        if let Some(noeud) = self.sert(etat, id) {
            return Ok(Some(noeud));
        }
        let voulu = id.to_string();
        let sur_disque = db
            .store()
            .nodes_by_label(self.label())
            .into_iter()
            .any(|n| {
                db.get_node(n).is_some_and(|n| {
                    n.get_property("id").and_then(|v| v.as_str()) == Some(voulu.as_str())
                })
            });
        if sur_disque {
            return Err(refus_reserve(&format!("{} {id}", self.label())));
        }
        Ok(None)
    }
}

/// The far end of an edge to another domain, read or drawn (module doc).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Lien {
    vers: Voisin,
    id: Uuid,
    noeud: NodeId,
}

impl Lien {
    /// `Err` describes a far end that none of `attendus` serves.
    fn lire(
        db: &ObrainDB,
        etat: &Etat,
        noeud: NodeId,
        attendus: &[Voisin],
    ) -> std::result::Result<Self, String> {
        let id = id_du_noeud(db, noeud).map_err(|e| e.to_string())?;
        attendus
            .iter()
            .copied()
            .find(|v| v.sert(etat, id) == Some(noeud))
            .map(|vers| Lien { vers, id, noeud })
            .ok_or_else(|| format!("le nœud {noeud:?} (id {id}) n'est servi par aucun domaine"))
    }

    /// Whether the node is still the one its domain serves: the edge went with it otherwise.
    fn tient(&self, etat: &Etat) -> bool {
        self.vers.sert(etat, self.id) == Some(self.noeud)
    }
}

// ============================================================================
// What a node says
// ============================================================================

/// What a trace cites of a `graph_node` source.
#[derive(Clone, PartialEq, Eq, Debug)]
struct Citation {
    type_: String,
    id: String,
    empreinte: String,
}

fn lire_source(get: Lecteur) -> Result<(Uuid, Option<Citation>)> {
    let id = uuid_requis(get, "id", "nœud Source")?;
    let quoi = format!("source {id}");
    let citation = match requise(get, "kind", &quoi)?.as_str() {
        "page" | "summary" | "document" => None,
        "graph_node" => Some(Citation {
            type_: requise(get, "node_type", &quoi)?,
            id: requise(get, "node_id", &quoi)?,
            empreinte: requise(get, "sha256", &quoi)?,
        }),
        autre => bail!("{quoi} : `kind` inconnu « {autre} »"),
    };
    Ok((id, citation))
}

fn lire_ingestion(get: Lecteur) -> Result<Uuid> {
    uuid_requis(get, "id", "nœud Ingestion")
}

fn lire_arbre(get: Lecteur) -> Result<(Uuid, DateTime<Utc>)> {
    let id = uuid_requis(get, "id", "nœud PersistedReasoningTree")?;
    let le = date_requise(get, "persisted_at", &format!("arbre de raisonnement {id}"))?;
    Ok((id, le))
}

/// What only a deduction says.
#[derive(Clone, PartialEq, Eq, Debug)]
struct Conclusion {
    enonce: String,
    regle: String,
    version: u32,
}

/// What the properties of an observation or of a deduction say: its id, whether it is withdrawn,
/// and what only a deduction says.
type Propos = (Uuid, bool, Option<Conclusion>);

fn lire_observation(get: Lecteur) -> Result<Propos> {
    let id = uuid_requis(get, "id", "nœud Observation")?;
    let retire = booleen(get, "retracted", &format!("observation {id}"))?;
    Ok((id, retire.unwrap_or(false), None))
}

fn lire_deduction(get: Lecteur) -> Result<Propos> {
    let id = uuid_requis(get, "id", "nœud Deduction")?;
    let quoi = format!("déduction {id}");
    let retire = booleen(get, "retracted", &quoi)?;
    let version = entier(get, "rule_version", &quoi)?
        .ok_or_else(|| anyhow!("{quoi} sans propriété `rule_version`"))?;
    Ok((
        id,
        retire.unwrap_or(false),
        Some(Conclusion {
            enonce: requise(get, "statement", &quoi)?,
            regle: requise(get, "rule", &quoi)?,
            version: borne(version, "rule_version", &quoi)?,
        }),
    ))
}

/// A journal entry, and whether it still carries [`EN_COURS`].
fn lire_revision(get: Lecteur) -> Result<(RevisionRecord, bool)> {
    let noeud = uuid_requis(get, "node_id", "nœud RevisionEntry")?;
    let quoi = format!("révision du nœud {noeud}");
    let nom = requise(get, "change", &quoi)?;
    let autre = uuid_facultatif(get, "other_id", &quoi)?;
    let change = Change::from_stored(&nom, autre)
        .ok_or_else(|| anyhow!("{quoi} : changement illisible « {nom} »"))?;
    Ok((
        RevisionRecord {
            node: noeud,
            change,
            cause: requise(get, "cause", &quoi)?,
            at: date_requise(get, "at", &quoi)?,
        },
        get(EN_COURS).is_some(),
    ))
}

fn lire_consultation(get: Lecteur) -> Result<ConsultRun> {
    let id = uuid_requis(get, "id", "nœud ConsultRun")?;
    let quoi = format!("consultation {id}");
    let genre = requise(get, "scope_kind", &quoi)?;
    let scope = ConsultScope::from_parts(&genre, uuid_requis(get, "scope_id", &quoi)?)
        .ok_or_else(|| anyhow!("{quoi} : `scope_kind` inconnu « {genre} »"))?;
    let statut = requise(get, "status", &quoi)?;
    let absente = |cle: &str| anyhow!("{quoi} sans propriété `{cle}`");
    Ok(ConsultRun {
        id,
        question: requise(get, "question", &quoi)?,
        scope,
        scope_reason: requise(get, "scope_reason", &quoi)?,
        status: ConsultStatus::parse(&statut)
            .ok_or_else(|| anyhow!("{quoi} : `status` inconnu « {statut} »"))?,
        budget: json_facultatif(get, "budget_json", &quoi)?
            .ok_or_else(|| absente("budget_json"))?,
        spent: json_facultatif(get, "spent_json", &quoi)?.ok_or_else(|| absente("spent_json"))?,
        digest: json_facultatif(get, "digest_json", &quoi)?,
        motivated_by: uuid_requis(get, "motivated_by", &quoi)?,
        created_at: date_requise(get, "created_at", &quoi)?,
        completed_at: date_facultative(get, "completed_at", &quoi)?,
    })
}

// ============================================================================
// The index
// ============================================================================

struct EntreeSource {
    noeud: NodeId,
    citation: Option<Citation>,
}

struct EntreeIngestion {
    noeud: NodeId,
    /// The sources it is an ingestion `OF`.
    sources: BTreeSet<Uuid>,
}

struct EntreeArbre {
    noeud: NodeId,
    persiste_le: DateTime<Utc>,
    /// The protocol runs it is a `REASONING_FOR`.
    runs: Vec<Lien>,
}

/// An observation, or a deduction (`conclusion`).
struct EntreeNoeud {
    noeud: NodeId,
    retire: bool,
    conclusion: Option<Conclusion>,
    /// `EXTRACTED_FROM` of an observation (sources), `DERIVED_FROM` of a deduction (premises).
    appuis: BTreeSet<Uuid>,
    /// `PRODUCED_BY` (one at most once this backend has written it).
    producteurs: Vec<Lien>,
    /// Whether a `CONTRADICTS` edge touches it.
    conteste: bool,
    /// The support edges whose far end this backend does not hold, described.
    irresolues: Vec<String>,
    /// Why this entry cannot be trusted to say what the base holds: its edges could not be
    /// listed, or a revision that was under way could not be finished.
    incertain: Option<String>,
}

struct EntreeRevision {
    noeud: NodeId,
    fait: RevisionRecord,
}

struct EntreeConsultation {
    noeud: NodeId,
    run: ConsultRun,
    parent: Option<Lien>,
    consulte: Option<Lien>,
    arbre: Option<Uuid>,
    voix: Vec<Lien>,
    /// The edges whose far end this backend does not hold, described.
    irresolues: Vec<String>,
}

/// The epistemic layer, rebuilt at open (module doc).
#[derive(Default)]
pub(super) struct IndexEpistemique {
    sources: HashMap<Uuid, EntreeSource>,
    ingestions: HashMap<Uuid, EntreeIngestion>,
    /// Observations and deductions: a premise is one or the other.
    noeuds: HashMap<Uuid, EntreeNoeud>,
    /// Node id → its entries, oldest first.
    journal: HashMap<Uuid, Vec<EntreeRevision>>,
    consultations: HashMap<Uuid, EntreeConsultation>,
    arbres: HashMap<Uuid, EntreeArbre>,
    /// Keys of the quarantined nodes ([`cle_reservee`]): never taken again.
    reserves: HashSet<String>,
    /// The nodes some journal entry names and could not be read: their journal is short.
    journaux_illisibles: HashSet<Uuid>,
    /// The sessions a quarantined deduction is `PRODUCED_BY`: their traces are short.
    producteurs_illisibles: HashSet<NodeId>,
}

/// The outgoing edges of a node, as `(type, far end)`.
fn sortantes(db: &ObrainDB, noeud: NodeId) -> Result<Vec<(String, NodeId)>> {
    db.store()
        .edges_from(noeud, Direction::Outgoing)
        .into_iter()
        .map(|(cible, arete)| {
            db.get_edge(arete)
                .map(|e| (e.edge_type.to_string(), cible))
                .ok_or_else(|| anyhow!("arête {arete:?} listée par le moteur mais illisible"))
        })
        .collect()
}

/// The id of a node of THIS domain, when `sert` says the index holds that id on that node.
fn interne(
    db: &ObrainDB,
    noeud: NodeId,
    sert: impl Fn(Uuid) -> Option<NodeId>,
) -> std::result::Result<Uuid, String> {
    let id = id_du_noeud(db, noeud).map_err(|e| e.to_string())?;
    if sert(id) == Some(noeud) {
        Ok(id)
    } else {
        Err(format!(
            "le nœud {noeud:?} (id {id}) est illisible ou en double"
        ))
    }
}

/// Whether a `CONTRADICTS` edge touches a node, whatever is at its other end.
fn conteste(db: &ObrainDB, noeud: NodeId) -> Result<bool> {
    Ok(
        !aretes_de(db, noeud, Direction::Outgoing, CONTREDIT)?.is_empty()
            || !aretes_de(db, noeud, Direction::Incoming, CONTREDIT)?.is_empty(),
    )
}

impl EntreeIngestion {
    fn lire(db: &ObrainDB, x: &IndexEpistemique, noeud: NodeId) -> Result<Self> {
        let mut sources = BTreeSet::new();
        for (type_, cible) in sortantes(db, noeud)? {
            // An observation is only written on a source the index serves, so a quarantined
            // one is simply not among them.
            if type_ == PORTE_SUR {
                if let Ok(id) = interne(db, cible, |id| x.sources.get(&id).map(|e| e.noeud)) {
                    sources.insert(id);
                }
            }
        }
        Ok(Self { noeud, sources })
    }
}

impl EntreeArbre {
    fn lire(db: &ObrainDB, etat: &Etat, noeud: NodeId, persiste_le: DateTime<Utc>) -> Result<Self> {
        let mut runs = Vec::new();
        for (type_, cible) in sortantes(db, noeud)? {
            // A tree of a note, or of a run that is not served: no read starts from either.
            if type_ == RAISONNE {
                if let Ok(lien) = Lien::lire(db, etat, cible, &[Voisin::Run]) {
                    runs.push(lien);
                }
            }
        }
        Ok(Self {
            noeud,
            persiste_le,
            runs,
        })
    }
}

impl EntreeNoeud {
    /// The entry of a node, its edges read from the engine: the same reading at open and after
    /// a write, so what a write publishes is what a reopen would find.
    fn lire(
        db: &ObrainDB,
        etat: &Etat,
        x: &IndexEpistemique,
        noeud: NodeId,
        retire: bool,
        conclusion: Option<Conclusion>,
    ) -> Result<Self> {
        let mut e = Self {
            noeud,
            retire,
            conteste: conteste(db, noeud)?,
            appuis: BTreeSet::new(),
            producteurs: Vec::new(),
            irresolues: Vec::new(),
            incertain: None,
            conclusion,
        };
        let deduction = e.conclusion.is_some();
        for (type_, cible) in sortantes(db, noeud)? {
            let appui = match type_.as_str() {
                EXTRAITE if !deduction => {
                    interne(db, cible, |id| x.sources.get(&id).map(|e| e.noeud))
                }
                DERIVE if deduction => interne(db, cible, |id| x.noeud_de(id)),
                PRODUITE if deduction => {
                    // A session that is not served is the voice of no trace: a run it speaks
                    // for has an unresolved `VOICED_BY` of its own, and refuses.
                    if let Ok(lien) = Lien::lire(db, etat, cible, &[Voisin::Session]) {
                        e.producteurs.push(lien);
                    }
                    continue;
                }
                _ => continue,
            };
            match appui {
                Ok(id) => {
                    e.appuis.insert(id);
                }
                Err(raison) => e.irresolues.push(format!("{type_} : {raison}")),
            }
        }
        Ok(e)
    }

    /// [`Self::lire`] for a node on disk, its properties included.
    fn relire(
        db: &ObrainDB,
        etat: &Etat,
        noeud: NodeId,
        decoder: &dyn Fn(Lecteur) -> Result<Propos>,
    ) -> Result<Self> {
        let (_, retire, conclusion) = relire(db, noeud, decoder)?.valeur;
        Self::lire(db, etat, &etat.epistemique, noeud, retire, conclusion)
    }
}

impl EntreeConsultation {
    fn lire(
        db: &ObrainDB,
        etat: &Etat,
        x: &IndexEpistemique,
        noeud: NodeId,
        run: ConsultRun,
    ) -> Result<Self> {
        const PERIMETRES: &[Voisin] = &[Voisin::Persona, Voisin::Projet, Voisin::Espace];
        let mut e = Self {
            noeud,
            run,
            parent: None,
            consulte: None,
            arbre: None,
            voix: Vec::new(),
            irresolues: Vec::new(),
        };
        for (type_, cible) in sortantes(db, noeud)? {
            let lu = match type_.as_str() {
                MOTIVE => {
                    Lien::lire(db, etat, cible, &[Voisin::Session]).map(|l| e.parent = Some(l))
                }
                CONSULTE => Lien::lire(db, etat, cible, PERIMETRES).map(|l| e.consulte = Some(l)),
                VOIX => Lien::lire(db, etat, cible, &[Voisin::Session]).map(|l| e.voix.push(l)),
                ACTIVE => interne(db, cible, |id| x.arbres.get(&id).map(|a| a.noeud))
                    .map(|id| e.arbre = Some(id)),
                _ => continue,
            };
            if let Err(raison) = lu {
                e.irresolues.push(format!("{type_} : {raison}"));
            }
        }
        Ok(e)
    }

    fn relire(db: &ObrainDB, etat: &Etat, noeud: NodeId) -> Result<Self> {
        let run = relire(db, noeud, &lire_consultation)?.valeur;
        Self::lire(db, etat, &etat.epistemique, noeud, run)
    }
}

/// The nodes of a label that `servis` does not hold: quarantined at open.
fn non_servis(db: &ObrainDB, label: &str, servis: &HashSet<NodeId>) -> Vec<NodeId> {
    db.store()
        .nodes_by_label(label)
        .into_iter()
        .filter(|n| !servis.contains(n))
        .collect()
}

impl IndexEpistemique {
    /// Rebuilds the index, after every other domain: the far ends are resolved against theirs.
    /// A node whose edges cannot be listed is quarantined like one that does not decode.
    pub(super) fn reconstruire(db: &ObrainDB, etat: &Etat, rapport: &mut RapportOuverture) -> Self {
        let mut x = Self::default();

        let fiches = charger(db, SOURCE, rapport, &mut x.reserves, &lire_source);
        for (id, f) in indexer(fiches, SOURCE, rapport, |v| v.0) {
            let (noeud, citation) = (f.noeud, f.valeur.1);
            x.sources.insert(id, EntreeSource { noeud, citation });
        }

        let fiches = charger(db, INGESTION, rapport, &mut x.reserves, &lire_ingestion);
        for (id, f) in indexer(fiches, INGESTION, rapport, |v| *v) {
            match EntreeIngestion::lire(db, &x, f.noeud) {
                Ok(e) => {
                    x.ingestions.insert(id, e);
                }
                Err(e) => x.mettre_en_quarantaine(INGESTION, id, &e, rapport),
            }
        }

        let fiches = charger(db, ARBRE, rapport, &mut x.reserves, &lire_arbre);
        for (id, f) in indexer(fiches, ARBRE, rapport, |v| v.0) {
            match EntreeArbre::lire(db, etat, f.noeud, f.valeur.1) {
                Ok(e) => {
                    x.arbres.insert(id, e);
                }
                Err(e) => x.mettre_en_quarantaine(ARBRE, id, &e, rapport),
            }
        }

        x.reconstruire_noeuds(db, etat, rapport);
        x.reconstruire_journal(db, etat, rapport);

        let fiches = charger(
            db,
            CONSULTATION,
            rapport,
            &mut x.reserves,
            &lire_consultation,
        );
        for (id, f) in indexer(fiches, CONSULTATION, rapport, |v| v.id) {
            match EntreeConsultation::lire(db, etat, &x, f.noeud, f.valeur) {
                Ok(e) => {
                    x.consultations.insert(id, e);
                }
                Err(e) => x.mettre_en_quarantaine(CONSULTATION, id, &e, rapport),
            }
        }
        x
    }

    fn mettre_en_quarantaine(
        &mut self,
        label: &str,
        id: Uuid,
        erreur: &anyhow::Error,
        rapport: &mut RapportOuverture,
    ) {
        self.reserves
            .insert(cle_reservee(label, &[&id.to_string()]));
        rapport
            .en_quarantaine
            .push(format!("nœud {label} {id} : {erreur}"));
    }

    fn reconstruire_noeuds(&mut self, db: &ObrainDB, etat: &Etat, rapport: &mut RapportOuverture) {
        // The nodes first, without their edges: a premise is resolved against them.
        for (label, decoder) in [
            (
                OBSERVATION,
                &lire_observation as &dyn Fn(Lecteur) -> Result<Propos>,
            ),
            (DEDUCTION, &lire_deduction),
        ] {
            let fiches = charger(db, label, rapport, &mut self.reserves, decoder);
            for (id, f) in indexer(fiches, label, rapport, |v| v.0) {
                if self.noeuds.contains_key(&id) {
                    let e = anyhow!("id déjà pris par une observation");
                    self.mettre_en_quarantaine(label, id, &e, rapport);
                    continue;
                }
                let (_, retire, conclusion) = f.valeur;
                self.noeuds.insert(
                    id,
                    EntreeNoeud {
                        noeud: f.noeud,
                        retire,
                        conclusion,
                        appuis: BTreeSet::new(),
                        producteurs: Vec::new(),
                        conteste: false,
                        irresolues: Vec::new(),
                        incertain: None,
                    },
                );
            }
        }
        // Then the edges.
        let ids: Vec<Uuid> = self.noeuds.keys().copied().collect();
        for id in ids {
            let e = &self.noeuds[&id];
            match EntreeNoeud::lire(db, etat, self, e.noeud, e.retire, e.conclusion.clone()) {
                Ok(e) => {
                    self.noeuds.insert(id, e);
                }
                // Kept: what rests on it must still find it.
                Err(err) => {
                    rapport
                        .en_quarantaine
                        .push(format!("arêtes du nœud épistémique {id} : {err}"));
                    self.douter(id, &err);
                }
            }
        }
        let servis: HashSet<NodeId> = self.noeuds.values().map(|e| e.noeud).collect();
        for noeud in non_servis(db, DEDUCTION, &servis) {
            for (cible, arete) in db.store().edges_from(noeud, Direction::Outgoing) {
                // An edge that cannot be read may be the one: fail closed.
                if db.get_edge(arete).is_none_or(|e| &*e.edge_type == PRODUITE) {
                    self.producteurs_illisibles.insert(cible);
                }
            }
        }
    }

    /// The journal, and the end of the change a cut left under way (module doc).
    fn reconstruire_journal(&mut self, db: &ObrainDB, etat: &Etat, rapport: &mut RapportOuverture) {
        let mut reserves = HashSet::new();
        let fiches = charger(db, REVISION, rapport, &mut reserves, &lire_revision);
        let servis: HashSet<NodeId> = fiches.iter().map(|f| f.noeud).collect();
        for noeud in non_servis(db, REVISION, &servis) {
            // Neo4j matches an entry on `node_id`: without a readable one it is in no journal.
            let de = db.get_node(noeud).and_then(|n| {
                n.get_property("node_id")
                    .and_then(|v| v.as_str())
                    .and_then(|s| s.parse::<Uuid>().ok())
            });
            self.journaux_illisibles.extend(de);
        }
        let mut en_cours = Vec::new();
        for f in fiches {
            let (fait, marque) = f.valeur;
            if marque {
                en_cours.push((f.noeud, fait.clone()));
            }
            self.inscrire_au_journal(EntreeRevision {
                noeud: f.noeud,
                fait,
            });
        }
        for (entree, fait) in en_cours {
            match self.achever(db, etat, entree, &fait) {
                Ok(true) => rapport.mises_a_jour_achevees += 1,
                Ok(false) => rapport.brouillons_supprimes += 1,
                Err(e) => {
                    let e = e.context(format!(
                        "révision de {} commencée et non achevée",
                        fait.node
                    ));
                    rapport
                        .en_quarantaine
                        .push(format!("nœud {REVISION} {entree:?} : {e:#}"));
                    for id in std::iter::once(fait.node).chain(fait.change.other()) {
                        self.journaux_illisibles.insert(id);
                        self.douter(id, &e);
                    }
                }
            }
        }
    }

    fn douter(&mut self, id: Uuid, raison: &anyhow::Error) {
        if let Some(e) = self.noeuds.get_mut(&id) {
            e.incertain = Some(format!("{raison:#}"));
        }
    }

    /// Finishes (`true`) or forgets (`false`) one change whose entry still carries [`EN_COURS`].
    /// Every step is one engine record and can be taken again: an open cut here is finished by
    /// the next one.
    fn achever(
        &mut self,
        db: &ObrainDB,
        etat: &Etat,
        entree: NodeId,
        fait: &RevisionRecord,
    ) -> Result<bool> {
        let noeud_de = |id: Uuid| {
            self.noeud_de(id)
                .ok_or_else(|| anyhow!("le nœud {id} n'est pas servi"))
        };
        let de = noeud_de(fait.node)?;
        let mut touches = vec![fait.node];
        if let Some(autre) = fait.change.other() {
            let vers = noeud_de(autre)?;
            if self.journaux_illisibles.contains(&autre) {
                bail!("le journal de {autre} est illisible : son entrée jumelle peut y être");
            }
            if !self.a_l_entree(&jumelle(fait)) {
                // Nothing was changed yet: the entry goes, as a draft would.
                if !db.delete_node(entree) {
                    bail!("obrain a refusé la suppression de l'entrée");
                }
                if let Some(j) = self.journal.get_mut(&fait.node) {
                    j.retain(|e| e.noeud != entree);
                }
                return Ok(false);
            }
            let aretes = contradictions_entre(db, de, vers)?;
            if matches!(fait.change, Change::ContradictionOpened { .. }) {
                if aretes.is_empty() {
                    db.create_edge(de, vers, CONTREDIT);
                }
            } else {
                for a in aretes {
                    if !db.delete_edge(a) {
                        bail!("obrain a refusé la suppression de l'arête {a:?}");
                    }
                }
            }
            touches.push(autre);
        } else {
            let retire = matches!(fait.change, Change::Retracted);
            // hors-poser: recovery at open, outside a write closure (no `Ecriture`); open flushes after
            db.set_node_property(de, "retracted", Value::from(retire));
        }
        db.remove_node_property(entree, EN_COURS);
        for id in touches {
            let e = &self.noeuds[&id];
            let decoder = decodeur(e.conclusion.is_some());
            let (_, retire, conclusion) = relire(db, e.noeud, &decoder)?.valeur;
            let e = EntreeNoeud::lire(db, etat, self, e.noeud, retire, conclusion)?;
            self.noeuds.insert(id, e);
        }
        Ok(true)
    }

    /// Keeps a journal in `at` order, then in creation order.
    fn inscrire_au_journal(&mut self, e: EntreeRevision) {
        let j = self.journal.entry(e.fait.node).or_default();
        let cle = |e: &EntreeRevision| (e.fait.at, e.noeud);
        let rang = j.partition_point(|x| cle(x) <= cle(&e));
        j.insert(rang, e);
    }

    fn a_l_entree(&self, fait: &RevisionRecord) -> bool {
        self.journal
            .get(&fait.node)
            .is_some_and(|j| j.iter().any(|e| e.fait == *fait))
    }

    fn noeud_de(&self, id: Uuid) -> Option<NodeId> {
        self.noeuds.get(&id).map(|e| e.noeud)
    }

    /// Refuses, by name, the id of a node of this label that is on disk and unreadable.
    fn libre(&self, label: &str, id: Uuid) -> Result<()> {
        if self
            .reserves
            .contains(&cle_reservee(label, &[&id.to_string()]))
        {
            return Err(refus_reserve(&format!("{label} {id}")));
        }
        Ok(())
    }

    fn source(&self, id: Uuid) -> Result<Option<&EntreeSource>> {
        self.libre(SOURCE, id)?;
        Ok(self.sources.get(&id))
    }

    fn ingestion(&self, id: Uuid) -> Result<Option<&EntreeIngestion>> {
        self.libre(INGESTION, id)?;
        Ok(self.ingestions.get(&id))
    }

    /// An observation or a deduction.
    fn noeud(&self, id: Uuid) -> Result<Option<&EntreeNoeud>> {
        self.libre(OBSERVATION, id)?;
        self.libre(DEDUCTION, id)?;
        Ok(self.noeuds.get(&id))
    }

    fn arbre(&self, id: Uuid) -> Result<Option<&EntreeArbre>> {
        self.libre(ARBRE, id)?;
        Ok(self.arbres.get(&id))
    }

    fn consultation(&self, id: Uuid) -> Result<Option<&EntreeConsultation>> {
        self.libre(CONSULTATION, id)?;
        Ok(self.consultations.get(&id))
    }

    /// `MATCH (n)-[:DERIVED_FROM*0..]->(p)`: whether `id` can be relied on.
    fn statut(&self, id: Uuid) -> Result<Standing> {
        let Some(n) = self.noeud(id)? else {
            bail!("nœud épistémique {id} inconnu");
        };
        if n.retire {
            return Ok(Standing::Retracted);
        }
        let mut vus = HashSet::from([id]);
        let mut pile = vec![n];
        let mut manquantes: Vec<&str> = Vec::new();
        while let Some(e) = pile.pop() {
            if e.retire || e.conteste {
                return Ok(Standing::ToRevalidate);
            }
            manquantes.extend(e.incertain.as_deref());
            if e.conclusion.is_none() {
                continue; // an observation rests on sources: no premise
            }
            manquantes.extend(e.irresolues.iter().map(String::as_str));
            for p in &e.appuis {
                if vus.insert(*p) {
                    pile.extend(self.noeuds.get(p));
                }
            }
        }
        if !manquantes.is_empty() {
            bail!(
                "nœud épistémique {id} : une partie de son appui n'a pas pu être lue ({}) ; elle peut \
                 être retirée ou contestée, la réponse « valide » est refusée",
                manquantes.join(" ; ")
            );
        }
        Ok(Standing::Valid)
    }

    /// The graph nodes a deduction cites, through its observations. `Err` when one of them is
    /// beyond an edge that could not be read.
    fn citees(&self, d: &EntreeNoeud) -> Result<Vec<CitedNode>> {
        let mut citees = Vec::new();
        for p in &d.appuis {
            let Some(o) = self.noeuds.get(p).filter(|e| e.conclusion.is_none()) else {
                continue;
            };
            refus_si_irresolues(&o.irresolues, || format!("observation {p}"))?;
            for s in &o.appuis {
                if let Some(c) = self.sources.get(s).and_then(|s| s.citation.as_ref()) {
                    citees.push(CitedNode {
                        observation_id: *p,
                        entity_type: c.type_.clone(),
                        entity_id: c.id.clone(),
                        content_hash: c.empreinte.clone(),
                    });
                }
            }
        }
        // `RETURN DISTINCT`, sorted by observation, then totally.
        citees.sort_by(|a, b| {
            a.observation_id
                .cmp(&b.observation_id)
                .then_with(|| a.entity_type.cmp(&b.entity_type))
                .then_with(|| a.entity_id.cmp(&b.entity_id))
                .then_with(|| a.content_hash.cmp(&b.content_hash))
        });
        citees.dedup();
        Ok(citees)
    }

    fn trace(&self, etat: &Etat, id: Uuid) -> Result<Option<ConsultTrace>> {
        let Some(c) = self.consultation(id)? else {
            return Ok(None);
        };
        refus_si_irresolues(&c.irresolues, || format!("consultation {id}"))?;
        let voix: Vec<&Lien> = c.voix.iter().filter(|l| l.tient(etat)).collect();
        if let Some(v) = voix
            .iter()
            .find(|v| self.producteurs_illisibles.contains(&v.noeud))
        {
            bail!(
                "consultation {id} : une déduction de la voix {} est illisible (quarantaine) ; la \
                 trace serait incomplète, elle est refusée",
                v.id
            );
        }
        let mut deductions = Vec::new();
        for (did, d) in &self.noeuds {
            let Some(k) = &d.conclusion else { continue };
            if let Some(raison) = &d.incertain {
                bail!(
                    "consultation {id} : la déduction {did} est peut-être celle d'une de ses voix, \
                     et n'a pas pu être lue ({raison}) ; la trace est refusée"
                );
            }
            for p in d.producteurs.iter().filter(|p| voix.contains(p)) {
                refus_si_irresolues(&d.irresolues, || format!("déduction {did}"))?;
                deductions.push(TracedDeduction {
                    deduction: Deduction {
                        id: *did,
                        statement: k.enonce.clone(),
                        rule: k.regle.clone(),
                        rule_version: k.version,
                        premises: d.appuis.iter().copied().collect(),
                        produced_by: Some(p.id),
                    },
                    cited: self.citees(d)?,
                });
            }
        }
        deductions.sort_by_key(|t| (t.deduction.id, t.deduction.produced_by));
        let mut voices: Vec<Uuid> = voix.iter().map(|v| v.id).collect();
        voices.sort();
        voices.dedup();
        Ok(Some(ConsultTrace {
            run: c.run.clone(),
            parent_session: c.parent.filter(|l| l.tient(etat)).map(|l| l.id),
            consulted: c
                .consulte
                .filter(|l| l.tient(etat))
                .and_then(|l| l.vers.perimetre(l.id)),
            activated_tree: c.arbre,
            voices,
            deductions,
        }))
    }
}

fn refus_si_irresolues(irresolues: &[String], quoi: impl Fn() -> String) -> Result<()> {
    if irresolues.is_empty() {
        return Ok(());
    }
    bail!(
        "{} : une partie de ses liens mène à des nœuds illisibles ({}) ; la réponse serait \
         incomplète, elle est refusée",
        quoi(),
        irresolues.join(" ; ")
    )
}

fn decodeur(deduction: bool) -> impl Fn(Lecteur) -> Result<Propos> {
    move |get: Lecteur| {
        if deduction {
            lire_deduction(get)
        } else {
            lire_observation(get)
        }
    }
}

// ============================================================================
// Writing
// ============================================================================

/// Properties to write: `None` is an absent one (removed from a node that held it).
type Proprietes = Vec<(&'static str, Option<Value>)>;

fn date(d: Option<DateTime<Utc>>) -> Option<Value> {
    d.map(instant)
}

fn presentes(p: Proprietes) -> Vec<(&'static str, Value)> {
    p.into_iter()
        .filter_map(|(cle, v)| v.map(|v| (cle, v)))
        .collect()
}

/// A creation whose edges are part of it: the node, the draft marker, the properties, the
/// edges, then the marker removed (the commit point). Call inside [`ecritures`].
fn creer_lie(
    w: &mut Ecriture<'_>,
    label: &str,
    proprietes: Vec<(&'static str, Value)>,
    aretes: &[(&str, NodeId)],
) -> Result<NodeId> {
    w.etape()?;
    let noeud = w.db.create_node(&[label]);
    w.etape()?;
    w.poser(noeud, BROUILLON, Value::from(true));
    for (cle, valeur) in proprietes {
        w.etape()?;
        w.poser(noeud, cle, valeur);
    }
    for (type_, cible) in aretes {
        w.etape()?;
        w.db.create_edge(noeud, *cible, type_);
    }
    w.etape()?;
    w.db.remove_node_property(noeud, BROUILLON);
    Ok(noeud)
}

/// Creates a node with its outgoing edges, or rewrites the one that is there and draws the
/// edges it lacks (`MERGE … SET … MERGE`). Call inside [`ecritures`].
fn fusionner(
    w: &mut Ecriture<'_>,
    label: &str,
    existant: Option<NodeId>,
    proprietes: Proprietes,
    aretes: &[(&str, NodeId)],
) -> Result<NodeId> {
    let Some(noeud) = existant else {
        return creer_lie(w, label, presentes(proprietes), aretes);
    };
    poser(w, noeud, proprietes)?;
    for (type_, cible) in aretes {
        tracer(w, noeud, *cible, type_)?;
    }
    Ok(noeud)
}

/// `MERGE (de)-[:type_]->(vers)`.
fn tracer(w: &mut Ecriture<'_>, de: NodeId, vers: NodeId, type_: &str) -> Result<()> {
    if entre(w.db, de, vers, type_)?.is_empty() {
        w.etape()?;
        w.db.create_edge(de, vers, type_);
    }
    Ok(())
}

/// Deletes the `type_` edges of `de` that do not reach `garde`.
fn detacher_sauf(
    w: &mut Ecriture<'_>,
    de: NodeId,
    type_: &str,
    garde: NodeId,
    methode: &str,
) -> Result<()> {
    for a in aretes_de(w.db, de, Direction::Outgoing, type_)? {
        if a.vers != garde {
            supprimer_arete(w, a.id, methode)?;
        }
    }
    Ok(())
}

/// The `CONTRADICTS` edges between two nodes, in either direction.
fn contradictions_entre(db: &ObrainDB, a: NodeId, b: NodeId) -> Result<Vec<EdgeId>> {
    let mut v: Vec<EdgeId> = Vec::new();
    for (de, vers) in [(a, b), (b, a)] {
        v.extend(entre(db, de, vers, CONTREDIT)?.into_iter().map(|a| a.id));
    }
    Ok(v)
}

/// The same change, as the other node's journal tells it.
fn jumelle(fait: &RevisionRecord) -> RevisionRecord {
    let (node, change) = match fait.change {
        Change::ContradictionOpened { with } => {
            (with, Change::ContradictionOpened { with: fait.node })
        }
        Change::ContradictionResolved { with } => {
            (with, Change::ContradictionResolved { with: fait.node })
        }
        Change::Added | Change::Retracted | Change::Restored => (fait.node, fait.change.clone()),
    };
    RevisionRecord {
        node,
        change,
        ..fait.clone()
    }
}

fn proprietes_revision(fait: &RevisionRecord, en_cours: bool) -> Proprietes {
    vec![
        ("node_id", Some(texte(fait.node.to_string()))),
        (
            "other_id",
            fait.change.other().map(|u| texte(u.to_string())),
        ),
        ("change", Some(texte(fait.change.name()))),
        ("cause", Some(texte(fait.cause.clone()))),
        ("at", Some(instant(fait.at))),
        (EN_COURS, en_cours.then(|| Value::from(true))),
    ]
}

/// `MATCH (d:Deduction)-[:DERIVED_FROM*1..]->(n)`: every deduction that rests on one of these
/// nodes, in id order. Read from the engine, unreadable deductions included (module doc).
fn dependantes(db: &ObrainDB, depart: &[NodeId]) -> Result<Vec<Uuid>> {
    let mut vus: HashSet<NodeId> = HashSet::new();
    let mut trouvees = BTreeSet::new();
    let mut pile = depart.to_vec();
    while let Some(n) = pile.pop() {
        for a in aretes_de(db, n, Direction::Incoming, DERIVE)? {
            if vus.insert(a.de) && porte(db, a.de, &[DEDUCTION]) {
                trouvees.insert(id_du_noeud(db, a.de)?);
                pile.push(a.de);
            }
        }
    }
    Ok(trouvees.into_iter().collect())
}

fn porte(db: &ObrainDB, noeud: NodeId, labels: &[&str]) -> bool {
    db.get_node_labels(noeud)
        .is_some_and(|l| l.iter().any(|l| labels.contains(&l.as_str())))
}

impl ObrainGraphStore {
    // ---- what was read -----------------------------------------------------

    pub(super) async fn epistemique_source(&self, source: &Source) -> Result<()> {
        let s = source.clone();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (existante, session) = {
                    let etat = w.index()?;
                    // An absent session draws nothing and refuses nothing, as Neo4j's `MATCH`.
                    let session = match s.motivated_by {
                        Some(id) => Voisin::Session.trouver(w.db, &etat, id)?,
                        None => None,
                    };
                    (etat.epistemique.source(s.id)?.map(|e| e.noeud), session)
                };
                let (type_, id) = graph_node_of(&s.kind);
                let proprietes = vec![
                    ("id", Some(texte(s.id.to_string()))),
                    ("kind", Some(texte(kind_str(&s.kind)))),
                    ("node_type", type_.map(texte)),
                    ("node_id", id.map(texte)),
                    ("url", s.url.map(texte)),
                    ("sha256", Some(texte(s.sha256))),
                    ("retrieved_at", Some(instant(s.retrieved_at))),
                    ("motivated_by", s.motivated_by.map(|u| texte(u.to_string()))),
                ];
                let aretes: Vec<(&str, NodeId)> =
                    session.map(|n| (MOTIVE, n)).into_iter().collect();
                let noeud = ecritures(w, |w| fusionner(w, SOURCE, existante, proprietes, &aretes))?;
                let citation = w
                    .apres_ecriture(relire(w.db, noeud, &lire_source))?
                    .valeur
                    .1;
                w.rendre_durable()?;
                w.index_mut()?
                    .epistemique
                    .sources
                    .insert(s.id, EntreeSource { noeud, citation });
                Ok(())
            },
        )
        .await
    }

    pub(super) async fn epistemique_ingestion(&self, ingestion: &Ingestion) -> Result<()> {
        let i = ingestion.clone();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (existante, source) = {
                    let etat = w.index()?;
                    let x = &etat.epistemique;
                    let Some(source) = x.source(i.source_id)?.map(|e| e.noeud) else {
                        bail!(
                            "ingestion {} non écrite : la source {} n'est pas dans la base",
                            i.id,
                            i.source_id
                        );
                    };
                    (x.ingestion(i.id)?.map(|e| e.noeud), source)
                };
                let proprietes = vec![
                    ("id", Some(texte(i.id.to_string()))),
                    ("actor", Some(texte(i.actor))),
                    ("at", Some(instant(i.at))),
                    ("source_id", Some(texte(i.source_id.to_string()))),
                ];
                let noeud = ecritures(w, |w| {
                    fusionner(w, INGESTION, existante, proprietes, &[(PORTE_SUR, source)])
                })?;
                let entree = {
                    let etat = w.index()?;
                    w.apres_ecriture(EntreeIngestion::lire(w.db, &etat.epistemique, noeud))?
                };
                w.rendre_durable()?;
                w.index_mut()?.epistemique.ingestions.insert(i.id, entree);
                Ok(())
            },
        )
        .await
    }

    pub(super) async fn epistemique_observation(&self, observation: &Observation) -> Result<()> {
        let o = observation.clone();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (existante, source, ingestion) = {
                    let etat = w.index()?;
                    let x = &etat.epistemique;
                    let source = x.source(o.source_id)?.map(|e| e.noeud);
                    let ingestion = x
                        .ingestion(o.ingestion_id)?
                        .filter(|e| e.sources.contains(&o.source_id))
                        .map(|e| e.noeud);
                    let (Some(source), Some(ingestion)) = (source, ingestion) else {
                        bail!(
                            "observation {} non écrite : l'ingestion {} de la source {} n'est pas \
                             dans la base",
                            o.id,
                            o.ingestion_id,
                            o.source_id
                        );
                    };
                    (x.a_reecrire(o.id, false)?, source, ingestion)
                };
                let proprietes = vec![
                    ("id", Some(texte(o.id.to_string()))),
                    ("valid_from", date(o.valid_from)),
                    ("valid_to", date(o.valid_to)),
                    ("statement", Some(texte(o.statement))),
                    ("locator", o.locator.map(texte)),
                    ("status", Some(texte(status_str(o.status)))),
                    (
                        "flags",
                        Some(Value::List(
                            o.flags
                                .iter()
                                .map(|f| texte(flag_str(*f)))
                                .collect::<Vec<_>>()
                                .into(),
                        )),
                    ),
                    ("event_time", date(o.time.event_time)),
                    ("published_at", date(o.time.published_at)),
                    ("ingested_at", Some(instant(o.time.ingested_at))),
                    ("requested_at", date(o.time.requested_at)),
                ];
                let noeud = ecritures(w, |w| {
                    fusionner(
                        w,
                        OBSERVATION,
                        existante,
                        proprietes,
                        &[(EXTRAITE, source), (INGEREE, ingestion)],
                    )
                })?;
                publier_noeuds(w, &[(o.id, noeud, false)], vec![])
            },
        )
        .await
    }

    // ---- what was concluded ------------------------------------------------

    pub(super) async fn epistemique_deduction(&self, deduction: &Deduction) -> Result<()> {
        let d = deduction.clone();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                if d.premises.is_empty() {
                    bail!("déduction {} refusée : aucune prémisse", d.id);
                }
                let (existante, session, mut aretes) = {
                    let etat = w.index()?;
                    let x = &etat.epistemique;
                    let mut premisses: BTreeSet<NodeId> = BTreeSet::new();
                    let mut manquantes = Vec::new();
                    for p in &d.premises {
                        match x.noeud(*p)? {
                            Some(e) => {
                                premisses.insert(e.noeud);
                            }
                            None => manquantes.push(p.to_string()),
                        }
                    }
                    if !manquantes.is_empty() {
                        bail!(
                            "déduction {} refusée : prémisses absentes de la base : {}",
                            d.id,
                            manquantes.join(", ")
                        );
                    }
                    let session = match d.produced_by {
                        None => None,
                        Some(id) => match Voisin::Session.trouver(w.db, &etat, id)? {
                            Some(n) => Some(n),
                            None => bail!(
                                "déduction {} refusée : la session {id} qui la produit n'est pas \
                                 dans la base",
                                d.id
                            ),
                        },
                    };
                    let aretes: Vec<(&str, NodeId)> =
                        premisses.into_iter().map(|n| (DERIVE, n)).collect();
                    (x.a_reecrire(d.id, true)?, session, aretes)
                };
                aretes.extend(session.map(|n| (PRODUITE, n)));
                let proprietes = vec![
                    ("id", Some(texte(d.id.to_string()))),
                    ("statement", Some(texte(d.statement.clone()))),
                    ("rule", Some(texte(d.rule.clone()))),
                    ("rule_version", Some(Value::from(i64::from(d.rule_version)))),
                    ("status", Some(texte(status_str(d.status())))),
                ];
                let noeud = ecritures(w, |w| {
                    // One producer per deduction. The old edge goes first: cut here, the
                    // deduction has no producer (which is valid) until the call is sent again.
                    if let (Some(n), Some(s)) = (existante, session) {
                        detacher_sauf(w, n, PRODUITE, s, "create_deduction")?;
                    }
                    fusionner(w, DEDUCTION, existante, proprietes, &aretes)
                })?;
                publier_noeuds(w, &[(d.id, noeud, true)], vec![])
            },
        )
        .await
    }

    // ---- how it is revised -------------------------------------------------

    pub(super) async fn epistemique_retirer(
        &self,
        id: Uuid,
        retire: bool,
        cause: &str,
    ) -> Result<Vec<Uuid>> {
        let change = if retire {
            Change::Retracted
        } else {
            Change::Restored
        };
        self.reviser(id, change, cause).await
    }

    pub(super) async fn epistemique_contredire(
        &self,
        a: Uuid,
        b: Uuid,
        ouverte: bool,
        cause: &str,
    ) -> Result<Vec<Uuid>> {
        if a == b {
            bail!("une contradiction demande deux nœuds différents");
        }
        let change = if ouverte {
            Change::ContradictionOpened { with: b }
        } else {
            Change::ContradictionResolved { with: b }
        };
        self.reviser(a, change, cause).await
    }

    /// One change and its journal (module doc). Returns the deductions it reaches.
    async fn reviser(&self, node: Uuid, change: Change, cause: &str) -> Result<Vec<Uuid>> {
        let cause = cause.to_string();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let fait = RevisionRecord {
                    node,
                    change,
                    cause,
                    at: Utc::now(),
                };
                let autre = fait.change.other();
                let touches: Vec<(Uuid, NodeId, bool)> = {
                    let etat = w.index()?;
                    std::iter::once(node)
                        .chain(autre)
                        .map(|id| match etat.epistemique.noeud(id)? {
                            Some(e) => Ok((id, e.noeud, e.conclusion.is_some())),
                            None => bail!("nœud épistémique {id} inconnu"),
                        })
                        .collect::<Result<_>>()?
                };
                let noeuds: Vec<NodeId> = touches.iter().map(|t| t.1).collect();
                // Read before the first write: an unreadable edge refuses with nothing changed.
                let atteintes = dependantes(w.db, &noeuds)?;
                let anciennes = match noeuds[..] {
                    [a, b] => contradictions_entre(w.db, a, b)?,
                    _ => Vec::new(),
                };
                let entrees = ecritures(w, |w| {
                    let e = creer_lie(
                        w,
                        REVISION,
                        presentes(proprietes_revision(&fait, true)),
                        &[],
                    )?;
                    let mut entrees = vec![e];
                    match (&fait.change, &noeuds[..]) {
                        (Change::ContradictionOpened { .. }, [a, b]) => {
                            entrees.push(jumeler(w, &fait)?);
                            if anciennes.is_empty() {
                                w.etape()?;
                                w.db.create_edge(*a, *b, CONTREDIT);
                            }
                        }
                        (Change::ContradictionResolved { .. }, _) => {
                            entrees.push(jumeler(w, &fait)?);
                            for a in anciennes {
                                supprimer_arete(w, a, "set_contradiction")?;
                            }
                        }
                        (change, _) => {
                            w.etape()?;
                            let retire = matches!(change, Change::Retracted);
                            w.poser(noeuds[0], "retracted", Value::from(retire));
                        }
                    }
                    w.etape()?;
                    w.db.remove_node_property(e, EN_COURS);
                    Ok(entrees)
                })?;
                publier_noeuds(w, &touches, entrees)?;
                Ok(atteintes)
            },
        )
        .await
    }

    pub(super) fn epistemique_statut(&self, id: Uuid) -> Result<Standing> {
        self.lire(move |_, etat| etat.epistemique.statut(id))
    }

    pub(super) fn epistemique_journal(&self, id: Uuid) -> Result<Vec<RevisionRecord>> {
        self.lire(move |_, etat| {
            let x = &etat.epistemique;
            if x.journaux_illisibles.contains(&id) {
                bail!(
                    "journal du nœud {id} : une de ses entrées est illisible (quarantaine) ; le \
                     journal serait incomplet, il est refusé"
                );
            }
            Ok(x.journal
                .get(&id)
                .map(|j| j.iter().map(|e| e.fait.clone()).collect())
                .unwrap_or_default())
        })
    }

    // ---- consultations -----------------------------------------------------

    pub(super) async fn consultation_creer(&self, run: &ConsultRun) -> Result<()> {
        if let Some(v) = non_finite_spend(&run.spent) {
            bail!(
                "consultation {} refusée : la dépense de la voix {} n'est pas un nombre fini ({})",
                run.id,
                v.session_id,
                v.cost_usd
            );
        }
        let r = run.clone();
        let budget = serde_json::to_string(&r.budget)?;
        let depense = serde_json::to_string(&r.spent)?;
        let digest = r.digest.as_ref().map(serde_json::to_string).transpose()?;
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (parent, cible) = {
                    let etat = w.index()?;
                    // The two ends first, as Neo4j's `MATCH`es: a replay whose parent has left
                    // the base is refused too.
                    let parent = Voisin::Session.trouver(w.db, &etat, r.motivated_by)?;
                    let vers = Voisin::du_perimetre(&r.scope);
                    let cible = vers.trouver(w.db, &etat, r.scope.id())?;
                    let (Some(parent), Some(cible)) = (parent, cible) else {
                        bail!(
                            "consultation {} refusée : la session parente {} ou le périmètre {} {} \
                             n'est pas dans la base",
                            r.id,
                            r.motivated_by,
                            r.scope.kind(),
                            r.scope.id()
                        );
                    };
                    if etat.epistemique.consultation(r.id)?.is_some() {
                        return Ok(()); // a retry converges, a replay resets nothing
                    }
                    (parent, cible)
                };
                let proprietes = vec![
                    ("id", Some(texte(r.id.to_string()))),
                    ("question", Some(texte(r.question))),
                    ("scope_kind", Some(texte(r.scope.kind()))),
                    ("scope_id", Some(texte(r.scope.id().to_string()))),
                    ("scope_reason", Some(texte(r.scope_reason))),
                    ("status", Some(texte(r.status.as_str()))),
                    ("budget_json", Some(texte(budget))),
                    ("spent_json", Some(texte(depense))),
                    ("digest_json", digest.map(texte)),
                    ("motivated_by", Some(texte(r.motivated_by.to_string()))),
                    ("created_at", Some(instant(r.created_at))),
                    ("completed_at", date(r.completed_at)),
                ];
                let noeud = ecritures(w, |w| {
                    creer_lie(
                        w,
                        CONSULTATION,
                        presentes(proprietes),
                        &[(MOTIVE, parent), (CONSULTE, cible)],
                    )
                })?;
                publier_consultation(w, noeud).map(|_| ())
            },
        )
        .await
    }

    pub(super) async fn consultation_modifier(
        &self,
        id: Uuid,
        update: &ConsultRunUpdate,
    ) -> Result<ConsultRun> {
        if let Some(v) = update.spent.as_deref().and_then(non_finite_spend) {
            bail!(
                "consultation {id} : la dépense de la voix {} n'est pas un nombre fini ({})",
                v.session_id,
                v.cost_usd
            );
        }
        let u = update.clone();
        let depense = u.spent.as_ref().map(serde_json::to_string).transpose()?;
        let digest = u.digest.as_ref().map(serde_json::to_string).transpose()?;
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (noeud, arbre, voix) = {
                    let etat = w.index()?;
                    let x = &etat.epistemique;
                    let Some(c) = x.consultation(id)? else {
                        bail!("consultation {id} inconnue");
                    };
                    if c.run.status.is_final() {
                        bail!(
                            "consultation {id} : le statut {} est final, il ne se quitte pas",
                            c.run.status.as_str()
                        );
                    }
                    let arbre = match u.activated_tree {
                        None => None,
                        Some(a) => match x.arbre(a)? {
                            Some(e) => Some(e.noeud),
                            None => bail!(
                                "consultation {id} : l'arbre de raisonnement {a} n'est pas dans la \
                                 base"
                            ),
                        },
                    };
                    let mut voix = Vec::with_capacity(u.add_voices.len());
                    for v in &u.add_voices {
                        match Voisin::Session.trouver(w.db, &etat, *v)? {
                            Some(n) => voix.push(n),
                            None => bail!(
                                "consultation {id} : la session {v} de la voix n'est pas dans la base"
                            ),
                        }
                    }
                    (c.noeud, arbre, voix)
                };
                let mut proprietes: Proprietes = Vec::new();
                proprietes.extend(depense.map(|d| ("spent_json", Some(texte(d)))));
                proprietes.extend(digest.map(|d| ("digest_json", Some(texte(d)))));
                if let Some(s) = u.status {
                    if s.is_final() {
                        proprietes.push(("completed_at", Some(instant(Utc::now()))));
                    }
                    // Last (module doc).
                    proprietes.push(("status", Some(texte(s.as_str()))));
                }
                ecritures(w, |w| {
                    for v in voix {
                        tracer(w, noeud, v, VOIX)?;
                    }
                    if let Some(a) = arbre {
                        detacher_sauf(w, noeud, ACTIVE, a, "update_consult_run")?;
                        tracer(w, noeud, a, ACTIVE)?;
                    }
                    poser(w, noeud, proprietes)
                })?;
                publier_consultation(w, noeud)
            },
        )
        .await
    }

    pub(super) fn consultation_trace(&self, id: Uuid) -> Result<Option<ConsultTrace>> {
        self.lire(move |_, etat| etat.epistemique.trace(etat, id))
    }

    // ---- reasoning trees ---------------------------------------------------

    pub(super) async fn arbre_persister(
        &self,
        tree: &ReasoningTree,
        linked_entity_type: Option<&str>,
        linked_entity_id: Option<Uuid>,
    ) -> Result<Uuid> {
        let id = tree.id;
        let vers = match (linked_entity_type, linked_entity_id) {
            (Some("run" | "ProtocolRun"), Some(e)) => Some((Voisin::Run, e)),
            (Some("note" | "Note"), Some(e)) => Some((Voisin::Note, e)),
            (Some(autre), Some(_)) => {
                // The reference writes the tree and skips the link, with this warning.
                tracing::warn!("Unknown entity type for REASONING_FOR: {autre}, skipping link");
                None
            }
            _ => None,
        };
        let proprietes = vec![
            ("id", Some(texte(id.to_string()))),
            ("request", Some(texte(tree.request.clone()))),
            ("confidence", Some(Value::from(tree.confidence))),
            ("node_count", Some(Value::from(tree.node_count as i64))),
            ("depth", Some(Value::from(tree.depth as i64))),
            (
                "serialized_tree",
                Some(texte(serde_json::to_string(&tree.roots)?)),
            ),
            ("created_at", Some(instant(tree.created_at))),
            ("persisted_at", Some(instant(Utc::now()))),
            (
                "project_id",
                Some(texte(
                    tree.project_id.map(|p| p.to_string()).unwrap_or_default(),
                )),
            ),
        ];
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (existant, cible) = {
                    let etat = w.index()?;
                    // An absent entity draws nothing, as Neo4j's `MATCH`.
                    let cible = match vers {
                        Some((v, e)) => v.trouver(w.db, &etat, e)?,
                        None => None,
                    };
                    (etat.epistemique.arbre(id)?.map(|e| e.noeud), cible)
                };
                let aretes: Vec<(&str, NodeId)> =
                    cible.map(|n| (RAISONNE, n)).into_iter().collect();
                // `ON CREATE SET`: a tree already there keeps its properties.
                let proprietes = if existant.is_some() {
                    Vec::new()
                } else {
                    proprietes
                };
                let noeud = ecritures(w, |w| fusionner(w, ARBRE, existant, proprietes, &aretes))?;
                let entree = {
                    let etat = w.index()?;
                    let lu = relire(w.db, noeud, &lire_arbre)
                        .and_then(|f| EntreeArbre::lire(w.db, &etat, noeud, f.valeur.1));
                    w.apres_ecriture(lu)?
                };
                w.rendre_durable()?;
                w.index_mut()?.epistemique.arbres.insert(id, entree);
                Ok(id)
            },
        )
        .await
    }

    /// The last tree persisted for a run (`ORDER BY persisted_at DESC, id DESC LIMIT 1`).
    pub(super) fn arbre_du_run(&self, run_id: Uuid) -> Result<Option<Uuid>> {
        self.lire(move |db, etat| {
            let Some(noeud) = Voisin::Run.trouver(db, etat, run_id)? else {
                return Ok(None);
            };
            Ok(etat
                .epistemique
                .arbres
                .iter()
                .filter(|(_, a)| a.runs.iter().any(|l| l.noeud == noeud))
                .max_by_key(|(id, a)| (a.persiste_le, **id))
                .map(|(id, _)| *id))
        })
    }

    // ---- scopes and personas -----------------------------------------------

    /// ONE snapshot (module doc): a note that straddles an excluded project, read while it is
    /// being deleted, would still be a candidate and would have lost the edge that excludes it.
    pub(super) async fn entites_du_perimetre(
        &self,
        scope: &ConsultScope,
        exclus: &[Uuid],
    ) -> Result<ScopeEntities> {
        const M: &str = "NoteStore::scope_entities";
        let scope = *scope;
        let exclus: BTreeSet<Uuid> = exclus.iter().copied().collect();
        self.lire_instantane(move |db, etat| {
            let candidates = match scope {
                ConsultScope::Persona(id) => match Voisin::Persona.trouver(db, etat, id)? {
                    Some(persona) => {
                        refus_sans_savoir(db, M)?;
                        connues_de(db, etat, persona)?
                    }
                    None => Candidates::default(),
                },
                // Neo4j reads a project's notes on their `project_id`, held project or not.
                ConsultScope::Project(id) => des_projets(etat, BTreeSet::from([id]), &exclus),
                ConsultScope::Workspace(id) => match Voisin::Espace.trouver(db, etat, id)? {
                    Some(_) => {
                        let projets = etat.espaces.projets_de_l_espace(id).unwrap_or_default();
                        des_projets(etat, projets, &exclus)
                    }
                    None => Candidates::default(),
                },
            };
            let en_quarantaine = etat.notes.en_quarantaine() + etat.decisions.en_quarantaine();
            if en_quarantaine > 0 {
                tracing::warn!(
                    en_quarantaine,
                    "scope_entities : les notes et décisions en quarantaine n'entrent dans aucun \
                     périmètre"
                );
            }
            // One entity, one verdict: every project it is attached to is read, its own and
            // those of the files and functions it is linked to (decided in PR #1465).
            let mut trouvees = ScopeEntities::default();
            for (id, noeud) in candidates.notes {
                let sien = etat.notes.consulter(id).and_then(|(n, _, _)| n.project_id);
                if !sien.is_some_and(|p| exclus.contains(&p))
                    && !lie_a_un_exclu(db, noeud, LIE, &exclus)?
                {
                    trouvees.notes.push(id);
                }
            }
            for (id, noeud) in candidates.decisions {
                if !lie_a_un_exclu(db, noeud, AFFECTE, &exclus)?
                    && !rattachee_a_un_exclu(db, id, noeud, &exclus)?
                {
                    trouvees.decisions.push(id);
                }
            }
            Ok(trouvees)
        })
        .await
    }

    pub(super) async fn personas_des_entites(&self, ids: &[Uuid]) -> Result<Vec<(Uuid, f64)>> {
        let ids: BTreeSet<Uuid> = ids.iter().copied().collect();
        self.lire_instantane(move |db, etat| {
            let mut entites: Vec<(NodeId, &str)> = Vec::new();
            for id in ids {
                if etat.notes.est_reservee(id) || etat.decisions.est_reservee(id) {
                    return Err(refus_reserve(&format!("l'entité {id}")));
                }
                entites.extend(etat.notes.noeud_de(id).map(|n| (n, LIE)));
                entites.extend(etat.decisions.noeud_de(id).map(|n| (n, AFFECTE)));
            }
            if entites.is_empty() {
                return Ok(Vec::new()); // an unknown id is ignored, on any base
            }
            refus_sans_savoir(db, "NoteStore::personas_for_entities")?;
            // Every edge is a path: two entities on one file count it twice.
            let mut poids: BTreeMap<Uuid, f64> = BTreeMap::new();
            for (entite, type_) in entites {
                for x in code_lie(db, entite, type_)? {
                    for a in aretes_de(db, x, Direction::Incoming, SAIT)? {
                        if !porte(db, a.de, &["Persona"]) {
                            continue; // an agent KNOWS notes, never code: not a path of ours
                        }
                        let p = Lien::lire(db, etat, a.de, &[Voisin::Persona])
                            .map_err(|r| anyhow!("persona qui KNOWS un nœud du code : {r}"))?;
                        *poids.entry(p.id).or_default() += a.nombre("weight")?.unwrap_or(0.0);
                    }
                }
            }
            let mut rang: Vec<(Uuid, f64)> = poids.into_iter().collect();
            rang.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            Ok(rang)
        })
        .await
    }

    /// The single writer makes the read of the two metrics and their rewrite one step: two
    /// concurrent outcomes are applied one after the other.
    pub(super) async fn persona_bilan(
        &self,
        persona_id: Uuid,
        outcome: ConsultOutcome,
    ) -> Result<(f64, f64)> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let noeud = Voisin::Persona.trouver(w.db, &*w.index()?, persona_id)?;
                let (Some(noeud), Some(e)) = (noeud, Self::entree_persona(w, persona_id)?) else {
                    bail!("persona {persona_id} inconnue");
                };
                // `NaN` is "no value" for the shared rule, which then starts from 0.5.
                let reussite = nombre_du_noeud(w.db, noeud, "success_rate")?.unwrap_or(f64::NAN);
                let (energie, reussite) =
                    persona_after_outcome(e.persona.energy, reussite, outcome);
                let maintenant = instant(Utc::now());
                changer_une_persona(
                    w,
                    persona_id,
                    vec![
                        ("energy", Value::from(energie)),
                        ("success_rate", Value::from(reussite)),
                        ("last_activated", maintenant.clone()),
                        ("updated_at", maintenant),
                        (
                            "activation_count",
                            Value::from(e.persona.activation_count.saturating_add(1)),
                        ),
                    ],
                )?;
                Ok((energie, reussite))
            },
        )
        .await
    }
}

impl IndexEpistemique {
    /// The node a replay of `id` rewrites. An id held by the other label refuses.
    fn a_reecrire(&self, id: Uuid, deduction: bool) -> Result<Option<NodeId>> {
        match self.noeud(id)? {
            None => Ok(None),
            Some(e) if e.conclusion.is_some() == deduction => Ok(Some(e.noeud)),
            Some(e) => bail!(
                "l'id {id} est déjà celui d'une {}",
                if e.conclusion.is_some() {
                    "déduction"
                } else {
                    "observation"
                }
            ),
        }
    }
}

/// The second entry of a contradiction, in the other node's journal.
fn jumeler(w: &mut Ecriture<'_>, fait: &RevisionRecord) -> Result<NodeId> {
    let p = presentes(proprietes_revision(&jumelle(fait), false));
    creer_lie(w, REVISION, p, &[])
}

/// Reads these observations and deductions (`(id, node, is a deduction)`) and journal entries
/// back, makes the write durable, publishes them.
fn publier_noeuds(
    w: &mut Ecriture<'_>,
    noeuds: &[(Uuid, NodeId, bool)],
    revisions: Vec<NodeId>,
) -> Result<()> {
    let (lus, faits) = {
        let etat = w.index()?;
        let lus = noeuds
            .iter()
            .map(|(id, noeud, deduction)| {
                EntreeNoeud::relire(w.db, &etat, *noeud, &decodeur(*deduction)).map(|e| (*id, e))
            })
            .collect::<Result<Vec<_>>>();
        let faits = revisions
            .into_iter()
            .map(|noeud| {
                relire(w.db, noeud, &lire_revision).map(|f| EntreeRevision {
                    noeud,
                    fait: f.valeur.0,
                })
            })
            .collect::<Result<Vec<_>>>();
        (w.apres_ecriture(lus)?, w.apres_ecriture(faits)?)
    };
    w.rendre_durable()?;
    let mut etat = w.index_mut()?;
    etat.epistemique.noeuds.extend(lus);
    for f in faits {
        etat.epistemique.inscrire_au_journal(f);
    }
    Ok(())
}

/// Reads a run back, makes the write durable, publishes it.
fn publier_consultation(w: &mut Ecriture<'_>, noeud: NodeId) -> Result<ConsultRun> {
    let entree = {
        let etat = w.index()?;
        w.apres_ecriture(EntreeConsultation::relire(w.db, &etat, noeud))?
    };
    w.rendre_durable()?;
    let run = entree.run.clone();
    w.index_mut()?
        .epistemique
        .consultations
        .insert(run.id, entree);
    Ok(run)
}

// ============================================================================
// Scopes: what an entity is attached to
// ============================================================================

const CODE: &[&str] = &["File", "Function"];

/// Refuses, by name, what walks from the personas through the code on a base where none knows any
/// (module doc).
fn refus_sans_savoir(db: &ObrainDB, methode: &'static str) -> Result<()> {
    for persona in db.store().nodes_by_label("Persona") {
        if !code_lie(db, persona, SAIT)?.is_empty() {
            return Ok(());
        }
    }
    Err(anyhow::Error::new(NonPorte(methode)).context(
        "aucune persona de la base ne connaît (KNOWS) de fichier ni de fonction, et ce backend \
         n'écrit pas encore ces liens : une réponse vide serait fausse",
    ))
}

/// The files and functions an entity is linked to by `type_`, one per edge.
fn code_lie(db: &ObrainDB, noeud: NodeId, type_: &str) -> Result<Vec<NodeId>> {
    Ok(aretes_de(db, noeud, Direction::Outgoing, type_)?
        .into_iter()
        .map(|a| a.vers)
        .filter(|n| porte(db, *n, CODE))
        .collect())
}

/// Candidates of a scope, by id, with their node.
#[derive(Default)]
struct Candidates {
    notes: BTreeMap<Uuid, NodeId>,
    decisions: BTreeMap<Uuid, NodeId>,
}

/// The notes `LINKED_TO` and the decisions that `AFFECTS` a file or a function the persona
/// `KNOWS`. One that this backend does not serve is left out (module doc).
fn connues_de(db: &ObrainDB, etat: &Etat, persona: NodeId) -> Result<Candidates> {
    let mut c = Candidates::default();
    for x in code_lie(db, persona, SAIT)? {
        for a in aretes_de(db, x, Direction::Incoming, LIE)? {
            if let Ok(id) = interne(db, a.de, |id| etat.notes.noeud_de(id)) {
                c.notes.insert(id, a.de);
            }
        }
        for a in aretes_de(db, x, Direction::Incoming, AFFECTE)? {
            if let Ok(id) = interne(db, a.de, |id| etat.decisions.noeud_de(id)) {
                c.decisions.insert(id, a.de);
            }
        }
    }
    Ok(c)
}

/// The notes and the decisions of these projects, the excluded ones dropped.
fn des_projets(etat: &Etat, mut projets: BTreeSet<Uuid>, exclus: &BTreeSet<Uuid>) -> Candidates {
    projets.retain(|p| !exclus.contains(p));
    let mut c = Candidates::default();
    for p in &projets {
        c.notes.extend(etat.notes.du_projet(*p));
    }
    for (d, noeud) in etat.decisions.toutes_avec_noeud() {
        let siens = etat.decisions.projets_rattaches(etat, d.id);
        if !siens.is_disjoint(&projets) {
            c.decisions.insert(d.id, noeud);
        }
    }
    c
}

/// Whether a decision is attached to an excluded project: directly, or through the plan of one of
/// its tasks, as Neo4j's `decision_projects`. Walked on the base, quarantine included: what this
/// backend does not serve still attaches it (module doc).
fn rattachee_a_un_exclu(
    db: &ObrainDB,
    id: Uuid,
    decision: NodeId,
    exclus: &BTreeSet<Uuid>,
) -> Result<bool> {
    if exclus.is_empty() {
        return Ok(false);
    }
    let sources = |noeud: NodeId, type_: &str, label: &str| -> Result<Vec<NodeId>> {
        let aretes = aretes_de(db, noeud, Direction::Incoming, type_)?;
        Ok(aretes
            .into_iter()
            .map(|a| a.de)
            .filter(|n| porte(db, *n, &[label]))
            .collect())
    };
    // Each node that names a project, with the property that does: a plan written here says its
    // project in `project_id`, one of a migrated base by the edge.
    let nomme = |projet: NodeId| (projet, "id");
    let mut nommants: Vec<(NodeId, &str)> = sources(decision, APPARTIENT, "Project")?
        .into_iter()
        .map(nomme)
        .collect();
    for tache in sources(decision, ECLAIRE, "Task")? {
        for plan in sources(tache, A_TACHE, "Plan")? {
            if propriete(db, plan, "project_id")?.is_some_and(|v| v.as_str() != Some("")) {
                nommants.push((plan, "project_id"));
            }
            nommants.extend(sources(plan, A_LE_PLAN, "Project")?.into_iter().map(nomme));
        }
    }
    let mut sans_id = None;
    for (noeud, cle) in nommants {
        let brut = propriete(db, noeud, cle)?;
        match brut
            .as_ref()
            .and_then(Value::as_str)
            .map(str::parse::<Uuid>)
        {
            Some(Ok(u)) if exclus.contains(&u) => return Ok(true),
            Some(Ok(_)) => {}
            _ => sans_id = Some((noeud, cle)),
        }
    }
    if let Some((noeud, cle)) = sans_id {
        bail!(
            "décision {id} : elle est rattachée au projet que nomme le nœud {noeud:?} (`{cle}`), \
             dont l'id est illisible ; le consentement ne peut pas être vérifié"
        );
    }
    Ok(false)
}

/// Whether a file or a function an entity is linked to belongs to an excluded project.
fn lie_a_un_exclu(
    db: &ObrainDB,
    noeud: NodeId,
    type_: &str,
    exclus: &BTreeSet<Uuid>,
) -> Result<bool> {
    if exclus.is_empty() {
        return Ok(false);
    }
    for x in code_lie(db, noeud, type_)? {
        let n = db
            .get_node(x)
            .ok_or_else(|| anyhow!("nœud {x:?} du code illisible : consentement invérifiable"))?;
        let get = |cle: &str| {
            n.get_property(cle)
                .filter(|v| !matches!(v, Value::Null))
                .cloned()
        };
        let projet = facultative(&get, "project_id", &format!("nœud {x:?} du code"))?;
        // Compared as strings, as Neo4j does: what is not a UUID is no project of the list.
        if projet.is_some_and(|p| exclus.iter().any(|e| e.to_string() == p)) {
            return Ok(true);
        }
    }
    Ok(false)
}
