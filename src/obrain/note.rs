//! `NoteStore` on obrain — the note NODE, its edges, and the answers this backend
//! can give about them. A PARTIAL port: each method is either ported here or
//! refused by name (`NonPorte`) with the reason in its context. Nothing is
//! answered with an empty or default value in place of a refusal.
//!
//! A note is one node labelled `Note`, whose properties carry the names and
//! the lossy conventions of the Neo4j adapter (`src/neo4j/note.rs`, the
//! reference of the conformance suite):
//!
//! - `create_note` stores what Neo4j's `CREATE` stores, with the same defaults
//!   (`""` for an absent timestamp of the `human_confirmed_at`/`valid_*` kind,
//!   `last_activated` set to the creation instant, `project_id` absent when
//!   `None`). The other fields (`supersedes`, `superseded_by`, the reactivation
//!   counters…) are only written by their own methods, as in Neo4j.
//! - the edges are the Neo4j ones: `(:Project)-[:HAS_NOTE]->(:Note)`,
//!   `(:Note)-[:LINKED_TO]->(entity)` with `signature_hash`, `body_hash`,
//!   `last_verified` on the edge, `(:Note)-[:SUPERSEDES]->(:Note)`.
//!
//! Differences, all on the strict side or named:
//!
//! - a creation whose id is already taken is refused (Neo4j would create a
//!   second node with the same id);
//! - the pass that ages the notes (`update_staleness_scores`) refuses when a note
//!   could not be read at open, as the other passes over the notes do.
//!
//! What a note is linked to is in `note/ancres.rs`, what reaches an entity through the graph in
//! `note/parcours.rs`, and the links that a propagation draws in `note/propagation.rs`. The documents are
//! in `document.rs`.
//!
//! # Reads are served from memory, a write is visible once durable
//!
//! Same discipline as `project.rs`: the decoded note and its links are held in
//! `IndexNotes`, rebuilt from the base at open, and every write is published to
//! the index only after its durability step. Per-project and global sets bound
//! a project-scoped list to that project's notes. Links are indexed by the node
//! they reach, so `get_notes_for_entity` costs the links of that entity.
//!
//! # Atomicity
//!
//! The creation carries the draft marker `_brouillon` (see `project.rs`): the
//! node, its properties and its `HAS_NOTE` edge are written under it, the marker
//! is removed last (the commit point), and opening deletes any draft with its
//! edges. A deletion carries `_suppression` from its first write; a link goes first
//! whole on the note (`trace.rs`), and so do the two properties of a note that
//! becomes stale (`_maj`, `analytics.rs`): opening finishes what was cut.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;

use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use obrain_common::types::{EdgeId, NodeId, Value};
use obrain_core::graph::lpg::Node;
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use sha2::{Digest, Sha256};
use uuid::Uuid;

use super::analytics::{achever_la_mise_a_jour, poser_par_marqueur, sans_marqueur, MAJ};
use super::task::{ecritures, supprimer_a_l_ouverture, SUPPRESSION};
use super::vues::voisins;
#[cfg(any(test, feature = "mock-store"))]
use super::Interruption;
use super::{
    decision, etiquettes, synapse, trace, Ecriture, Etat, NonPorte, ObrainGraphStore,
    RapportOuverture,
};
use crate::epistemic::model::{
    ConsultOutcome, ConsultRun, ConsultRunUpdate, ConsultScope, ConsultTrace, ScopeEntities,
};
use crate::epistemic::{Deduction, Ingestion, Observation, RevisionRecord, Source, Standing};
use crate::neo4j::client::Neo4jClient;
use crate::neo4j::document::{Document, DocumentChunk, DocumentChunkHit};
use crate::neo4j::traits::NoteStore;
use crate::notes::provenance;
use crate::notes::{
    EntityType, MemoryHorizon, Note, NoteAnchor, NoteAuthorKind, NoteFilters, NoteImportance,
    NoteScope, NoteStatus, NoteType, PropagatedNote, PropagationScope,
};

pub(super) mod ancres;
mod parcours;
mod propagation;
mod vecteur;

const LABEL: &str = "Note";
const BROUILLON: &str = "_brouillon";
const APPARTIENT: &str = "HAS_NOTE";
const SUCCEDE: &str = "SUPERSEDES";

/// Delete one edge of a note write. The engine refusing it means the index named an edge
/// the base does not delete: base and index disagree, so the store is indeterminate until a
/// restart rebuilds the index (same contract as `apres_ecriture`), and the call fails.
pub(super) fn supprimer_arete(w: &mut Ecriture<'_>, arete: EdgeId, methode: &str) -> Result<()> {
    let supprimee = !w.suppression_d_arete_refusee() && w.db.delete_edge(arete);
    if !supprimee {
        w.interne
            .indetermine
            .store(true, std::sync::atomic::Ordering::Release);
        bail!(
            "obrain a refusé la suppression de l'arête {arete:?} ({methode}) : base \
             indéterminée, redémarrer"
        );
    }
    Ok(())
}

/// A refusal, by name, with the reason it is not ported.
fn refus<T>(methode: &'static str, raison: &'static str) -> Result<T> {
    Err(anyhow::Error::new(NonPorte(methode)).context(raison))
}

/// `project_id` of the scope a note is attached to, as Neo4j stores the scope.
fn scope_vers_proprietes(scope: &NoteScope) -> (&'static str, String) {
    match scope {
        NoteScope::Workspace => ("workspace", String::new()),
        NoteScope::Project => ("project", String::new()),
        NoteScope::Module(p) => ("module", p.clone()),
        NoteScope::File(p) => ("file", p.clone()),
        NoteScope::Function(p) => ("function", p.clone()),
        NoteScope::Struct(p) => ("struct", p.clone()),
        NoteScope::Trait(p) => ("trait", p.clone()),
    }
}

fn scope_depuis_proprietes(type_: &str, chemin: String) -> NoteScope {
    match type_ {
        "module" => NoteScope::Module(chemin),
        "file" => NoteScope::File(chemin),
        "function" => NoteScope::Function(chemin),
        "struct" => NoteScope::Struct(chemin),
        "trait" => NoteScope::Trait(chemin),
        // As Neo4j's decoding: anything else, `workspace` included, is `Project`.
        _ => NoteScope::Project,
    }
}

/// The properties a creation writes, in the order it writes them. Mirrors the
/// `CREATE` of `Neo4jClient::create_note`.
fn proprietes_de_creation(note: &Note) -> Result<Vec<(&'static str, Value)>> {
    // The three floats a list sorts on must be finite: NaN has no place in a total order
    // (`partial_cmp` made the order non-transitive). Neo4j would store it; this is a
    // named divergence, refused at the write.
    for (nom, v) in [
        ("staleness_score", note.staleness_score),
        ("energy", note.energy),
        ("scar_intensity", note.scar_intensity),
    ] {
        if !v.is_finite() {
            bail!(
                "`{nom}` non fini ({v}) refusé : un tri total ne peut pas le ranger. Neo4j \
                 l'accepterait ; divergence assumée"
            );
        }
    }
    let (scope_type, scope_path) = scope_vers_proprietes(&note.scope);
    let mut p: Vec<(&'static str, Value)> = vec![
        ("id", Value::from(note.id.to_string())),
        ("note_type", Value::from(note.note_type.to_string())),
        ("status", Value::from(note.status.to_string())),
        ("importance", Value::from(note.importance.to_string())),
        ("scope_type", Value::from(scope_type)),
        ("scope_path", Value::from(scope_path)),
        ("content", Value::from(note.content.clone())),
        (
            "tags",
            Value::List(
                note.tags
                    .iter()
                    .map(|t| Value::from(t.clone()))
                    .collect::<Vec<_>>()
                    .into(),
            ),
        ),
        ("created_at", Value::from(note.created_at.to_rfc3339())),
        ("created_by", Value::from(note.created_by.clone())),
        ("author_kind", Value::from(note.author_kind.as_str())),
        (
            "human_confirmed_at",
            Value::from(
                note.human_confirmed_at
                    .map(|d| d.to_rfc3339())
                    .unwrap_or_default(),
            ),
        ),
        (
            "human_confirmed_by",
            Value::from(note.human_confirmed_by.clone().unwrap_or_default()),
        ),
        (
            "last_confirmed_at",
            Value::from(
                note.last_confirmed_at
                    .unwrap_or(note.created_at)
                    .to_rfc3339(),
            ),
        ),
        (
            "last_confirmed_by",
            Value::from(note.last_confirmed_by.clone().unwrap_or_default()),
        ),
        ("staleness_score", Value::from(note.staleness_score)),
        ("energy", Value::from(note.energy)),
        (
            "last_activated",
            Value::from(note.last_activated.unwrap_or(note.created_at).to_rfc3339()),
        ),
        (
            "changes_json",
            Value::from(serde_json::to_string(&note.changes)?),
        ),
        (
            "assertion_rule_json",
            Value::from(
                note.assertion_rule
                    .as_ref()
                    .map(|r| serde_json::to_string(r).unwrap_or_default())
                    .unwrap_or_default(),
            ),
        ),
        ("scar_intensity", Value::from(note.scar_intensity)),
        (
            "memory_horizon",
            Value::from(note.memory_horizon.to_string()),
        ),
        ("activation_count", Value::from(note.activation_count)),
        (
            "valid_from",
            Value::from(note.valid_from.map(|d| d.to_rfc3339()).unwrap_or_default()),
        ),
        (
            "valid_until",
            Value::from(note.valid_until.map(|d| d.to_rfc3339()).unwrap_or_default()),
        ),
        (
            "revision_json",
            Value::from(
                note.revision
                    .as_ref()
                    .map(|r| serde_json::to_string(r).unwrap_or_default())
                    .unwrap_or_default(),
            ),
        ),
        (
            "sharing_consent",
            Value::from(note.sharing_consent.as_db_str()),
        ),
    ];
    if let Some(c) = note.confidence {
        p.push(("confidence", Value::from(c)));
    }
    if let Some(pid) = note.project_id {
        p.push(("project_id", Value::from(pid.to_string())));
    }
    Ok(p)
}

/// One note: where it lives in the base, what the base says about it (decoded
/// once), its `updated_at`, and its links.
#[derive(Clone)]
pub(super) struct EntreeNote {
    /// Links on disk that this backend does not resolve (an unported domain, or a
    /// missing target). Their presence makes `get_note_anchors` refuse by name.
    non_resolus: usize,
    /// Targets that a base migrated from Neo4j links with more than one `LINKED_TO` edge.
    /// The index keeps one; `link` and `unlink` would leave the others on disk (stale
    /// hashes, or a link back at the next open), so they refuse by name for those targets.
    /// The value is the number of extra edges (counted in `non_resolus` too).
    doublons: BTreeMap<NodeId, usize>,
    noeud: NodeId,
    note: Note,
    /// Fingerprint of the list projection. Recomputed lazily on publication
    /// or reopen. Links and the vector live outside the returned note.
    empreinte: OnceLock<[u8; 32]>,
    vecteur: vecteur::VecteurNote,
    statut_vecteur_actif: bool,
    type_projection: String,
    importance_projection: Option<String>,
    energie_projection: f64,
    mise_a_jour: Option<DateTime<Utc>>,
    liens: Vec<ancres::Lien>,
}

impl EntreeNote {
    /// Decode the node (one hydration) into an entry with the given links.
    fn decoder(db: &ObrainDB, noeud: NodeId, liens: Vec<ancres::Lien>) -> Result<Self> {
        decoder_note(noeud, &lecteur(db, noeud)?, liens)
    }
}

/// A property lookup over one hydration of the node.
fn lecteur(db: &ObrainDB, noeud: NodeId) -> Result<impl Fn(&str) -> Option<Value>> {
    let n = db
        .get_node(noeud)
        .ok_or_else(|| anyhow!("nœud Note {noeud:?} indexé mais absent de la base"))?;
    Ok(move |cle: &str| {
        n.get_property(cle)
            .filter(|v| !matches!(v, Value::Null))
            .cloned()
    })
}

/// Decode the domain note and the raw vector fields from the same node snapshot.
fn decoder_note(
    noeud: NodeId,
    get: &dyn Fn(&str) -> Option<Value>,
    liens: Vec<ancres::Lien>,
) -> Result<EntreeNote> {
    let chaine = |cle: &str| get(cle).and_then(|v| v.as_str().map(str::to_string));
    // The three shapes a stored date can take: ISO string, `Timestamp` (obrain's
    // `datetime()`), `ZonedDatetime` (what the copy wrote at first). A PRESENT but
    // unreadable date is an error, so this node is quarantined by name — read as
    // undated instead, it is how 130 713 migrated nodes were lost.
    let instant = |cle: &str| super::date_propriete(get, cle);
    let entier = |cle: &str| get(cle).and_then(|v| v.as_int64());
    let reel = |cle: &str| get(cle).and_then(|v| v.as_float64());

    let id: Uuid = chaine("id")
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| anyhow!("nœud Note sans propriété `id` lisible"))?;
    let requis = |cle: &str| chaine(cle).ok_or_else(|| anyhow!("note {id} sans propriété `{cle}`"));
    let status_brut = requis("status")?;
    let note_type_brut = requis("note_type")?;
    let created_by = requis("created_by")?;
    let content = requis("content")?;
    // Required, through the same decoder as the optional dates: a string-only
    // read took the migrator's `ZonedDatetime` for an absent property (G6).
    let created_at: DateTime<Utc> = instant("created_at")
        .map_err(|e| anyhow!("note {id} : {e}"))?
        .ok_or_else(|| anyhow!("note {id} sans propriété `created_at`"))?;
    let type_scope = chaine("scope_type").unwrap_or_else(|| "project".to_string());
    let chemin_scope = chaine("scope_path").unwrap_or_default();
    let tags = get("tags")
        .and_then(|v| {
            v.as_list().map(|l| {
                l.iter()
                    .filter_map(|e| e.as_str().map(str::to_string))
                    .collect()
            })
        })
        .unwrap_or_default();
    let changes_json = chaine("changes_json").unwrap_or_else(|| "[]".to_string());
    let assertion_json = chaine("assertion_rule_json").unwrap_or_default();
    let revision_json = chaine("revision_json").unwrap_or_default();
    let resultat_json = chaine("last_assertion_result_json").unwrap_or_default();
    let importance_brute = chaine("importance");
    let energie_brute = reel("energy");

    let note = Note {
        id,
        project_id: chaine("project_id")
            .filter(|s| !s.is_empty())
            .and_then(|s| s.parse().ok()),
        note_type: note_type_brut.parse().unwrap_or(NoteType::Observation),
        status: status_brut.parse().unwrap_or(NoteStatus::Active),
        importance: importance_brute
            .as_deref()
            .and_then(|s| s.parse().ok())
            .unwrap_or(NoteImportance::Medium),
        scope: scope_depuis_proprietes(&type_scope, chemin_scope),
        content,
        tags,
        anchors: vec![],
        created_at,
        created_by: created_by.clone(),
        author_kind: chaine("author_kind")
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| NoteAuthorKind::infer_from_created_by(&created_by)),
        confidence: reel("confidence"),
        human_confirmed_at: instant("human_confirmed_at")?,
        human_confirmed_by: chaine("human_confirmed_by").filter(|s| !s.is_empty()),
        last_confirmed_at: instant("last_confirmed_at")?,
        last_confirmed_by: chaine("last_confirmed_by"),
        staleness_score: reel("staleness_score").unwrap_or(0.0),
        energy: energie_brute.unwrap_or(1.0),
        scar_intensity: reel("scar_intensity").unwrap_or(0.0),
        memory_horizon: chaine("memory_horizon")
            .and_then(|s| s.parse().ok())
            .unwrap_or(MemoryHorizon::Consolidated),
        activation_count: entier("activation_count").unwrap_or(0),
        last_activated: instant("last_activated")?,
        supersedes: chaine("supersedes").and_then(|s| s.parse().ok()),
        superseded_by: chaine("superseded_by").and_then(|s| s.parse().ok()),
        valid_from: instant("valid_from")?,
        valid_until: instant("valid_until")?,
        revision: (!revision_json.is_empty())
            .then(|| serde_json::from_str(&revision_json).ok())
            .flatten(),
        changes: serde_json::from_str(&changes_json).unwrap_or_default(),
        assertion_rule: (!assertion_json.is_empty())
            .then(|| serde_json::from_str(&assertion_json).ok())
            .flatten(),
        last_assertion_result: (!resultat_json.is_empty())
            .then(|| serde_json::from_str(&resultat_json).ok())
            .flatten(),
        revision_reason: chaine("revision_reason").filter(|s| !s.is_empty()),
        reactivation_count: entier("reactivation_count").unwrap_or(0),
        last_reactivated: instant("last_reactivated")?,
        freshness_pinged_at: instant("freshness_pinged_at")?,
        sharing_consent: consentement_lu(get, id)?,
    };
    Ok(EntreeNote {
        non_resolus: 0,
        doublons: BTreeMap::new(),
        noeud,
        note,
        empreinte: OnceLock::new(),
        vecteur: vecteur::VecteurNote::lire(vecteur::BLOC, get).0,
        // Neo4j selects by raw status and gives the visualization its own defaults.
        statut_vecteur_actif: matches!(status_brut.as_str(), "active" | "needs_review"),
        type_projection: note_type_brut,
        importance_projection: importance_brute,
        energie_projection: energie_brute.unwrap_or(0.5),
        mise_a_jour: instant("updated_at")?,
        liens,
    })
}

/// The sharing consent of a note node. ABSENT is `NotSet` (a note written before
/// consent existed). PRESENT but unreadable — an unknown value, an empty string, a
/// non-string — is an error, so the note is quarantined: reading it `NotSet` would
/// open to sharing a note whose refusal is stored in a form this decoder does not know.
/// Neo4j reads it `NotSet` (`from_db_str`): a divergence on the strict side.
fn consentement_lu(
    get: &dyn Fn(&str) -> Option<Value>,
    id: Uuid,
) -> Result<crate::episodes::distill_models::SharingConsent> {
    use crate::episodes::distill_models::SharingConsent;
    let Some(v) = get("sharing_consent") else {
        return Ok(SharingConsent::NotSet);
    };
    match v.as_str() {
        Some("not_set") => Ok(SharingConsent::NotSet),
        Some("explicit_allow") => Ok(SharingConsent::ExplicitAllow),
        Some("explicit_deny") => Ok(SharingConsent::ExplicitDeny),
        Some("policy_auto") => Ok(SharingConsent::PolicyAuto),
        _ => bail!("note {id} : `sharing_consent` illisible ({v:?}) : la note est mise en quarantaine plutôt que lue `NotSet`"),
    }
}
/// The index of the notes.
#[derive(Default)]
pub(super) struct IndexNotes {
    /// Ids of nodes that are on disk but could not be read at open (quarantined): a new
    /// note may not take one of them, or two nodes would share an id.
    reserves: HashSet<Uuid>,
    par_id: HashMap<Uuid, EntreeNote>,
    /// The note that a node is: what an edge leads to is a node.
    par_noeud: HashMap<NodeId, Uuid>,
    /// Notes attached to a project, by project id.
    par_projet: HashMap<Uuid, BTreeSet<Uuid>>,
    /// Notes with no project (`project_id` absent).
    globales: BTreeSet<Uuid>,
    /// The notes linked to a node, in their [`ancres::Rang`].
    par_cible: HashMap<NodeId, BTreeSet<ancres::Rang>>,
    /// The nodes linked by a note that could not be read at open.
    cibles_illisibles: HashSet<NodeId>,
    /// The nodes that a note is linked to, and that no domain served at open.
    cibles_non_servies: HashSet<NodeId>,
    /// The links met while the notes are read at open, until [`ancres::resoudre`] takes them.
    aretes: Vec<ancres::Arete>,
    /// `Note` nodes left on disk at open because they could not be read (quarantined):
    /// a count over every note would miss them (see `sharing.rs`).
    en_quarantaine: usize,
}

impl IndexNotes {
    /// The node of a note this backend holds (for the persona domain's `USES` edges).
    pub(super) fn noeud_de(&self, id: Uuid) -> Option<NodeId> {
        self.par_id.get(&id).map(|e| e.noeud)
    }

    /// The entry of a note, `None` when the base holds none of this id. `Err` when it holds one
    /// that opening could not read.
    fn entree(&self, id: Uuid) -> Result<Option<&EntreeNote>> {
        if self.reserves.contains(&id) {
            bail!(
                "la note {id} est sur disque mais en quarantaine (illisible à l'ouverture) : le \
                 backend obrain ne répond pas pour elle"
            );
        }
        Ok(self.par_id.get(&id))
    }

    /// The note this backend holds under `id`, and its node (none for an unknown id).
    #[cfg(test)]
    pub(super) fn note_et_noeud(&self, id: Uuid) -> Option<(&Note, NodeId)> {
        self.par_id.get(&id).map(|e| (&e.note, e.noeud))
    }

    /// Whether `id` is reserved: a `Note` node of this id was quarantined at open.
    #[cfg(test)]
    pub(super) fn reservee(&self, id: Uuid) -> bool {
        self.reserves.contains(&id)
    }

    /// Whether a held note is current knowledge, as `get_persona_subgraph` reads it in
    /// Neo4j: status `active` or `needs_review`, and not superseded.
    pub(super) fn est_courante(&self, id: Uuid) -> bool {
        self.par_id.get(&id).is_some_and(|e| {
            matches!(e.note.status, NoteStatus::Active | NoteStatus::NeedsReview)
                && e.note.superseded_by.is_none()
        })
    }

    /// Insert an entry, and its memberships.
    fn inscrire(&mut self, mut e: EntreeNote) {
        // A cloned entry may have been modified before it was published.
        e.empreinte = OnceLock::new();
        let id = e.note.id;
        match e.note.project_id {
            Some(p) => {
                self.par_projet.entry(p).or_default().insert(id);
            }
            None => {
                self.globales.insert(id);
            }
        }
        let rang = ancres::Rang::de(&e);
        for l in &e.liens {
            self.par_cible.entry(l.cible).or_default().insert(rang);
        }
        self.par_noeud.insert(e.noeud, id);
        self.par_id.insert(id, e);
    }

    /// Remove an entry and all its memberships.
    fn desinscrire(&mut self, id: Uuid) -> Option<EntreeNote> {
        let e = self.par_id.remove(&id)?;
        self.par_noeud.remove(&e.noeud);
        match e.note.project_id {
            Some(p) => {
                if let Some(s) = self.par_projet.get_mut(&p) {
                    s.remove(&id);
                    if s.is_empty() {
                        self.par_projet.remove(&p);
                    }
                }
            }
            None => {
                self.globales.remove(&id);
            }
        }
        let rang = ancres::Rang::de(&e);
        for l in &e.liens {
            if let Some(s) = self.par_cible.get_mut(&l.cible) {
                s.remove(&rang);
                if s.is_empty() {
                    self.par_cible.remove(&l.cible);
                }
            }
        }
        Some(e)
    }

    /// The notes of a project; else those of the projects of a workspace; else all of them.
    fn du_perimetre(
        &self,
        etat: &Etat,
        projet: Option<Uuid>,
        espace: Option<&str>,
    ) -> Vec<&EntreeNote> {
        let projets = match (projet, espace) {
            (Some(projet), _) => HashSet::from([projet]),
            (None, Some(slug)) => etat.espaces.projets_du_slug(slug),
            (None, None) => return self.par_id.values().collect(),
        };
        let ids = projets.iter().filter_map(|p| self.par_projet.get(p));
        ids.flatten().filter_map(|id| self.par_id.get(id)).collect()
    }

    /// A note is gone, with its edges: those that linked it to something, and those of the
    /// notes linked to it.
    fn oublier(&mut self, id: Uuid, noeud: NodeId) {
        self.desinscrire(id);
        for source in self.par_cible.remove(&noeud).unwrap_or_default() {
            if let Some(e) = self.par_id.get_mut(&source.note()) {
                e.liens.retain(|l| l.cible != noeud);
                e.non_resolus -= e.doublons.remove(&noeud).unwrap_or(0);
            }
        }
    }

    /// Publish a new state of a note (after its durability step).
    fn publier(&mut self, e: EntreeNote) {
        self.desinscrire(e.note.id);
        self.inscrire(e);
    }

    /// Rebuild the index from the persisted `Note` nodes at open: drafts are deleted (with
    /// their edges), what a call left half way is finished, what cannot be addressed is
    /// quarantined. The `LINKED_TO` edges met on the way are kept aside: what they reach is
    /// known once every domain is ([`ancres::resoudre`]). A scan of the notes and of their
    /// out-edges: O(notes + their links), paid at open only.
    pub(super) fn reconstruire(db: &ObrainDB, rapport: &mut RapportOuverture) -> Result<Self> {
        let mut index = Self::default();
        for noeud in etiquettes::noeuds(db, LABEL) {
            let n = db.get_node(noeud);
            let porte = |cle: &&str| n.as_ref().is_some_and(|n| n.get_property(cle).is_some());
            let lue = match [SUPPRESSION, MAJ, trace::COMMENCE].iter().any(porte) {
                false => Some(Lue::du_noeud(db, noeud, n)),
                true => achever_une_note(db, noeud, rapport),
            };
            let Some(mut lue) = lue else {
                continue;
            };
            if lue.brouillon {
                supprimer_a_l_ouverture(db, noeud);
                rapport.brouillons_supprimes += 1;
                continue;
            }
            index.reserves.extend(lue.reserve);
            if let Ok(e) = &lue.entree {
                if index.par_id.contains_key(&e.note.id) {
                    lue.entree = Err(anyhow!("id {} déjà pris", e.note.id));
                }
            }
            match lue.entree {
                Ok(entree) => {
                    let note = entree.note.id;
                    for (cible, arete) in lue.liens {
                        index.aretes.push(ancres::Arete { note, cible, arete });
                    }
                    for coupee in lue.synapses_coupees {
                        db.delete_edge(coupee);
                        rapport.brouillons_supprimes += 1;
                    }
                    index.inscrire(entree);
                }
                Err(e) => {
                    let cibles = lue.liens.into_iter().map(|(cible, _)| cible);
                    index.cibles_illisibles.extend(cibles);
                    index.en_quarantaine += 1;
                    rapport
                        .en_quarantaine
                        .push(format!("nœud Note {noeud:?} : {e}"));
                }
            }
        }
        Ok(index)
    }
}

/// What opening reads of a note.
struct Lue {
    /// Its creation never reached its end.
    brouillon: bool,
    entree: Result<EntreeNote>,
    /// The identifier of a note that cannot be read: nobody else takes it.
    reserve: Option<Uuid>,
    liens: Vec<(NodeId, EdgeId)>,
    /// The synapses that were being made when the base stopped (`synapse.rs`, "Atomicity"): this reads every edge that
    /// leaves the note, so it finds them.
    synapses_coupees: Vec<EdgeId>,
}

impl Lue {
    fn du_noeud(db: &ObrainDB, noeud: NodeId, n: Option<Node>) -> Self {
        let store = db.store();
        let get = |cle: &str| {
            let valeur = n.as_ref()?.get_property(cle);
            valeur.filter(|v| !matches!(v, Value::Null)).cloned()
        };
        let vide = |n: &Node| n.properties.is_empty() && store.out_degree(noeud) == 0;
        let entree = match n {
            None => Err(anyhow!("illisible")),
            Some(_) => sans_marqueur(&get, "note", |get| decoder_note(noeud, get, vec![])),
        };
        let mut lue = Self {
            brouillon: get(BROUILLON).is_some() || n.as_ref().is_some_and(vide),
            reserve: get("id")
                .filter(|_| entree.is_err())
                .and_then(|id| id.as_str()?.parse().ok()),
            entree,
            liens: vec![],
            synapses_coupees: vec![],
        };
        for (cible, arete) in store.edges_from(noeud, Direction::Outgoing) {
            match store.edge_type(arete).as_deref() {
                Some(ancres::LIEN) => lue.liens.push((cible, arete)),
                Some(synapse::SYNAPSE) if synapse::creation_coupee(db, arete) => {
                    lue.synapses_coupees.push(arete);
                }
                _ => {}
            }
        }
        lue
    }
}

/// Finishes what the stop of the base left half done on a note. None when that was to delete it.
fn achever_une_note(db: &ObrainDB, noeud: NodeId, rapport: &mut RapportOuverture) -> Option<Lue> {
    let en_suppression = |n: &Node| n.get_property(SUPPRESSION).is_some();
    if db.get_node(noeud).as_ref().is_some_and(en_suppression) {
        supprimer_a_l_ouverture(db, noeud);
        rapport.suppressions_achevees += 1;
        return None;
    }
    if achever_la_mise_a_jour(db, noeud) {
        rapport.mises_a_jour_achevees += 1;
    }
    trace::achever(db, noeud, rapport);
    Some(Lue::du_noeud(db, noeud, db.get_node(noeud)))
}

/// What the domains that point at a note (`skill.rs`, `sharing.rs`) may read of
/// the note index. Read-only: a note is written by this module.
impl IndexNotes {
    /// The decoded note of `id`, its node, and how many of its links this backend
    /// does not resolve (an anchor it could not serve).
    pub(super) fn consulter(&self, id: Uuid) -> Option<(&Note, NodeId, usize)> {
        self.par_id
            .get(&id)
            .map(|e| (&e.note, e.noeud, e.non_resolus))
    }

    /// Every note this backend holds.
    pub(super) fn toutes(&self) -> impl Iterator<Item = &Note> + '_ {
        self.par_id.values().map(|e| &e.note)
    }

    /// Every held note with its node, in id order (what `agent.rs` reads: the beliefs, the
    /// authors).
    pub(super) fn avec_noeuds(&self) -> Vec<(&Note, NodeId)> {
        let mut v: Vec<(&Note, NodeId)> =
            self.par_id.values().map(|e| (&e.note, e.noeud)).collect();
        v.sort_by_key(|(n, _)| n.id);
        v
    }

    /// Whether a node of this id is on disk but was quarantined at open.
    pub(super) fn est_reservee(&self, id: Uuid) -> bool {
        self.reserves.contains(&id)
    }

    /// How many `Note` nodes were quarantined at open.
    pub(super) fn en_quarantaine(&self) -> usize {
        self.en_quarantaine
    }

    /// The notes attached to a project (`project_id`), in id order, with their node.
    pub(super) fn du_projet(&self, projet: Uuid) -> Vec<(Uuid, NodeId)> {
        self.par_projet
            .get(&projet)
            .into_iter()
            .flatten()
            .filter_map(|id| self.par_id.get(id).map(|e| (*id, e.noeud)))
            .collect()
    }

    /// Every note this backend holds, with its node.
    pub(super) fn toutes_avec_noeud(&self) -> impl Iterator<Item = (&Note, NodeId)> + '_ {
        self.par_id.values().map(|e| (&e.note, e.noeud))
    }

    /// Publish a note entry returned by [`poser_proprietes_de_note`], AFTER the durability
    /// step of the write that made it.
    pub(super) fn publier_entree(&mut self, e: EntreeNote) {
        self.publier(e);
    }
}

/// Set properties on a note node (one engine write each, in order) and re-decode the note,
/// WITHOUT making it durable or publishing it: the caller does both once its whole write is
/// done ([`IndexNotes::publier_entree`]). `Ok(None)`: no such note, nothing written.
pub(super) fn poser_proprietes_de_note(
    w: &mut Ecriture<'_>,
    id: Uuid,
    proprietes: Vec<(&'static str, Value)>,
) -> Result<Option<EntreeNote>> {
    let Some(ancienne) = ObrainGraphStore::entree_de(w, id)? else {
        return Ok(None);
    };
    for (cle, valeur) in proprietes {
        w.etape()?;
        w.poser(ancienne.noeud, cle, valeur);
    }
    Ok(Some(ObrainGraphStore::relire(w, &ancienne)?))
}

/// Write ONE property that another domain keeps on a note node (`sharing_consent`,
/// `sharing.rs`), then publish the re-decoded note after the durability step.
/// `Ok(false)`: this backend holds no note of that id (nothing written).
pub(super) fn ecrire_propriete_de_note(
    w: &mut Ecriture<'_>,
    id: Uuid,
    cle: &'static str,
    valeur: Value,
) -> Result<bool> {
    let Some(ancienne) = ObrainGraphStore::entree_de(w, id)? else {
        return Ok(false);
    };
    // The new value, or the one it replaces, in a blob column: the full flush.
    w.etape()?;
    w.poser(ancienne.noeud, cle, valeur);
    let entree = ObrainGraphStore::relire(w, &ancienne)?;
    w.rendre_durable()?;
    w.index_mut()?.notes.publier(entree);
    Ok(true)
}

/// Write SEVERAL properties that another domain keeps on a note node (`None` removes the
/// property), one engine write each in the order given, then publish the re-decoded note
/// after the durability step. `Ok(false)`: this backend holds no note of that id (nothing
/// written). Not atomic: an interruption leaves the properties before it written, which is
/// why the caller orders them so that every prefix reads as a valid note.
pub(super) fn ecrire_proprietes_de_note(
    w: &mut Ecriture<'_>,
    id: Uuid,
    proprietes: Vec<(&'static str, Option<Value>)>,
) -> Result<bool> {
    let Some(ancienne) = ObrainGraphStore::entree_de(w, id)? else {
        return Ok(false);
    };
    for (cle, valeur) in proprietes {
        w.etape()?;
        match valeur {
            Some(v) => w.poser(ancienne.noeud, cle, v),
            None => {
                w.db.remove_node_property(ancienne.noeud, cle);
            }
        }
    }
    let entree = ObrainGraphStore::relire(w, &ancienne)?;
    w.rendre_durable()?;
    w.index_mut()?.notes.publier(entree);
    Ok(true)
}

impl ObrainGraphStore {
    /// The note entry of `id`, from the indexes, as a clone (the write closures
    /// work on a copy and publish a new state).
    fn entree_de(w: &Ecriture<'_>, id: Uuid) -> Result<Option<EntreeNote>> {
        Ok(w.index()?.notes.par_id.get(&id).cloned())
    }

    /// The decoded state of a note, read back from the engine after a write.
    fn relire(w: &Ecriture<'_>, e: &EntreeNote) -> Result<EntreeNote> {
        let mut r = w.apres_ecriture(EntreeNote::decoder(w.db, e.noeud, e.liens.clone()))?;
        r.non_resolus = e.non_resolus;
        r.doublons = e.doublons.clone();
        Ok(r)
    }

    /// The `Project` node of `id`, if this backend holds that project.
    fn noeud_projet(w: &Ecriture<'_>, id: Uuid) -> Result<Option<NodeId>> {
        Ok(w.index()?.projets.noeud_de(id))
    }
}

/// The ported half of `NoteStore`. The name of the trait method is the name of
/// its refusal, so a refusal is findable by grepping the contract.
impl ObrainGraphStore {
    /// Archives the notes of a project, and takes them from it, by sections. What takes one from the
    /// project is written last: a stop leaves it there, for the next call.
    pub(super) async fn archiver_les_notes(&self, projet: Uuid, nom: &str) -> Result<()> {
        let siennes = self.lire(|_, etat| Ok(etat.notes.du_projet(projet)))?;
        for section in siennes.chunks(decision::PAR_SECTION) {
            let (section, nom) = (section.to_vec(), nom.to_string());
            self.ecrire(
                || (),
                move |(), w: &mut Ecriture<'_>| {
                    let source = w.index()?.projets.noeud_de(projet);
                    ecritures(w, |w| {
                        for (_, note) in &section {
                            for (cle, valeur) in decision::archivage(&nom) {
                                w.etape()?;
                                w.poser(*note, cle, valeur);
                            }
                            for (porteur, arete) in
                                voisins(w.db, *note, Direction::Incoming, APPARTIENT)
                            {
                                if Some(porteur) == source {
                                    w.etape()?;
                                    w.db.delete_edge(arete);
                                }
                            }
                            w.etape()?;
                            w.db.remove_node_property(*note, "project_id");
                        }
                        Ok(())
                    })?;
                    let mut entrees = Vec::with_capacity(section.len());
                    for (id, _) in &section {
                        if let Some(note) = Self::entree_de(w, *id)? {
                            entrees.push(Self::relire(w, &note)?);
                        }
                    }
                    w.rendre_durable()?;
                    let mut etat = w.index_mut()?;
                    for entree in entrees {
                        etat.notes.publier(entree);
                    }
                    Ok(())
                },
            )
            .await?;
        }
        Ok(())
    }
}

/// The regular and witnessed reads must select and order exactly the same rows.
fn page_de_notes(
    etat: &Etat,
    project_id: Option<Uuid>,
    workspace_slug: Option<&str>,
    filters: &NoteFilters,
    witnessed: bool,
) -> Result<(Vec<Note>, usize, Option<String>)> {
    let limite = filters.limit.unwrap_or(50);
    let decalage = filters.offset.unwrap_or(0);
    if limite < 0 || decalage < 0 {
        bail!("LIMIT ou SKIP négatif refusé (Neo4j refuse aussi)");
    }
    let tri_champ = note_order_field(filters.sort_by.as_deref());
    let desc = note_ordre_desc(filters.sort_order.as_deref());
    let candidats: Vec<&EntreeNote> = if filters.global_only == Some(true) {
        etat.notes
            .globales
            .iter()
            .filter_map(|id| etat.notes.par_id.get(id))
            .collect()
    } else {
        etat.notes.du_perimetre(etat, project_id, workspace_slug)
    };
    let mut notes: Vec<&EntreeNote> = candidats
        .into_iter()
        .filter(|e| filtre_note(&e.note, filters))
        .collect();
    notes.sort_by(|a, b| {
        let ord = cmp_tri(a, b, tri_champ);
        if desc {
            ord.reverse()
        } else {
            ord
        }
    });
    let total = notes.len();
    let revision = witnessed
        .then(|| revision_des_notes(project_id, workspace_slug, filters, &notes))
        .transpose()?;
    let page = notes
        .into_iter()
        .skip(decalage as usize)
        .take(limite as usize)
        .map(|e| e.note.clone())
        .collect();
    Ok((page, total, revision))
}

/// Content identity, derived entirely from durable data. Never use a WAL
/// length, volatile notification count or query transaction epoch here.
/// A -> B -> A intentionally restores the same identity when every exposed
/// field and the order are identical. This is not a log position.
fn revision_des_notes(
    project_id: Option<Uuid>,
    workspace_slug: Option<&str>,
    filters: &NoteFilters,
    notes: &[&EntreeNote],
) -> Result<String> {
    let mut scope = filters.clone();
    scope.offset = None;
    scope.limit = None;
    let context = serde_json::to_vec(&(project_id, workspace_slug, scope))?;
    let mut digest = Sha256::new();
    digest.update(b"po.notes.snapshot.v1\0");
    digest.update((context.len() as u64).to_be_bytes());
    digest.update(context);
    digest.update((notes.len() as u64).to_be_bytes());
    for entry in notes {
        // One 32-byte block per ordered row, including those outside this page.
        // Object keys in the optional history are independent of insertion order.
        if entry.empreinte.get().is_none() {
            let mut value = serde_json::to_value(&entry.note)?;
            value.sort_all_objects();
            let hash = Sha256::digest(serde_json::to_vec(&value)?);
            let _ = entry.empreinte.set(hash.into());
        }
        digest.update(entry.empreinte.get().expect("note fingerprint set above"));
    }
    Ok(hex::encode(digest.finalize()))
}

#[async_trait]
impl NoteStore for ObrainGraphStore {
    // ------------------------------------------------------------------
    // The documents: written in `document.rs`.
    // ------------------------------------------------------------------

    async fn create_document(&self, document: &Document, chunks: &[DocumentChunk]) -> Result<()> {
        self.creer_le_document(document, chunks).await
    }

    async fn get_document(&self, id: Uuid) -> Result<Option<Document>> {
        self.document(id)
    }

    async fn find_document_by_sha256(
        &self,
        sha256: &str,
        project_id: Option<Uuid>,
    ) -> Result<Option<Document>> {
        self.document_de_l_empreinte(sha256, project_id)
    }

    async fn list_project_documents(&self, project_id: Uuid) -> Result<Vec<Document>> {
        self.documents_du_projet(project_id)
    }

    async fn get_document_chunks(&self, document_id: Uuid) -> Result<Vec<DocumentChunk>> {
        self.morceaux_du_document(document_id).await
    }

    async fn upsert_document_chunks(
        &self,
        document_id: Uuid,
        chunks: &[DocumentChunk],
    ) -> Result<usize> {
        self.ecrire_les_morceaux_du_document(document_id, chunks)
            .await
    }

    async fn set_document_chunk_embeddings(
        &self,
        embeddings: &[(Uuid, Vec<f32>)],
        model: &str,
    ) -> Result<usize> {
        self.ecrire_les_vecteurs_des_morceaux(embeddings, model)
            .await
    }

    async fn vector_search_document_chunks(
        &self,
        embedding: &[f32],
        limit: usize,
        project_id: Option<Uuid>,
        min_similarity: Option<f64>,
    ) -> Result<Vec<DocumentChunkHit>> {
        self.morceaux_proches(embedding, limit, project_id, min_similarity)
            .await
    }

    async fn delete_document(&self, id: Uuid) -> Result<bool> {
        self.supprimer_le_document(id).await
    }

    async fn link_document_to_entity(
        &self,
        document_id: Uuid,
        entity_type: &EntityType,
        entity_id: &str,
    ) -> Result<bool> {
        self.lier_le_document(document_id, entity_type, entity_id)
            .await
    }

    async fn unlink_document_from_entity(
        &self,
        document_id: Uuid,
        entity_type: &EntityType,
        entity_id: &str,
    ) -> Result<()> {
        self.delier_le_document(document_id, entity_type, entity_id)
            .await
    }

    async fn get_documents_for_entity(
        &self,
        entity_type: &EntityType,
        entity_id: &str,
    ) -> Result<Vec<Document>> {
        self.documents_de_l_entite(entity_type, entity_id).await
    }

    async fn link_note_to_document(&self, note_id: Uuid, document_id: Uuid) -> Result<()> {
        let document = document_id.to_string();
        self.lier_la_note(note_id, &EntityType::Document, &document, None, None)
            .await
            .map(|_| ())
    }

    // ------------------------------------------------------------------
    // Knowledge notes: ported.
    // ------------------------------------------------------------------

    async fn create_note(&self, note: &Note) -> Result<()> {
        let n = note.clone();
        self.ecrire(
            move || n,
            move |n, w: &mut Ecriture<'_>| {
                let (projet_noeud, proprietes) = {
                    let etat = w.index()?;
                    if etat.notes.par_id.contains_key(&n.id) {
                        bail!("une note d'id {} existe déjà", n.id);
                    }
                    if etat.notes.reserves.contains(&n.id) {
                        bail!(
                            "l'id {} est réservé : un nœud Note de cet id est sur disque, \
                             illisible à l'ouverture (quarantaine). Il n'est ni repris ni écrasé",
                            n.id
                        );
                    }
                    let projet = match n.project_id {
                        Some(p) => etat.projets.noeud_de(p),
                        None => None,
                    };
                    (projet, proprietes_de_creation(&n)?)
                };
                let noeud = etiquettes::nouveau(w, LABEL);
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::ApresLeNoeud)?;
                w.etape()?;
                w.poser(noeud, BROUILLON, Value::from(true));
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::ApresLeMarqueur)?;
                for (k, (cle, valeur)) in proprietes.into_iter().enumerate() {
                    w.etape()?;
                    w.poser(noeud, cle, valeur);
                    #[cfg(any(test, feature = "mock-store"))]
                    w.point(Interruption::ApresLaPropriete(k + 1))?;
                    // Only the test hook reads the rank.
                    #[cfg(not(any(test, feature = "mock-store")))]
                    let _ = k;
                }
                if let Some(projet) = projet_noeud {
                    let _ = w.db.create_edge(projet, noeud, APPARTIENT);
                }
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::AvantLeRetraitDuMarqueur)?;
                w.etape()?;
                w.db.remove_node_property(noeud, BROUILLON);
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::ApresLeRetraitDuMarqueur)?;
                let entree = EntreeNote::decoder(w.db, noeud, vec![]).and_then(|e| {
                    if e.note.id == n.id {
                        Ok(e)
                    } else {
                        bail!("la note relue n'a pas l'id écrit")
                    }
                });
                let entree = w.apres_ecriture(entree)?;
                w.rendre_durable()?;
                w.index_mut()?.notes.publier(entree);
                Ok(())
            },
        )
        .await?;
        // Its author is a node, and the note is one of its own: as Neo4j, never a reason to
        // refuse the note.
        if let Some(agent) = provenance::parse_actor(&note.created_by) {
            if let Err(e) = self.agent_assurer(agent, None).await {
                tracing::warn!(error = %e, "the node of the author of a note could not be made");
            }
            if let Err(e) = self.agent_a_ecrit(agent, note.id).await {
                tracing::warn!(error = %e, "the note could not be given to its author");
            }
        }
        Ok(())
    }

    async fn get_note(&self, id: Uuid) -> Result<Option<Note>> {
        self.lire(|_, etat| Ok(etat.notes.par_id.get(&id).map(|e| e.note.clone())))
    }

    async fn update_note(
        &self,
        id: Uuid,
        content: Option<String>,
        importance: Option<NoteImportance>,
        status: Option<NoteStatus>,
        tags: Option<Vec<String>>,
        staleness_score: Option<f64>,
    ) -> Result<Option<Note>> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(ancienne) = Self::entree_de(w, id)? else {
                    return Ok(None);
                };
                let staleness = staleness_score.filter(|v| v.is_finite());
                let noeud = ancienne.noeud;
                let maj = Utc::now();
                w.etape()?;
                w.poser(noeud, "updated_at", Value::from(maj.to_rfc3339()));
                if let Some(c) = &content {
                    w.etape()?;
                    w.poser(noeud, "content", Value::from(c.clone()));
                }
                if let Some(i) = importance {
                    w.etape()?;
                    w.poser(noeud, "importance", Value::from(i.to_string()));
                }
                if let Some(s) = status {
                    w.etape()?;
                    w.poser(noeud, "status", Value::from(s.to_string()));
                }
                if let Some(t) = &tags {
                    w.etape()?;
                    w.poser(
                        noeud,
                        "tags",
                        Value::List(
                            t.iter()
                                .map(|x| Value::from(x.clone()))
                                .collect::<Vec<_>>()
                                .into(),
                        ),
                    );
                }
                if let Some(s) = staleness {
                    w.etape()?;
                    w.poser(noeud, "staleness_score", Value::from(s));
                }
                let entree = Self::relire(w, &ancienne)?;
                w.rendre_durable()?;
                let note = entree.note.clone();
                w.index_mut()?.notes.publier(entree);
                Ok(Some(note))
            },
        )
        .await
    }

    async fn rescope_note(&self, note_id: Uuid, project_id: Option<Uuid>) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(ancienne) = Self::entree_de(w, note_id)? else {
                    return Ok(());
                };
                let noeud = ancienne.noeud;
                let projet_noeud = match project_id {
                    Some(p) => Self::noeud_projet(w, p)?,
                    None => None,
                };
                // The `HAS_NOTE` edge is moved with the property: the old one goes,
                // and a new one is drawn only towards a project this backend holds.
                let anciennes: Vec<EdgeId> =
                    w.db.store()
                        .edges_from(noeud, Direction::Incoming)
                        .into_iter()
                        .filter(|(_, a)| {
                            w.db.get_edge(*a)
                                .is_some_and(|e| &*e.edge_type == APPARTIENT)
                        })
                        .map(|(_, a)| a)
                        .collect();
                for a in anciennes {
                    w.etape()?;
                    w.db.delete_edge(a);
                }
                match project_id {
                    Some(p) => {
                        w.etape()?;
                        w.poser(noeud, "project_id", Value::from(p.to_string()))
                    }
                    None => {
                        w.etape()?;
                        w.db.remove_node_property(noeud, "project_id");
                    }
                }
                if let Some(pn) = projet_noeud {
                    w.etape()?;
                    w.db.create_edge(pn, noeud, APPARTIENT);
                }
                let entree = Self::relire(w, &ancienne)?;
                w.rendre_durable()?;
                w.index_mut()?.notes.publier(entree);
                Ok(())
            },
        )
        .await
    }

    async fn delete_note(&self, id: Uuid) -> Result<bool> {
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let Some(e) = Self::entree_de(w, id)? else {
                return Ok(false);
            };
            let noeud = e.noeud;
            // The marker first: from there, opening finishes a deletion that was cut, and
            // never serves a note with part of its edges.
            w.etape()?;
            w.poser(noeud, SUPPRESSION, Value::from(true));
            // DETACH DELETE: every edge of the note goes with it, in both directions.
            let aretes: Vec<EdgeId> =
                w.db.store()
                    .edges_from(noeud, Direction::Outgoing)
                    .into_iter()
                    .chain(w.db.store().edges_from(noeud, Direction::Incoming))
                    .map(|(_, a)| a)
                    .collect();
            for a in aretes {
                w.etape()?;
                supprimer_arete(w, a, "delete_note")?;
            }
            w.etape()?;
            let supprime = !w.suppression_de_noeud_refusee() && w.db.delete_node(noeud);
            if !supprime {
                // The edges are already gone: what is on disk is no longer the state
                // before this call. Same contract as `apres_ecriture`: everything is
                // refused until a restart rebuilds the index from the base.
                w.interne
                    .indetermine
                    .store(true, std::sync::atomic::Ordering::Release);
                bail!(
                    "obrain a refusé la suppression du nœud {noeud:?} (note {id}) APRÈS la \
                     suppression de ses arêtes : base indéterminée, redémarrer"
                );
            }
            #[cfg(any(test, feature = "mock-store"))]
            w.point(Interruption::ApresLaSuppression)?;
            w.rendre_durable()?;
            w.index_mut()?.notes.oublier(id, noeud);
            Ok(true)
        })
        .await
    }

    async fn list_notes(
        &self,
        project_id: Option<Uuid>,
        workspace_slug: Option<&str>,
        filters: &NoteFilters,
    ) -> Result<(Vec<Note>, usize)> {
        self.lire(|_, etat| {
            let (page, total, _) = page_de_notes(etat, project_id, workspace_slug, filters, false)?;
            Ok((page, total))
        })
    }

    async fn list_notes_snapshot(
        &self,
        project_id: Option<Uuid>,
        workspace_slug: Option<&str>,
        filters: &NoteFilters,
    ) -> Result<(Vec<Note>, usize, Option<String>)> {
        let workspace = workspace_slug.map(str::to_owned);
        let filters = filters.clone();
        // Wait for the writer's durability point and index publication, check
        // the health of the store again, then sample the whole projection once.
        self.lire_instantane(move |_, etat| {
            page_de_notes(etat, project_id, workspace.as_deref(), &filters, true)
        })
        .await
    }

    async fn link_note_to_entity(
        &self,
        note_id: Uuid,
        entity_type: &EntityType,
        entity_id: &str,
        signature_hash: Option<&str>,
        body_hash: Option<&str>,
    ) -> Result<bool> {
        self.lier_la_note(note_id, entity_type, entity_id, signature_hash, body_hash)
            .await
    }

    async fn propagate_structural_links(&self, project_id: Uuid) -> Result<usize> {
        self.propager_par_le_code(project_id).await
    }

    async fn propagate_high_level_links(&self, project_id: Uuid) -> Result<usize> {
        self.propager_par_les_ensembles(project_id).await
    }

    async fn propagate_note_via_feature_graph(
        &self,
        note_id: Uuid,
        feature_graph_id: &str,
    ) -> Result<usize> {
        self.propager_la_note(note_id, EntityType::FeatureGraph, feature_graph_id)
            .await
    }

    async fn propagate_note_via_skill(&self, note_id: Uuid, skill_id: &str) -> Result<usize> {
        self.propager_la_note(note_id, EntityType::Skill, skill_id)
            .await
    }

    async fn propagate_note_via_protocol(&self, note_id: Uuid, protocol_id: &str) -> Result<usize> {
        self.propager_la_note(note_id, EntityType::Protocol, protocol_id)
            .await
    }

    async fn propagate_semantic_links(
        &self,
        project_id: Uuid,
        min_similarity: f64,
    ) -> Result<usize> {
        self.propager_par_les_vecteurs(project_id, min_similarity)
            .await
    }

    async fn semantic_anchor_note(
        &self,
        note_id: Uuid,
        project_id: Uuid,
        min_similarity: f64,
    ) -> Result<usize> {
        self.ancrer_par_les_vecteurs(note_id, project_id, min_similarity)
            .await
    }

    async fn anchor_orphan_notes_to_project(&self, project_id: Uuid) -> Result<usize> {
        self.rattacher_les_orphelines(project_id).await
    }

    async fn unlink_note_from_entity(
        &self,
        note_id: Uuid,
        entity_type: &EntityType,
        entity_id: &str,
    ) -> Result<()> {
        self.delier_la_note(note_id, entity_type, entity_id).await
    }

    async fn get_notes_for_entity(
        &self,
        entity_type: &EntityType,
        entity_id: &str,
    ) -> Result<Vec<Note>> {
        self.notes_de_l_entite(entity_type, entity_id).await
    }

    async fn get_propagated_notes(
        &self,
        entity_type: &EntityType,
        entity_id: &str,
        max_depth: u32,
        min_score: f64,
        relation_types: Option<&[String]>,
        source_project_id: Option<Uuid>,
        force_cross_project: bool,
    ) -> Result<Vec<PropagatedNote>> {
        let perimetre = PropagationScope::from_params(source_project_id, force_cross_project);
        let relations = Neo4jClient::propagation_relations(relation_types);
        self.notes_propagees(
            entity_type,
            entity_id,
            max_depth,
            min_score,
            relations,
            perimetre,
        )
        .await
    }

    async fn get_workspace_notes_for_project(
        &self,
        project_id: Uuid,
        propagation_factor: f64,
    ) -> Result<Vec<PropagatedNote>> {
        self.notes_des_espaces_du_projet(project_id, propagation_factor)
    }

    async fn supersede_note(&self, old_note_id: Uuid, new_note_id: Uuid) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (Some(vieille), Some(nouvelle)) = (
                    Self::entree_de(w, old_note_id)?,
                    Self::entree_de(w, new_note_id)?,
                ) else {
                    return Ok(());
                };
                w.etape()?;
                w.poser(vieille.noeud, "status", Value::from("archived"));
                w.etape()?;
                w.poser(
                    vieille.noeud,
                    "superseded_by",
                    Value::from(new_note_id.to_string()),
                );
                w.etape()?;
                w.poser(
                    nouvelle.noeud,
                    "supersedes",
                    Value::from(old_note_id.to_string()),
                );
                // MERGE: the edge is drawn once.
                let deja =
                    w.db.store()
                        .edges_from(nouvelle.noeud, Direction::Outgoing)
                        .into_iter()
                        .any(|(cible, a)| {
                            cible == vieille.noeud
                                && w.db.get_edge(a).is_some_and(|e| &*e.edge_type == SUCCEDE)
                        });
                if !deja {
                    w.etape()?;
                    w.db.create_edge(nouvelle.noeud, vieille.noeud, SUCCEDE);
                }
                let entree_vieille = Self::relire(w, &vieille)?;
                let entree_nouvelle = Self::relire(w, &nouvelle)?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                etat.notes.publier(entree_vieille);
                etat.notes.publier(entree_nouvelle);
                Ok(())
            },
        )
        .await
    }

    async fn confirm_note(&self, note_id: Uuid, confirmed_by: &str) -> Result<Option<Note>> {
        // A confirmation is a SIGNATURE only when a person gives it (as Neo4j).
        let par_humain = !confirmed_by.starts_with("agent:")
            && !confirmed_by.starts_with("system")
            && !confirmed_by.is_empty();
        let par = confirmed_by.to_string();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(e) = Self::entree_de(w, note_id)? else {
                    return Ok(None);
                };
                let noeud = e.noeud;
                // Superseded: a note that a newer one replaced is not resurrected.
                let remplacee = e.note.superseded_by.is_some()
                    || w.db
                        .store()
                        .edges_from(noeud, Direction::Incoming)
                        .into_iter()
                        .any(|(_, a)| w.db.get_edge(a).is_some_and(|x| &*x.edge_type == SUCCEDE));
                let maintenant = Utc::now();
                w.etape()?;
                w.poser(
                    noeud,
                    "last_confirmed_at",
                    Value::from(maintenant.to_rfc3339()),
                );
                w.etape()?;
                w.poser(noeud, "last_confirmed_by", Value::from(par.clone()));
                if par_humain {
                    w.etape()?;
                    w.poser(
                        noeud,
                        "human_confirmed_at",
                        Value::from(maintenant.to_rfc3339()),
                    );
                    w.etape()?;
                    w.poser(noeud, "human_confirmed_by", Value::from(par.clone()));
                }
                w.etape()?;
                w.poser(noeud, "staleness_score", Value::from(0.0_f64));
                if !remplacee {
                    w.etape()?;
                    w.poser(noeud, "status", Value::from("active"));
                    let energie = e.note.energy + 0.3;
                    w.etape()?;
                    w.poser(noeud, "energy", Value::from(energie.min(1.0)));
                }
                w.etape()?;
                w.poser(
                    noeud,
                    "last_activated",
                    Value::from(maintenant.to_rfc3339()),
                );
                let entree = Self::relire(w, &e)?;
                w.rendre_durable()?;
                let note = entree.note.clone();
                w.index_mut()?.notes.publier(entree);
                Ok(Some(note))
            },
        )
        .await
    }

    async fn get_notes_needing_review(
        &self,
        project_id: Option<Uuid>,
        workspace_slug: Option<&str>,
    ) -> Result<Vec<Note>> {
        self.lire(|_, etat| {
            let candidats = etat.notes.du_perimetre(etat, project_id, workspace_slug);
            let mut notes: Vec<&Note> = candidats
                .into_iter()
                .map(|e| &e.note)
                .filter(|n| matches!(n.status, NoteStatus::NeedsReview | NoteStatus::Stale))
                .collect();
            // ORDER BY staleness_score DESC, importance DESC, id DESC LIMIT 500.
            notes.sort_by(|a, b| {
                cmp_nombre(b.staleness_score, a.staleness_score)
                    .then_with(|| b.importance.cmp(&a.importance))
                    .then_with(|| b.id.cmp(&a.id))
            });
            Ok(notes.into_iter().take(500).cloned().collect())
        })
    }

    async fn update_staleness_scores(&self) -> Result<usize> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let maintenant = Utc::now();
                let depassees: Vec<(EntreeNote, f64)> = {
                    let etat = w.index()?;
                    synapse::refus_si_notes_en_quarantaine(&etat, "update_staleness_scores")?;
                    let actives = etat.notes.par_id.values().filter(|e| {
                        e.note.status == NoteStatus::Active
                            && e.note.note_type != NoteType::Assertion
                            && e.note.last_confirmed_at.is_some()
                    });
                    let perimees = actives.map(|e| (e, e.note.staleness_at(maintenant)));
                    perimees
                        .filter(|(e, p)| (e.note.staleness_score - p).abs() > 0.01)
                        .map(|(e, p)| (e.clone(), p))
                        .collect()
                };
                let total = depassees.len();
                let mut relues = Vec::with_capacity(total);
                for (e, peremption) in depassees {
                    let score = ("staleness_score", Value::from(peremption));
                    if peremption > 0.8 {
                        // Two properties: the note is never left with the score of a stale one
                        // and still active, which no later pass would see.
                        let statut = ("status", Value::from(NoteStatus::Stale.to_string()));
                        ecritures(w, |w| poser_par_marqueur(w, e.noeud, vec![score, statut]))?;
                    } else {
                        w.etape()?;
                        w.poser(e.noeud, score.0, score.1);
                    }
                    relues.push(Self::relire(w, &e)?);
                }
                if total > 0 {
                    w.rendre_durable()?;
                    let mut etat = w.index_mut()?;
                    for e in relues {
                        etat.notes.publier(e);
                    }
                }
                Ok(total)
            },
        )
        .await
    }

    async fn get_note_anchors(&self, note_id: Uuid) -> Result<Vec<NoteAnchor>> {
        self.ancres_de_la_note(note_id).await
    }

    async fn set_note_embedding(
        &self,
        note_id: Uuid,
        embedding: &[f32],
        model: &str,
    ) -> Result<()> {
        self.ecrire_embedding_note(note_id, embedding, model).await
    }

    async fn get_note_embedding(&self, note_id: Uuid) -> Result<Option<Vec<f32>>> {
        self.lire(|_, etat| etat.notes.embedding_note(note_id))
    }

    async fn vector_search_notes(
        &self,
        embedding: &[f32],
        limit: usize,
        project_id: Option<Uuid>,
        workspace_slug: Option<&str>,
        min_similarity: Option<f64>,
    ) -> Result<Vec<(Note, f64)>> {
        let store = Self {
            interne: self.interne.clone(),
        };
        let embedding = embedding.into();
        let workspace_slug = workspace_slug.map(str::to_owned);
        tokio::task::spawn_blocking(move || {
            let requete = vecteur::EmbeddingNote::nouveau(embedding)?;
            store.lire(|_, etat| {
                let espaces = if project_id.is_none() {
                    workspace_slug
                        .as_deref()
                        .map(|slug| etat.espaces.projets_du_slug(slug))
                } else {
                    None
                };
                etat.notes.chercher_vecteurs(
                    &requete,
                    limit,
                    project_id,
                    espaces.as_ref(),
                    min_similarity,
                )
            })
        })
        .await?
    }

    async fn list_notes_without_embedding(
        &self,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<Note>, usize)> {
        self.lire(|_, etat| etat.notes.notes_sans_vecteur(limit, offset))
    }

    // ------------------------------------------------------------------
    // The epistemic layer and the consultations: written in `epistemique.rs`.
    // ------------------------------------------------------------------

    async fn create_epistemic_source(&self, source: &Source) -> Result<()> {
        self.epistemique_source(source).await
    }

    async fn create_ingestion(&self, ingestion: &Ingestion) -> Result<()> {
        self.epistemique_ingestion(ingestion).await
    }

    async fn create_observation(&self, observation: &Observation) -> Result<()> {
        self.epistemique_observation(observation).await
    }

    async fn create_deduction(&self, deduction: &Deduction) -> Result<()> {
        self.epistemique_deduction(deduction).await
    }

    async fn set_retracted(&self, id: Uuid, retracted: bool, cause: &str) -> Result<Vec<Uuid>> {
        self.epistemique_retirer(id, retracted, cause).await
    }

    async fn set_contradiction(
        &self,
        a: Uuid,
        b: Uuid,
        open: bool,
        cause: &str,
    ) -> Result<Vec<Uuid>> {
        self.epistemique_contredire(a, b, open, cause).await
    }

    async fn epistemic_standing(&self, id: Uuid) -> Result<Standing> {
        self.epistemique_statut(id)
    }

    async fn revision_journal(&self, id: Uuid) -> Result<Vec<RevisionRecord>> {
        self.epistemique_journal(id)
    }

    async fn create_consult_run(&self, run: &ConsultRun) -> Result<()> {
        self.consultation_creer(run).await
    }

    async fn update_consult_run(&self, id: Uuid, update: &ConsultRunUpdate) -> Result<ConsultRun> {
        self.consultation_modifier(id, update).await
    }

    async fn get_consult_trace(&self, id: Uuid) -> Result<Option<ConsultTrace>> {
        self.consultation_trace(id)
    }

    async fn scope_entities(
        &self,
        scope: &ConsultScope,
        excluded_projects: &[Uuid],
    ) -> Result<ScopeEntities> {
        self.entites_du_perimetre(scope, excluded_projects).await
    }

    async fn personas_for_entities(&self, ids: &[Uuid]) -> Result<Vec<(Uuid, f64)>> {
        self.personas_des_entites(ids).await
    }

    async fn record_persona_outcome(
        &self,
        persona_id: Uuid,
        outcome: ConsultOutcome,
    ) -> Result<(f64, f64)> {
        self.persona_bilan(persona_id, outcome).await
    }
}

/// Note properties a list may sort on (the same whitelist as Neo4j's).
const NOTE_SORT_FIELDS: &[&str] = &[
    "created_at",
    "updated_at",
    "importance",
    "status",
    "note_type",
    "staleness_score",
    "energy",
    "last_confirmed_at",
    "last_activated",
    "scar_intensity",
];

fn note_order_field(requested: Option<&str>) -> &'static str {
    requested
        .and_then(|r| NOTE_SORT_FIELDS.iter().find(|f| **f == r))
        .copied()
        .unwrap_or("created_at")
}

/// `DESC` unless the request says `asc`, as Neo4j's `note_order_dir`.
fn note_ordre_desc(requested: Option<&str>) -> bool {
    !matches!(requested.map(|d| d.trim().to_ascii_lowercase()), Some(d) if d == "asc")
}

/// Compares two numbers as Neo4j's `ORDER BY` does (`FloatingPointValue::compareTo`,
/// that is Java's `Double.compare`): `-0.0` before `0.0`, and every NaN after every
/// number, whatever its sign bit. `f64::total_cmp` alone puts a negative NaN first. A NaN
/// is refused at the write, but a migrated base can hold one.
fn cmp_nombre(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.total_cmp(&b),
    }
}

/// Ascending comparison of a nullable value: nulls LAST (as Cypher ascending).
fn ord_nullable<T>(x: Option<&T>, y: Option<&T>, cmp: impl Fn(&T, &T) -> Ordering) -> Ordering {
    match (x, y) {
        (Some(a), Some(b)) => cmp(a, b),
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Greater,
        (Some(_), None) => Ordering::Less,
    }
}

/// The ascending order of a list: by the field (nulls LAST), then by id. The caller
/// reverses it for `DESC`, which puts nulls first, as Cypher does.
fn cmp_tri(a: &EntreeNote, b: &EntreeNote, champ: &str) -> Ordering {
    let (na, nb) = (&a.note, &b.note);
    let par_champ = match champ {
        "updated_at" => ord_nullable(a.mise_a_jour.as_ref(), b.mise_a_jour.as_ref(), |x, y| {
            x.cmp(y)
        }),
        "last_confirmed_at" => ord_nullable(
            na.last_confirmed_at.as_ref(),
            nb.last_confirmed_at.as_ref(),
            |x, y| x.cmp(y),
        ),
        "last_activated" => ord_nullable(
            na.last_activated.as_ref(),
            nb.last_activated.as_ref(),
            |x, y| x.cmp(y),
        ),
        "importance" => na.importance.cmp(&nb.importance),
        "status" => na.status.to_string().cmp(&nb.status.to_string()),
        "note_type" => na.note_type.to_string().cmp(&nb.note_type.to_string()),
        "staleness_score" => cmp_nombre(na.staleness_score, nb.staleness_score),
        "energy" => cmp_nombre(na.energy, nb.energy),
        "scar_intensity" => cmp_nombre(na.scar_intensity, nb.scar_intensity),
        // `note_order_field` only yields NOTE_SORT_FIELDS; `created_at` is its default.
        _ => na.created_at.cmp(&nb.created_at),
    };
    par_champ.then_with(|| na.id.cmp(&nb.id))
}

/// The predicates of `list_notes` (`build_note_where`), on the decoded note.
fn filtre_note(n: &Note, f: &NoteFilters) -> bool {
    if let Some(ref statuts) = f.status {
        if !statuts.contains(&n.status) {
            return false;
        }
    }
    if let Some(ref types) = f.note_type {
        if !types.contains(&n.note_type) {
            return false;
        }
    }
    if let Some(ref imp) = f.importance {
        if !imp.contains(&n.importance) {
            return false;
        }
    }
    if let Some(ref tags) = f.tags {
        if !tags.iter().all(|t| n.tags.contains(t)) {
            return false;
        }
    }
    // A NaN is excluded by both bounds, as Neo4j's `NaN >= x` (NULL in WHERE) excludes it.
    if let Some(min) = f.min_staleness.filter(|v| v.is_finite()) {
        if n.staleness_score.is_nan() || n.staleness_score < min {
            return false;
        }
    }
    if let Some(max) = f.max_staleness.filter(|v| v.is_finite()) {
        if n.staleness_score.is_nan() || n.staleness_score > max {
            return false;
        }
    }
    if let Some(ref s) = f.search {
        if !s.trim().is_empty() && !n.content.to_lowercase().contains(&s.to_lowercase()) {
            return false;
        }
    }
    true
}
