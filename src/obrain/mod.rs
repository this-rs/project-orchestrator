//! The obrain storage backend (`storage.backend = "obrain"`, feature
//! `obrain-backend`).
//!
//! The `GraphStore` traits stay the domain layer; this module implements them on an embedded obrain
//! base, one file per domain, whole. A method that comes down from `main` before it is ported is refused
//! by name: see [`NonPorte`] and `build/refus_obrain.rs`, which generates the refusals of a trait that no
//! file implements, and which FAILS THE BUILD if a hand-written `impl` leaves out a method of its trait
//! (it would silently inherit the contract's default).
//!
//! Each file says what it refuses in a given case (a node that could not be read at open), and why:
//! - [`ProjectStore`](crate::neo4j::traits::ProjectStore) (`project.rs`) and
//!   [`WorkspaceStore`](crate::neo4j::traits::WorkspaceStore) (`workspace.rs`);
//! - [`PlanStore`](crate::neo4j::traits::PlanStore) (`plan.rs`; constraints and links to
//!   projects in `constraint.rs`, tasks, dependencies, waves and day plan in `task.rs`, steps
//!   in `step.rs`) and [`ReleaseStore`](crate::neo4j::traits::ReleaseStore) (`release.rs`;
//!   what releases and milestones link to, and the lists over several plans, in `liens.rs`);
//! - what the work on a task leaves: [`DecisionStore`](crate::neo4j::traits::DecisionStore)
//!   (`decision.rs`), [`CommitStore`](crate::neo4j::traits::CommitStore) (`commit.rs`),
//!   [`PlanRunStore`](crate::neo4j::traits::PlanRunStore) (`planrun.rs`: runs, executions of
//!   agents, plan triggers, ingress);
//! - [`ProtocolStore`](crate::neo4j::traits::ProtocolStore) (`protocol.rs`) and
//!   [`ProtocolRunStore`](crate::neo4j::traits::ProtocolRunStore) (`protocolrun.rs`);
//! - [`NoteStore`](crate::neo4j::traits::NoteStore) (`note.rs`) with its epistemic layer
//!   (`epistemique.rs`: sources, observations, deductions, their revision, the consultations
//!   and the reasoning trees);
//! - [`SkillStore`](crate::neo4j::traits::SkillStore) (`skill.rs`),
//!   [`PersonaStore`](crate::neo4j::traits::PersonaStore) (`persona.rs` and `persona/`) and
//!   [`SharingStore`](crate::neo4j::traits::SharingStore) (`sharing.rs`);
//! - [`FeatureGraphStore`](crate::neo4j::traits::FeatureGraphStore) (`featuregraph.rs` and
//!   `featuregraph/`);
//! - [`AuthStore`](crate::neo4j::traits::AuthStore) (`auth.rs`),
//!   [`FederationStore`](crate::neo4j::traits::FederationStore) (`federation.rs`),
//!   [`ChatStore`](crate::neo4j::traits::ChatStore) (`chat.rs`; what links a session to the
//!   tasks, the plans and the runs in `conversations.rs`),
//!   [`AnalyticsStore`](crate::neo4j::traits::AnalyticsStore) (`analytics.rs`) and
//!   [`TriggerStore`](crate::neo4j::traits::TriggerStore) (`trigger.rs`);
//! - [`CodeStore`](crate::neo4j::traits::CodeStore) (`code.rs` and `code/`): the files, their symbols,
//!   what links them, and what the analysis of the code writes on them. How a project goes, in figures,
//!   is in `bilans.rs`.
//!
//! The search store of the base is in `search.rs`, its trajectory store in `trajectoire.rs`.
//!
//! # How obrain is used
//!
//! - Through its **Rust API** (`ObrainDB::create_node`, `set_node_property`,
//!   `delete_node`, …), not through a query language: the Cypher front-end is
//!   not covered by obrain's default CI, and one grouping form is under
//!   investigation.
//! - Those direct writes are outside any obrain transaction: each property is
//!   its own WAL record and there is no multi-property atomic write. Atomicity
//!   is therefore built here, by ordering (see `project.rs`: a draft marker
//!   written first and removed last, repaired at open).
//! - **Durability** is the WAL fsync (`ObrainDB::flush_wal`), once per write,
//!   which obrain documents as the source of truth that replay rebuilds the rest
//!   from. Since obrain #123, a value above 256 bytes — a `String`, a `Bytes`, or
//!   a bincode-encoded `List`/`Map`/`Path` — is journaled in the WAL WITH its
//!   value (`BlobColumnWrite`/`BlobColumnClear` frames) and replayed on reopen,
//!   so a write that carries one no longer pays the full flush per write. The
//!   full flush (`commit_wal`) runs every [`FLUSH_COMPLET_TOUS_LES`] writes, once
//!   [`FLUSH_COMPLET_APRES_OCTETS`] bytes of values have been written since the
//!   last one, and at close: it bounds the WAL a restart replays (obrain
//!   truncates its WAL only inside a full flush).
//! - Two classes of value are still NOT recovered by obrain's WAL: a
//!   `Value::Vector` (its `VecColumnWrite` frame carries no value) and a blob
//!   value above obrain's `BLOB_WAL_MAX_BYTES` (32 MiB, [`PLAFOND_WAL_OBRAIN`]).
//!   Every property write of a write closure goes through ONE point,
//!   `Ecriture::poser` / `Ecriture::poser_arete` (a source scan in this module's
//!   tests forbids a direct `set_node_property` / `set_edge_property` elsewhere),
//!   and that point runs the full flush RIGHT AFTER writing such a value, before
//!   anything else the closure writes (the draft marker's removal, a later
//!   property): the value is on disk before the write can be acknowledged or
//!   look committed. A full flush rather than a refusal because obrain's direct
//!   API has no rollback: a refusal in the middle of a closure would leave the
//!   properties written before it applied and unacknowledged.
//! - **Known limit, obrain's, not closed here**: when obrain fails to APPEND a
//!   value's frame to the WAL (`BlobColumnWrite`, or the inline `PropSetInline`),
//!   it logs the failure (`tracing::error!`) and returns normally; the next
//!   `flush_wal` fsyncs what was appended and returns `Ok`. The write is then
//!   acknowledged by this backend while its value would not survive a kill
//!   before the next full flush. obrain keeps no error on its writer for the
//!   next fsync to return (obrain-db/obrain#161). The fsync itself is
//!   proved by obrain's own counter (`wal_fsyncs`); what a power cut does to an
//!   acknowledged write is obrain's guarantee, not re-proved here.
//! - What the files of the engine refuse, it keeps in memory, and says in its log alone:
//!   `Ecriture::poser` looks for each value where the next start will, and a write that misses one is
//!   not acknowledged (`refus_muets.rs`).
//! - obrain addresses a node by an internal `NodeId`; the domain addresses it
//!   by `Uuid`. The index between the two lives in memory and is **rebuilt
//!   from the persisted nodes at every open** (a scan of the node zone: O(nodes),
//!   measured in `examples/obrain_mesures.rs`).
//! - **PO is the single writer** of the base. obrain v0.0.1 does not guarantee
//!   properties written by two processes; it takes an exclusive lock on the
//!   directory at open, and refuses a second writable handle in the same
//!   process. This module adds nothing to that lock and never opens the base
//!   in shared-write mode.
//!
//! # Locks
//!
//! Two levels, so that nobody reads behind an fsync:
//! - `ecrivain` serializes WRITERS from validation to fsync, in the order they
//!   asked for it ([`Tours`]);
//! - `etat` (the indexes, which hold the decoded projects) is write-locked only
//!   to publish a write — AFTER its fsync — never around disk or fsync. A reader
//!   waits, at worst, for a handful of in-memory operations, and is served the
//!   previous state until the write is durable (create, update, delete alike).
//!
//! Reads are served inline (obrain reads are mmap and hash lookups); writes run
//! on the blocking pool. A few rare reads do wait for the writer, by choice
//! (`ObrainGraphStore::lire_instantane`): they walk the edges in the engine, which a
//! write changes BEFORE its fsync, and somebody acts on what they answer.
//!
//! The code graph is not in the indexes: a million symbols stay in the engine. Its reads are frequent
//! and may be long, so they hold neither lock (`ObrainGraphStore::lire_le_graphe`): each checks, once
//! done, that no write of the code graph took place meanwhile, and starts again otherwise.

#[cfg(test)]
mod admission_oracle;
mod agent;
mod analytics;
mod auth;
mod bilans;
mod causes;
mod chat;
mod code;
mod commit;
mod constraint;
mod conversations;
mod decision;
mod discussions;
mod disque;
mod document;
mod enrichissement;
mod entites;
mod epistemique;
#[doc(hidden)]
pub mod etiquettes;
mod featuregraph;
mod federation;
mod liens;
mod memoire;
#[cfg(any(test, feature = "mock-store"))]
mod mesure;
mod note;
mod persona;
mod plan;
mod planrun;
mod project;
#[cfg(test)]
mod propagation;
mod protocol;
mod protocolrun;
mod refus_muets;
mod release;
mod search;
mod shadow;
pub(crate) mod sharing;
mod skill;
mod step;
mod suppression;
mod synapse;
mod task;
pub(crate) mod tenus;
mod trace;
mod trajectoire;
mod trigger;
mod vecteur;
mod voisinage;
mod vues;
mod workspace;

#[cfg(any(test, feature = "mock-store"))]
pub use mesure::{Durabilite, Interruption, ValeurBrute};

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{
    Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError, RwLock, RwLockReadGuard,
    RwLockWriteGuard,
};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use chrono::{DateTime, FixedOffset, Utc};
use obrain_common::types::{EdgeId, NodeId, Value};
use obrain_engine::ObrainDB;
use uuid::Uuid;

use crate::neo4j::models::{DateChange, ProgressKind, TaskCounts};
use crate::neo4j::traits::{GraphStore, StoreCapabilities, Unavailable};

// The refusals: one generated `impl` per trait no file of this module
// implements, and the lists of what is refused / ported.
include!(concat!(env!("OUT_DIR"), "/obrain_refus.rs"));

/// A contract method the obrain backend does not implement yet.
///
/// Carried as a typed error (downcast it from the `anyhow::Error`) so a caller
/// can tell "not ported" from a real storage failure. The payload is
/// `<Trait>::<method>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("non porté sur le backend obrain : {0}")]
pub struct NonPorte(pub &'static str);

/// Every contract method this build refuses, as `<Trait>::<method>`.
pub fn methodes_refusees() -> &'static [&'static str] {
    REFUSEES
}

/// Every method of a trait implemented by hand, as `<Trait>::<method>`. The
/// build has checked that each one is written (see `build/refus_obrain.rs`).
pub fn methodes_portees() -> &'static [&'static str] {
    PORTEES
}

/// A stored date, decoded from the three shapes the corpus actually holds:
/// an ISO 8601 string (what Neo4j worked with, what this portage writes, and the
/// migrator with it), a `Timestamp` (obrain's own `datetime()`), and a
/// `ZonedDatetime` (what the migrator wrote at first, to the microsecond only).
///
/// `Ok(None)` means ABSENT: the caller decides what an absent date means, and
/// matches Neo4j's own default where that default is documented.
///
/// A value that is PRESENT but cannot be read is an `Err`, which quarantines
/// the node BY NAME at open. That distinction is the whole point: the previous
/// shape was `as_str()`, so a `ZonedDatetime` was indistinguishable from a
/// missing property — every migrated node was read as "no date" (130 713 of
/// them quarantined) and `decided_at` was then replaced by the time of the
/// read, silently. A default that hides a present value is an invention.
pub(crate) fn date_propriete(
    get: &dyn Fn(&str) -> Option<Value>,
    cle: &str,
) -> Result<Option<DateTime<Utc>>> {
    match get(cle) {
        Some(v) => date_valeur(&v, cle),
        None => Ok(None),
    }
}

/// An OPTIONAL date: present but unreadable is read ABSENT, with a warning that
/// names the property, the entity and the value received. The node stays served.
/// Quarantining a whole project or task for an unreadable `last_synced` or
/// `started_at` hides it from every reader, over a field nothing depends on; a
/// REQUIRED date keeps [`date_propriete`]'s error (named quarantine).
pub(crate) fn date_optionnelle(
    get: &dyn Fn(&str) -> Option<Value>,
    cle: &str,
    quoi: &str,
) -> Option<DateTime<Utc>> {
    match date_propriete(get, cle) {
        Ok(d) => d,
        Err(e) => {
            tracing::warn!(
                propriete = cle,
                entite = quoi,
                valeur = ?get(cle),
                "date optionnelle illisible, lue absente : {e:#}"
            );
            None
        }
    }
}

/// True when the node holds a date property that is PRESENT but unreadable.
/// [`date_optionnelle`] reads such a value as absent; a read-modify-write caller
/// must then leave the stored raw value alone, never remove or overwrite it
/// because it "read as absent".
pub(crate) fn date_brute_illisible(db: &ObrainDB, noeud: NodeId, cle: &str) -> bool {
    vues::valeur(db, noeud, cle).is_some_and(|v| date_valeur(&v, cle).is_err())
}

/// An instant, as Neo4j's `toString` writes it, which some answers show: the nanoseconds, without the
/// zeros that end them, and the offset.
pub(crate) fn dire(instant: impl Into<DateTime<FixedOffset>>) -> String {
    let instant = instant.into();
    let dit = instant.format("%Y-%m-%dT%H:%M:%S%.9f").to_string();
    let dit = dit.trim_end_matches('0').trim_end_matches('.');
    match instant.offset().local_minus_utc() {
        0 => format!("{dit}Z"),
        _ => format!("{dit}{}", instant.format("%:z")),
    }
}

/// The value-level half of [`date_propriete`], for the callers that already hold
/// the `Value` (an open-time index scan, for instance).
pub(crate) fn date_valeur(v: &Value, cle: &str) -> Result<Option<DateTime<Utc>>> {
    let micros = match v {
        Value::Null => return Ok(None),
        Value::String(s) => {
            // The portage WRITES `""` for an absent optional date (`trigger.rs`
            // and `persona.rs` writers do `d.map(instant).unwrap_or_else(|| texte(""))`).
            // An empty string is therefore the stored shape of "no date", not a
            // corrupt value: read as absent, or every node carrying an unset
            // optional date is quarantined at open. Measured: 15 tests of
            // `obrain_backend` fell on `human_confirmed_at` «  ».
            if s.trim().is_empty() {
                return Ok(None);
            }
            return s
                .parse::<DateTime<Utc>>()
                .map(Some)
                .map_err(|e| anyhow!("`{cle}` illisible (« {s} ») : {e}"));
        }
        Value::Timestamp(t) => t.as_micros(),
        Value::ZonedDatetime(z) => z.as_timestamp().as_micros(),
        _ => {
            return Err(anyhow!(
                "`{cle}` : type inattendu pour une date (attendu chaîne ISO, Timestamp ou \
                 ZonedDatetime)"
            ))
        }
    };
    DateTime::<Utc>::from_timestamp_micros(micros)
        .map(Some)
        .ok_or_else(|| anyhow!("`{cle}` : date hors bornes ({micros} µs depuis l'époque)"))
}

/// The methods written by hand that refuse on every call, as `<Trait>::<method>`: none. One that comes
/// down from `main` before it is ported is written as a named refusal, and named here.
pub const REFUS_ECRITS_A_LA_MAIN: &[&str] = &[];

/// The methods that really serve something: the ported methods of the domains,
/// without the hand-written refusals and without `GraphStore`'s own manifest.
pub fn methodes_qui_servent() -> Vec<&'static str> {
    PORTEES
        .iter()
        .copied()
        .filter(|m| !REFUS_ECRITS_A_LA_MAIN.contains(m) && !m.starts_with("GraphStore::"))
        .collect()
}

/// Contract methods that cannot carry a refusal (they do not return a
/// `Result`): the default body of the contract is kept for them.
pub fn defauts_conserves() -> &'static [&'static str] {
    DEFAUTS_CONSERVES
}

/// A full flush (`commit_wal`) every this many writes, on top of the per-write
/// WAL fsync: it bounds how much WAL a restart has to replay. Everybody waits for
/// it, half a second on the base in production, and a base that is written without
/// a pause met one every six seconds at 256.
pub const FLUSH_COMPLET_TOUS_LES: u64 = 1024;

/// A full flush as well once this many bytes of property values have been
/// written since the last one: [`FLUSH_COMPLET_TOUS_LES`] counts writes, and 256
/// writes of 30 MiB values would otherwise leave gigabytes of WAL for a restart
/// to replay (obrain measures ~3 ms per MiB replayed at open). Counted by
/// [`borne_encodee`], an upper bound of what each value weighs in a frame.
pub const FLUSH_COMPLET_APRES_OCTETS: u64 = 64 * 1024 * 1024;

/// obrain's `BLOB_WAL_MAX_BYTES` (`obrain-substrate/src/store.rs`, rev pinned in
/// `Cargo.toml`): a blob value whose tagged encoding (one type byte, then the
/// bytes) is LONGER than this is written to its column but not journaled. Not
/// re-exported by `obrain-engine`, hence mirrored; a pin bump re-reads it.
pub const PLAFOND_WAL_OBRAIN: usize = 32 * 1024 * 1024;

/// An upper bound of the bytes `valeur` weighs once encoded by obrain: the tagged
/// blob for a `String`/`Bytes` (exact: one type byte and the bytes), and a bound
/// of the bincode varint encoding for the others (each length or variant prefix
/// counted at its widest). Over-counting only brings a full flush forward.
pub fn borne_encodee(valeur: &Value) -> usize {
    fn bincode(v: &Value) -> usize {
        // Variant index: a varint u32, at most 5 bytes. A length: a varint u64, at
        // most 10. A fixed-width scalar (temporals measured at 9 to 29 bytes): 32.
        5 + match v {
            Value::String(s) => 10 + s.len(),
            Value::Bytes(b) => 10 + b.len(),
            Value::List(l) => 10 + l.iter().map(bincode).sum::<usize>(),
            Value::Map(m) => {
                10 + m
                    .iter()
                    .map(|(k, x)| 10 + k.as_str().len() + bincode(x))
                    .sum::<usize>()
            }
            Value::Path { nodes, edges } => {
                20 + nodes.iter().chain(edges.iter()).map(bincode).sum::<usize>()
            }
            Value::Vector(x) => 10 + 4 * x.len(),
            _ => 32,
        }
    }
    match valeur {
        Value::String(s) => 1 + s.len(),
        Value::Bytes(b) => 1 + b.len(),
        autre => 1 + bincode(autre),
    }
}

/// Whether obrain's WAL would NOT recover `valeur` after a kill: a vector (its
/// frame carries no value), or a blob longer than [`PLAFOND_WAL_OBRAIN`]. Exact
/// for a `String`/`Bytes`, conservative for a bincode-encoded value.
pub fn hors_du_wal(valeur: &Value) -> bool {
    matches!(valeur, Value::Vector(_)) || borne_encodee(valeur) > PLAFOND_WAL_OBRAIN
}

/// What makes a write durable, once per write. In a production build only the WAL
/// fsync exists; the test builds add the measures' and the tests' variants
/// (`mesure.rs`).
#[cfg(not(any(test, feature = "mock-store")))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Durabilite {
    /// The WAL fsync (`flush_wal`), and a full flush every
    /// [`FLUSH_COMPLET_TOUS_LES`] writes.
    Wal,
}

/// The file that says a base is PO's: written when PO creates the base (or by the
/// migration that produces one), required at open. Any directory with a
/// `substrate.meta` is an obrain base; only one with this file is a PO base.
pub const MARQUEUR_PO: &str = "po-obrain-base";
/// Its content: the schema of what PO writes in the base. Bumped by a lot that
/// changes the shape of a node this backend writes. 2: the labels that a base holds in
/// small numbers share one (`etiquettes.rs`). 3: a conversation leads to its events
/// (`chat/evenements.rs`).
pub const SCHEMA_PO: &str = "schema = 3\n";

/// Flush the directory entry of `dir` (a rename is durable only once its
/// directory is).
fn sync_dir(dir: &Path) -> std::io::Result<()> {
    std::fs::File::open(dir)?.sync_all()
}

/// Write the PO base marker ([`MARQUEUR_PO`]) atomically: a temporary file,
/// fsynced, renamed into place, then the directory fsynced. The migration calls
/// it only AFTER the copy was read back and verified; a base without a valid
/// marker is never served (an interrupted copy leaves `substrate.meta` without
/// the marker, and the direct open refuses it).
pub fn write_base_marker(dest: &Path) -> Result<()> {
    use std::io::Write;
    let tmp = dest.join(format!("{MARQUEUR_PO}.tmp"));
    {
        let mut f = std::fs::File::create(&tmp)
            .with_context(|| format!("création du marqueur temporaire dans {}", dest.display()))?;
        f.write_all(SCHEMA_PO.as_bytes()).with_context(|| {
            format!("écriture du marqueur {MARQUEUR_PO} dans {}", dest.display())
        })?;
        f.sync_all()
            .with_context(|| format!("synchronisation du marqueur {MARQUEUR_PO}"))?;
    }
    std::fs::rename(&tmp, dest.join(MARQUEUR_PO)).with_context(|| {
        format!(
            "renommage du marqueur {MARQUEUR_PO} dans {}",
            dest.display()
        )
    })?;
    sync_dir(dest).with_context(|| format!("synchronisation de {}", dest.display()))?;
    Ok(())
}

/// Whether `dest` carries a valid PO base marker: present AND with the expected
/// content. An empty, truncated or foreign marker is NOT a PO base — a crash
/// between the rename and the directory sync (or a hand-made file) must not
/// make PO serve a base it never verified.
pub fn base_marker_valid(dest: &Path) -> bool {
    std::fs::read_to_string(dest.join(MARQUEUR_PO))
        .map(|s| s == SCHEMA_PO)
        .unwrap_or(false)
}

/// Whether opening may create the base.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Creation {
    /// The directory must already hold a base (`substrate.meta`).
    Interdite,
    /// An absent or empty directory becomes a new base.
    Permise,
}

/// What opening found and repaired. Nothing here is fatal; everything here is
/// logged by the factory and readable by the caller.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RapportOuverture {
    /// `Project`, `McpServer` and `McpTool` nodes of a creation that never reached
    /// its commit point (the draft marker still there, or nothing on the node):
    /// deleted, whatever they held (`project.rs`, "Atomicity").
    pub brouillons_supprimes: usize,
    /// Deletions that had started and not finished (a `Workspace`, an `Environment`,
    /// a `Persona`, a `FeatureGraph`, a `Plan`, a `Commit`, a `Release`, a milestone, a
    /// `ChatSession`, a `ProtocolRun` or a `File` carrying the `_suppression` marker, `workspace.rs`,
    /// `release.rs`, `persona.rs`, `featuregraph.rs`, `liens.rs`, `chat.rs`,
    /// `protocolrun.rs`, `code/nettoyage.rs`): finished at open, the node and what it held. So are the
    /// transitive co-changes of a project whose computation was cut (`code/changements.rs`).
    pub suppressions_achevees: usize,
    /// Projects whose path trio (`root_path`, `declared_path`,
    /// `canonical_path`) was torn by an interrupted update: recomputed from
    /// `root_path`, which is written last.
    pub chemins_repares: usize,
    /// Updates cut after their update marker (`_maj`), of a `ProtocolRun`, of the nodes
    /// of `analytics.rs`, of a `Persona` or of a symbol: finished from the marker (`protocolrun.rs`,
    /// "Atomicity"). So are a link that has properties (`trace.rs`) and the co-changes of a project
    /// (`code/changements.rs`).
    pub mises_a_jour_achevees: usize,
    /// `Project` nodes this backend cannot address (no readable `id`/`name`/
    /// `slug`/`created_at`, or an id or slug already taken): left untouched,
    /// ignored, named here.
    pub en_quarantaine: Vec<String>,
    /// Steps that no task holds any more. Nothing lists them, on Neo4j either: they stay in the base,
    /// and no other step can take their id.
    pub etapes_sans_tache: Vec<String>,
    /// Plans whose `unlink_plan_from_project` was interrupted after its marker:
    /// finished at open (`constraint.rs`).
    pub deliaisons_achevees: usize,
    /// Files whose symbols were being written: their hash is emptied, so that the next sync reads them
    /// again (`code/symboles.rs`).
    pub fichiers_a_relire: usize,
    /// Search documents (`search.rs`) whose searchable text disagreed with their
    /// document (an update cut between the two writes): recomputed from the document.
    pub recherches_reparees: usize,
}

impl RapportOuverture {
    /// Nothing was repaired nor set aside. Steps without a task are neither.
    pub fn est_net(&self) -> bool {
        Self {
            etapes_sans_tache: Vec::new(),
            ..self.clone()
        } == Self::default()
    }

    fn reunir(&mut self, autre: &Self) {
        self.brouillons_supprimes += autre.brouillons_supprimes;
        self.suppressions_achevees += autre.suppressions_achevees;
        self.chemins_repares += autre.chemins_repares;
        self.mises_a_jour_achevees += autre.mises_a_jour_achevees;
        self.en_quarantaine.extend_from_slice(&autre.en_quarantaine);
        self.etapes_sans_tache
            .extend_from_slice(&autre.etapes_sans_tache);
        self.deliaisons_achevees += autre.deliaisons_achevees;
        self.fichiers_a_relire += autre.fichiers_a_relire;
        self.recherches_reparees += autre.recherches_reparees;
    }
}

/// The graph store on obrain.
pub struct ObrainGraphStore {
    interne: Arc<Interne>,
}

/// The two states that make EVERY operation of this store refuse, named the same way
/// wherever they are read: a closed base, and a base whose last durability step failed.
///
/// Free function on purpose: `garde` reads them before a lock is awaited (short path),
/// and a snapshot read reads them AGAIN under the writer lock, where a failure that
/// happened during the wait is already published. One wording, so a caller cannot tell
/// "refused before" from "refused after" — both mean the same thing.
fn ferme_ou_indetermine(interne: &Interne) -> Result<()> {
    if interne.ferme.load(Ordering::Acquire) {
        bail!(
            "la base obrain {} est fermée : l'opération est refusée",
            interne.chemin.display()
        );
    }
    if interne.indetermine.load(Ordering::Acquire) {
        let ou = interne.chemin.display();
        return Err(anyhow::Error::new(Unavailable::Stopped).context(format!(
            "la base obrain {ou} est dans un état indéterminé (échec de durabilité) : redémarrer"
        )));
    }
    Ok(())
}

/// The indexes, to read them.
fn lire_l_etat(interne: &Interne) -> Result<std::sync::RwLockReadGuard<'_, Etat>> {
    let etat = interne.etat.read();
    etat.map_err(|_| anyhow!("verrou de l'état obrain empoisonné"))
}

/// Who writes next: the first who asked. The lock of a system lets the thread that has just let it go
/// take it again. While a repository was read, which writes without a pause, the others waited for half
/// a minute, and with them the reads that wait for a write of the code to end.
#[derive(Default)]
struct Tours {
    pris: AtomicU64,
    appele: Mutex<u64>,
    suivant: Condvar,
}

struct Tour<'a>(&'a Tours);

impl Tours {
    fn attendre(&self) -> Tour<'_> {
        let mien = self.pris.fetch_add(1, Ordering::Relaxed);
        let appele = self.appele.lock().unwrap_or_else(PoisonError::into_inner);
        let pas_encore = |appele: &mut u64| *appele != mien;
        drop((self.suivant.wait_while(appele, pas_encore)).unwrap_or_else(PoisonError::into_inner));
        Tour(self)
    }
}

impl Drop for Tour<'_> {
    fn drop(&mut self) {
        *(self.0.appele.lock()).unwrap_or_else(PoisonError::into_inner) += 1;
        self.0.suivant.notify_all();
    }
}

/// The writer: nobody else changes the base while it is held. The next one is called once the lock is free.
struct Ecrivain<'a> {
    _verrou: MutexGuard<'a, ()>,
    _tour: Tour<'a>,
}

impl Interne {
    fn a_son_tour(&self) -> Result<Ecrivain<'_>> {
        let tour = self.tours.attendre();
        let verrou = self.ecrivain.lock();
        Ok(Ecrivain {
            _verrou: verrou.map_err(|_| anyhow!("verrou d'écriture obrain empoisonné"))?,
            _tour: tour,
        })
    }
}

struct Interne {
    db: ObrainDB,
    chemin: PathBuf,
    /// Serializes the writers, from validation to the end of the fsync. Taken by
    /// [`Interne::a_son_tour`] alone.
    ecrivain: Mutex<()>,
    tours: Tours,
    /// The `Uuid → NodeId` indexes. Never held across disk or fsync.
    etat: RwLock<Etat>,
    ferme: AtomicBool,
    /// The last durability step failed: what is on disk is unknown.
    indetermine: AtomicBool,
    disque: disque::Disque,
    /// How many writes of the code graph have started or ended: odd while one is under way
    /// ([`ObrainGraphStore::lire_le_graphe`]).
    version_du_code: AtomicU64,
    /// Those of [`code::IndexCode`], for the writes to note the names in.
    noms: Arc<code::Noms>,
    ecritures: AtomicU64,
    /// Bytes of property values written since the last full flush
    /// ([`FLUSH_COMPLET_APRES_OCTETS`]).
    octets_depuis_flush: AtomicU64,
    /// Full flushes run by the write path (periodic, by bytes, or for a value the
    /// WAL does not recover). Not the one of `close`.
    flushs_complets: AtomicU64,
    durabilite: Durabilite,
    /// What is searched, read when it is needed.
    recherche: search::Recherche,
    rapport: RapportOuverture,
    /// The same, with what reading what is searched found.
    rapport_entier: OnceLock<RapportOuverture>,
    /// A test hook: the point where the next write stops (`mesure.rs`).
    #[cfg(any(test, feature = "mock-store"))]
    interruption: Mutex<Option<Interruption>>,
    /// Pause the next durability step after the engine write, before publication.
    #[cfg(test)]
    pause_durabilite: Mutex<
        Option<(
            tokio::sync::oneshot::Sender<()>,
            std::sync::mpsc::Receiver<()>,
        )>,
    >,
    /// Signalled when a scoped read has STARTED (before it asks for the writer lock):
    /// the observation point that lets a test wait for the read's start, not for a delay.
    #[cfg(test)]
    debut_lecture_scopee: Mutex<Option<std::sync::mpsc::Sender<()>>>,
    /// Signals that a snapshot read is past `garde` and about to take the writer
    /// lock: the test then KNOWS the reader is engaged, without a timeout.
    #[cfg(test)]
    debut_attente_ecrivain: Mutex<Option<std::sync::mpsc::Sender<()>>>,
    /// The directory itself, when the base is a throwaway one
    /// ([`ObrainGraphStore::open_temporary`]). Declared LAST: fields drop in
    /// order, so the base is closed before its directory is removed.
    _jetable: Option<tempfile::TempDir>,
}

/// In-memory indexes, rebuilt from the base at open.
#[derive(Default)]
struct Etat {
    projets: project::IndexProjets,
    plans: plan::IndexPlans,
    protocoles: protocol::IndexProtocoles,
    runs: protocolrun::IndexRuns,

    contraintes: constraint::IndexContraintes,
    taches: task::IndexTaches,
    auth: auth::IndexAuth,
    releases: release::IndexReleases,
    espaces: workspace::IndexEspaces,
    notes: note::IndexNotes,
    chat: chat::IndexChat,
    decisions: decision::IndexDecisions,
    federation: federation::IndexFederation,
    commits: commit::IndexCommits,

    surveillance: trigger::IndexSurveillance,
    executions: planrun::IndexExecutions,

    graphes: featuregraph::IndexGraphes,
    documents: document::IndexDocuments,
    personas: persona::IndexPersonas,
    skills: skill::IndexSkills,
    partage: sharing::IndexPartage,

    code: code::IndexCode,

    analyse: analytics::IndexAnalyse,
    agents: agent::IndexAgents,
    ombres: shadow::IndexOmbres,

    epistemique: epistemique::IndexEpistemique,

    liens: liens::IndexLiens,
    conversations: conversations::IndexConversations,
    trajectoires: trajectoire::IndexTrajectoires,
}

/// How many times a read of the code graph starts again before it waits for the writers.
const ESSAIS_SANS_VERROU: usize = 3;

/// A write of the code graph, from its first change to its durability.
struct EcritureDuCode<'a>(&'a AtomicU64);

impl<'a> EcritureDuCode<'a> {
    fn commencer(version: &'a AtomicU64) -> Self {
        version.fetch_add(1, Ordering::SeqCst);
        Self(version)
    }
}

impl Drop for EcritureDuCode<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

/// How much of a long write its next section takes, so that nobody waits for it: what the last one took
/// says it. The same thousand links take 50 ms or two seconds, as what they link is in memory or not.
struct Allure {
    section: usize,
    au_plus: usize,
}

impl Allure {
    /// How long a section should hold the others.
    const VOULU: Duration = Duration::from_millis(100);

    fn au_plus(au_plus: usize) -> Self {
        Self {
            section: au_plus.min(64),
            au_plus,
        }
    }

    /// A section of `faits` held the others that long: the next one is twice as much at most, and four
    /// times less.
    fn apres(&mut self, faits: usize, tenu: Duration) {
        let voulu = Self::VOULU.as_secs_f64() / tenu.as_secs_f64().max(1e-6);
        let section = (faits as f64 * voulu.clamp(0.25, 2.0)) as usize;
        self.section = section.clamp(1, self.au_plus);
    }
}

/// What a write closure is given: the engine, the indexes, and the durability
/// step.
struct Ecriture<'a> {
    db: &'a ObrainDB,
    interne: &'a Interne,
    rendu_durable: bool,
    /// A value that the engine did not take, or whose full flush failed when the WAL does not recover it:
    /// [`Ecriture::rendre_durable`] returns it, so the write is not acknowledged.
    echec_d_une_pose: Option<String>,
    /// How many engine writes of this closure have been made (the test hook
    /// `Interruption::AvantEtape` counts them).
    #[cfg_attr(not(any(test, feature = "mock-store")), allow(dead_code))]
    etapes: usize,
}

impl Ecriture<'_> {
    fn index(&self) -> Result<RwLockReadGuard<'_, Etat>> {
        self.interne
            .etat
            .read()
            .map_err(|_| anyhow!("verrou de l'état obrain empoisonné"))
    }

    /// Write-lock the indexes. Hold the guard for in-memory work only.
    fn index_mut(&self) -> Result<RwLockWriteGuard<'_, Etat>> {
        self.interne
            .etat
            .write()
            .map_err(|_| anyhow!("verrou de l'état obrain empoisonné"))
    }

    /// A test hook, compiled for test builds only: stop here if the test armed
    /// this point. Nothing is durable, nothing is published — what a crash at
    /// this instant leaves is what the engine has written so far.
    #[cfg(any(test, feature = "mock-store"))]
    fn point(&mut self, point: Interruption) -> Result<()> {
        let mut arme = self
            .interne
            .interruption
            .lock()
            .map_err(|_| anyhow!("verrou du point d'interruption empoisonné"))?;
        if *arme == Some(point) {
            *arme = None;
            bail!("interruption injectée par le test : {point:?}");
        }
        Ok(())
    }

    /// Between two writes: a closure whose last value was refused stops here, before its commit point, and
    /// opening repairs what it leaves as it does after a stop.
    ///
    /// A test hook at each `etape()` call: a crash simulation at the k-th call. Where that
    /// is relative to the write depends on the call site: `note.rs` calls it BEFORE each
    /// write (the k-th write not yet made), `workspace.rs` and `release.rs` AFTER each
    /// delete. The variant name keeps the note convention. Nothing in production.
    fn etape(&mut self) -> Result<()> {
        if let Some(echec) = &self.echec_d_une_pose {
            return Err(self.non_durable(echec));
        }
        #[cfg(any(test, feature = "mock-store"))]
        {
            self.etapes += 1;
            let n = self.etapes;
            self.point(Interruption::AvantEtape(n))?;
            let mut arme = self
                .interne
                .interruption
                .lock()
                .map_err(|_| anyhow!("verrou du point d'interruption empoisonné"))?;
            if let Some(Interruption::AvantEcriture(reste)) = &mut *arme {
                *reste -= 1;
                if *reste == 0 {
                    *arme = None;
                    bail!("interruption injectée par le test, avant une écriture");
                }
            }
        }
        Ok(())
    }

    /// Test hook: when `quoi` is armed (`Interruption::SuppressionEchouee`,
    /// `Interruption::SuppressionDAreteEchouee`), the next deletion of that kind answers
    /// "not deleted" without calling the engine. The engine does not produce that answer on
    /// a healthy base; this reaches the branches that handle it. Nothing in production.
    #[cfg(any(test, feature = "mock-store"))]
    fn refus_simule(&mut self, quoi: Interruption) -> bool {
        let Ok(mut arme) = self.interne.interruption.lock() else {
            return false;
        };
        if *arme == Some(quoi) {
            *arme = None;
            true
        } else {
            false
        }
    }

    /// `Interruption::SuppressionEchouee` armed: the next node deletion is refused.
    #[cfg(any(test, feature = "mock-store"))]
    fn suppression_de_noeud_refusee(&mut self) -> bool {
        self.refus_simule(Interruption::SuppressionEchouee)
    }

    #[cfg(not(any(test, feature = "mock-store")))]
    fn suppression_de_noeud_refusee(&mut self) -> bool {
        false
    }

    /// `Interruption::ValeurRefusee` armed: whether it is this value that the engine is not given.
    #[cfg(any(test, feature = "mock-store"))]
    fn valeur_refusee(&mut self) -> bool {
        let Ok(mut arme) = self.interne.interruption.lock() else {
            return false;
        };
        let Some(Interruption::ValeurRefusee(reste)) = &mut *arme else {
            return false;
        };
        *reste -= 1;
        let refusee = *reste == 0;
        if refusee {
            *arme = None;
        }
        refusee
    }

    #[cfg(not(any(test, feature = "mock-store")))]
    fn valeur_refusee(&mut self) -> bool {
        false
    }

    /// `Interruption::SuppressionDAreteEchouee` armed: the next edge deletion is refused.
    #[cfg(any(test, feature = "mock-store"))]
    fn suppression_d_arete_refusee(&mut self) -> bool {
        self.refus_simule(Interruption::SuppressionDAreteEchouee)
    }

    #[cfg(not(any(test, feature = "mock-store")))]
    fn suppression_d_arete_refusee(&mut self) -> bool {
        false
    }

    /// A failure AFTER the engine was written to (decoding what was just written)
    /// leaves the base and the index disagreeing: the store is indeterminate
    /// until a restart rebuilds the index from the base.
    fn apres_ecriture<T>(&self, resultat: Result<T>) -> Result<T> {
        resultat.map_err(|e| {
            self.interne.indetermine.store(true, Ordering::Release);
            e.context(format!(
                "base obrain {} : écriture appliquée mais non relisible ; l'index et la base \
                 divergent. Tout est refusé jusqu'au redémarrage, qui reconstruit l'index",
                self.interne.chemin.display()
            ))
        })
    }

    /// Refuse, writing nothing, when one of these nodes is held by the index and
    /// absent from the engine: the index and the base disagree.
    fn verifier_vivants(&self, noeuds: &[obrain_common::types::NodeId], quoi: &str) -> Result<()> {
        if let Some(absent) = noeuds.iter().find(|n| self.db.get_node(**n).is_none()) {
            bail!(
                "{quoi} : le nœud {absent:?} est indexé mais absent de la base (index et base \
                 divergent) ; rien n'a été supprimé"
            );
        }
        Ok(())
    }

    /// Delete these nodes, in this order, so that an `Err` keeps its meaning:
    /// - every node must be live in the engine BEFORE the first deletion; one that
    ///   the index holds and the engine does not have is refused with NOTHING
    ///   written (the index and the base disagree; deleting the others first would
    ///   leave the index serving them);
    /// - an engine refusal after a first deletion leaves the base written and the
    ///   index stale: the store becomes indeterminate ([`Self::apres_ecriture`]).
    ///
    /// Each deletion is one step of [`Self::etape`] (the test hook).
    fn supprimer_noeuds(
        &mut self,
        noeuds: &[obrain_common::types::NodeId],
        quoi: &str,
    ) -> Result<()> {
        self.verifier_vivants(noeuds, quoi)?;
        for (k, noeud) in noeuds.iter().enumerate() {
            if !self.db.delete_node(*noeud) {
                let e = anyhow!("{quoi} : obrain a refusé la suppression du nœud {noeud:?}");
                return if k == 0 {
                    Err(e)
                } else {
                    self.apres_ecriture(Err(e))
                };
            }
            self.etape()?;
        }
        Ok(())
    }

    /// THE point where a write closure sets a node property. Never call
    /// `set_node_property` directly in a closure (the source scan of this
    /// module's tests refuses it): this is where a value obrain's WAL does not
    /// recover ([`hors_du_wal`]) is made durable by a full flush at once, and
    /// where the bytes for [`FLUSH_COMPLET_APRES_OCTETS`] are counted.
    /// And each value is read back from the files: the engine does not say what they refuse
    /// (`refus_muets.rs`). A refused value is a stop: no value is set after it, so that what is on disk is what
    /// a kill at that instant leaves, which opening repairs.
    fn poser(&mut self, noeud: NodeId, cle: &str, valeur: Value) {
        if self.echec_d_une_pose.is_some() {
            return;
        }
        let (octets, hors) = (borne_encodee(&valeur), hors_du_wal(&valeur));
        if let (code::NOM, Value::String(nom)) = (cle, &valeur) {
            self.interne.noms.noter(self.db, noeud, nom);
        }
        if !self.valeur_refusee() {
            self.db.set_node_property(noeud, cle, valeur.clone());
        }
        if !refus_muets::noeud_tient(self.db, noeud, cle, &valeur) {
            self.refuser_la_pose(format!("`{cle}` du nœud {noeud:?}"));
        }
        self.apres_pose(octets, hors);
    }

    /// [`Ecriture::poser`], or takes the property away when the value is [`Value::Null`].
    fn poser_ou_oter(&mut self, noeud: NodeId, cle: &str, valeur: Value) {
        match valeur {
            // Nothing is written after a value that was refused.
            Value::Null if self.echec_d_une_pose.is_some() => {}
            Value::Null => {
                self.db.remove_node_property(noeud, cle);
            }
            valeur => self.poser(noeud, cle, valeur),
        }
    }

    /// [`Ecriture::poser`] for an edge property.
    fn poser_arete(&mut self, arete: EdgeId, cle: &str, valeur: Value) {
        if self.echec_d_une_pose.is_some() {
            return;
        }
        let (octets, hors) = (borne_encodee(&valeur), hors_du_wal(&valeur));
        if !self.valeur_refusee() {
            self.db.set_edge_property(arete, cle, valeur.clone());
        }
        if !refus_muets::arete_tient(self.db, arete, cle, &valeur) {
            self.refuser_la_pose(format!("`{cle}` de l'arête {arete:?}"));
        }
        self.apres_pose(octets, hors);
    }

    /// THE point where a write closure makes an edge with its properties, written in this order: the engine
    /// does no more in one call, and says nothing of what its files refuse.
    fn creer_arete<C: AsRef<str>>(
        &mut self,
        de: NodeId,
        vers: NodeId,
        relation: &str,
        proprietes: impl IntoIterator<Item = (C, Value)>,
    ) -> EdgeId {
        let arete = self.db.create_edge(de, vers, relation);
        for (cle, valeur) in proprietes {
            self.poser_arete(arete, cle.as_ref(), valeur);
        }
        arete
    }

    fn refuser_la_pose(&mut self, quoi: String) {
        self.interne.indetermine.store(true, Ordering::Release);
        self.echec_d_une_pose.get_or_insert(format!(
            "obrain ne garde {quoi} qu'en mémoire, ses fichiers l'ont refusé"
        ));
    }

    fn apres_pose(&mut self, octets: usize, hors_du_wal: bool) {
        self.interne
            .octets_depuis_flush
            .fetch_add(octets as u64, Ordering::Relaxed);
        if !hors_du_wal || self.echec_d_une_pose.is_some() {
            return;
        }
        let resultat = match self.interne.durabilite {
            Durabilite::Wal => self.flush_complet(),
            #[cfg(any(test, feature = "mock-store"))]
            Durabilite::Complet | Durabilite::LenteAPourTest(_) => self.flush_complet(),
            #[cfg(any(test, feature = "mock-store"))]
            Durabilite::Aucune => Ok(()),
            #[cfg(any(test, feature = "mock-store"))]
            Durabilite::EchoueAPourTest => Err(obrain_common::utils::error::Error::Internal(
                "échec injecté par le test".into(),
            )),
        };
        if let Err(e) = resultat {
            // The store is indeterminate from now on; the closure stops at its next step
            // (it has no rollback), or `rendre_durable` refuses to acknowledge.
            self.interne.indetermine.store(true, Ordering::Release);
            self.echec_d_une_pose = Some(format!(
                "flush complet d'une valeur hors du WAL d'obrain : {e}"
            ));
        }
    }

    /// `commit_wal`, counted, and the byte counter reset.
    fn flush_complet(&self) -> obrain_common::utils::error::Result<()> {
        self.db.commit_wal()?;
        self.interne.octets_depuis_flush.store(0, Ordering::Relaxed);
        self.interne.flushs_complets.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Make what was written durable. Call it BEFORE publishing the write to
    /// readers when the write is a creation; [`ObrainGraphStore::ecrire`] calls
    /// it itself if the closure did not.
    fn rendre_durable(&mut self) -> Result<()> {
        #[cfg(test)]
        {
            // Take the hook in its own statement: the lock must not be held while
            // the writer waits for the test to release it.
            let pause = self.interne.pause_durabilite.lock().unwrap().take();
            if let Some((arrivee, reprise)) = pause {
                let _ = arrivee.send(());
                // A dropped sender also releases the writer if the test fails.
                let _ = reprise.recv();
            }
        }
        self.rendu_durable = true;
        let n = self.interne.ecritures.fetch_add(1, Ordering::Relaxed) + 1;
        let resultat = match self.interne.durabilite {
            _ if self.echec_d_une_pose.is_some() => {
                Err(obrain_common::utils::error::Error::Internal(
                    self.echec_d_une_pose.clone().unwrap_or_default(),
                ))
            }
            Durabilite::Wal => {
                let wal = self.db.flush_wal();
                let octets = self.interne.octets_depuis_flush.load(Ordering::Relaxed);
                match wal {
                    Ok(())
                        if n.is_multiple_of(FLUSH_COMPLET_TOUS_LES)
                            || octets >= FLUSH_COMPLET_APRES_OCTETS =>
                    {
                        self.flush_complet()
                    }
                    autre => autre,
                }
            }
            #[cfg(any(test, feature = "mock-store"))]
            Durabilite::Complet => self.flush_complet(),
            #[cfg(any(test, feature = "mock-store"))]
            Durabilite::Aucune => Ok(()),
            #[cfg(any(test, feature = "mock-store"))]
            Durabilite::LenteAPourTest(ms) => {
                std::thread::sleep(std::time::Duration::from_millis(ms));
                self.db.flush_wal()
            }
            #[cfg(any(test, feature = "mock-store"))]
            Durabilite::EchoueAPourTest => Err(obrain_common::utils::error::Error::Internal(
                "échec injecté par le test".into(),
            )),
        };
        resultat.map_err(|e| self.non_durable(e))
    }

    fn non_durable(&self, cause: impl std::fmt::Display) -> anyhow::Error {
        self.interne.indetermine.store(true, Ordering::Release);
        anyhow::Error::new(Unavailable::Stopped).context(format!(
            "base obrain {} : la durabilité de la dernière écriture n'est pas assurée ({cause}). \
             L'écriture est appliquée en mémoire ; l'état sur disque est INDÉTERMINÉ. \
             Toute écriture et toute lecture sont refusées jusqu'au redémarrage, qui rejoue \
             le journal",
            self.interne.chemin.display()
        ))
    }
}

/// Longer than this, a lock that somebody holds is told in the journal: everybody else waited.
const TROP_LONGTEMPS: Duration = Duration::from_millis(500);

/// The method that wrote a closure, from the name of the type: `create_note` for
/// `…::<impl NoteStore for ObrainGraphStore>::create_note<'_>::{{closure}}::{{closure}}`.
fn methode_de(nom: &'static str) -> &'static str {
    let methode = nom.split("::{{closure}}").next().unwrap_or(nom);
    let mut profondeur = 0_i32;
    let mut fin = methode.len();
    for (i, c) in methode.char_indices().rev() {
        match c {
            '>' => profondeur += 1,
            '<' => {
                profondeur -= 1;
                // Its own generics, and not those of what it is a method of.
                if profondeur == 0 && !methode[..i].ends_with("::") {
                    fin = i;
                }
            }
            ':' if profondeur == 0 => return &methode[i + 1..fin],
            _ => {}
        }
    }
    &methode[..fin]
}

/// A lock that is held, by whom, and since when.
struct Tenu {
    verrou: &'static str,
    par: &'static str,
    attendu: Duration,
    depuis: Instant,
}

impl Tenu {
    /// `F` is the closure that runs under the lock: its name tells the method that wrote it.
    fn par<F>(verrou: &'static str, attendu: Duration) -> Self {
        Self {
            verrou,
            par: methode_de(std::any::type_name::<F>()),
            attendu,
            depuis: Instant::now(),
        }
    }
}

impl Drop for Tenu {
    fn drop(&mut self) {
        let tenu = self.depuis.elapsed();
        if tenu >= TROP_LONGTEMPS {
            let (verrou, par, attendu) = (self.verrou, self.par, self.attendu);
            tracing::warn!(
                verrou,
                par,
                ?tenu,
                ?attendu,
                "the obrain base was held for long"
            );
        }
    }
}

/// How long each part of the opening took: the journal says it.
struct Durees {
    dernier: Instant,
    parts: Vec<(&'static str, Duration)>,
}

impl Durees {
    fn apres(&mut self, part: &'static str) {
        self.parts.push((part, self.dernier.elapsed()));
        self.dernier = Instant::now();
    }

    fn dire(mut self, chemin: &Path) {
        let total: Duration = self.parts.iter().map(|(_, duree)| *duree).sum();
        self.parts
            .retain(|(_, duree)| *duree >= Duration::from_millis(1));
        let parts = &self.parts;
        tracing::info!(chemin = %chemin.display(), ?total, ?parts, "the obrain base is open");
    }
}

/// What the change of a date writes, for [`Ecriture::poser_ou_oter`]: nothing when the date is left as it is.
fn date_changee(cle: &'static str, date: DateChange) -> Option<(&'static str, Value)> {
    let nouvelle = date.new_date().map(|date| Value::from(date.to_rfc3339()));
    (!date.is_left()).then(|| (cle, nouvelle.unwrap_or(Value::Null)))
}

impl ObrainGraphStore {
    /// Open the obrain base at `chemin` and rebuild the indexes from what it
    /// holds. Synchronous: call it from the blocking pool.
    ///
    /// Guards, because opening is "open or create" in obrain and a typo would
    /// otherwise become a new empty base that PO then serves:
    /// - the path must be ABSOLUTE;
    /// - a directory that holds files but no `substrate.meta` is refused (the
    ///   engine would write its own files into it, over what is there);
    /// - an obrain base that is not PO's (no [`MARQUEUR_PO`]) is refused;
    /// - an absent or empty directory is a new base only with
    ///   [`Creation::Permise`]: a base is created on purpose, never by accident.
    ///
    /// Fails if the base is already open for writing — by this process or by
    /// another one. That refusal is obrain's, and it is what makes PO the
    /// single writer.
    pub fn open(chemin: impl AsRef<Path>, creation: Creation) -> Result<Self> {
        let chemin = chemin.as_ref().to_path_buf();
        let creer = Self::garde_fou_d_ouverture(&chemin, creation)?;
        Self::ouvrir(chemin, Durabilite::Wal, creer, None)
    }

    /// The base a disposable migration copied into `dir`, opened with the same
    /// guards as [`Self::open`] (it must be a PO base). The directory is owned
    /// by the store and removed when the store is dropped.
    pub fn open_disposable(dir: tempfile::TempDir) -> Result<Self> {
        let chemin = dir.path().to_path_buf();
        let creer = Self::garde_fou_d_ouverture(&chemin, Creation::Interdite)?;
        Self::ouvrir(chemin, Durabilite::Wal, creer, Some(dir))
    }

    /// A base in a fresh temporary directory, removed when the store is
    /// dropped. For tests and conformance runs: nothing outlives the store.
    pub fn open_temporary() -> Result<Self> {
        let dir = tempfile::Builder::new()
            .prefix("po-obrain-")
            .tempdir()
            .context("création du répertoire temporaire de la base obrain")?;
        Self::ouvrir(dir.path().to_path_buf(), Durabilite::Wal, true, Some(dir))
    }

    /// `Ok(true)` when the directory holds no base and one may be created there.
    fn garde_fou_d_ouverture(chemin: &Path, creation: Creation) -> Result<bool> {
        if !chemin.is_absolute() {
            bail!(
                "chemin de base obrain relatif refusé : « {} » (il dépendrait du répertoire de \
                 lancement). Donner un chemin absolu dans `storage.obrain_path`",
                chemin.display()
            );
        }
        if chemin.join("substrate.meta").is_file() {
            if !base_marker_valid(chemin) {
                let dit = std::fs::read_to_string(chemin.join(MARQUEUR_PO));
                bail!(
                    "{} est une base obrain mais pas une base PO : le marqueur `{MARQUEUR_PO}` \
                     manque ou est invalide (attendu : « {} », lu : « {} »). Une base d'un autre \
                     outil ou d'une autre version de PO ne s'ouvre pas ici ; une base migrée le \
                     porte. Rien n'a été touché",
                    chemin.display(),
                    SCHEMA_PO.trim(),
                    dit.unwrap_or_default().trim()
                );
            }
            return Ok(false);
        }
        // `metadata` follows a link: a link to a directory is that directory.
        let existe = match std::fs::metadata(chemin) {
            Ok(m) if m.is_dir() => true,
            Ok(_) => bail!(
                "« {} » existe et n'est pas un répertoire : pas une base obrain",
                chemin.display()
            ),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(e) => {
                return Err(e).with_context(|| format!("lecture de {}", chemin.display()));
            }
        };
        if existe {
            let mut contenu = std::fs::read_dir(chemin)
                .with_context(|| format!("lecture du répertoire {}", chemin.display()))?;
            if let Some(premier) = contenu.next() {
                let premier = premier?.file_name();
                bail!(
                    "le répertoire {} n'est pas vide (il contient {:?}…) et n'a pas de \
                     `substrate.meta` : ce n'est pas une base obrain, et l'ouvrir écrirait les \
                     fichiers du moteur par-dessus. Rien n'a été touché",
                    chemin.display(),
                    premier
                );
            }
        }
        match creation {
            Creation::Permise => Ok(true),
            Creation::Interdite => bail!(
                "aucune base obrain dans {} ({}) et la création n'est pas demandée : une faute \
                 de frappe dans `storage.obrain_path` donnerait sinon une base vide, servie comme \
                 si de rien n'était. Pour CRÉER une base, poser `storage.obrain_create: true` \
                 (ou STORAGE_OBRAIN_CREATE=true)",
                chemin.display(),
                if existe {
                    "répertoire vide"
                } else {
                    "répertoire absent"
                }
            ),
        }
    }

    fn ouvrir(
        chemin: PathBuf,
        durabilite: Durabilite,
        creer: bool,
        jetable: Option<tempfile::TempDir>,
    ) -> Result<Self> {
        // `creer` comes from `garde_fou_d_ouverture`, run a moment ago on a
        // directory seen empty. An old base can land at `chemin` in between
        // (another process, a restore, a hand-made directory): `ObrainDB::open`
        // MIGRATES an older-format base in place (proven chain: open →
        // SubstrateFile::open → open_inner(Exclusive) → migrer_repertoire). PO
        // must never rewrite a base it did not create here. So re-run the guard
        // right before opening: a base that appeared is opened at the CURRENT
        // format only (an older one is refused, not migrated), and a non-empty
        // non-base directory is refused. This closes the create-vs-migrate race
        // to the guard→open instant.
        let creer = if creer {
            Self::garde_fou_d_ouverture(&chemin, Creation::Permise)?
        } else {
            false
        };
        let mut durees = Durees {
            dernier: Instant::now(),
            parts: Vec::new(),
        };
        let ouvrir_le_moteur = |creer: bool| {
            let db = if creer {
                ObrainDB::open(&chemin)
            } else {
                ObrainDB::open_existing_current_format(&chemin)
            };
            db.map_err(|e| anyhow!("ouverture de la base obrain {} : {e}", chemin.display()))
        };
        let mut db = ouvrir_le_moteur(creer)?;
        // Under the lock that opening took.
        let agrandie = refus_muets::ecrire_les_pages_prises(&chemin)
            .with_context(|| format!("pages de textes de la base obrain {}", chemin.display()))?;
        if agrandie {
            let ferme = db.close();
            ferme.map_err(|e| anyhow!("fermeture de la base obrain {} : {e}", chemin.display()))?;
            drop(db);
            db = ouvrir_le_moteur(false)?;
        }
        if creer {
            // The base is PO's from its first instant: the marker is written before
            // anything else, and a failure here is an open failure.
            write_base_marker(&chemin)?;
        }
        durees.apres("engine");
        let contexte = || {
            format!(
                "reconstruction des index de la base obrain {}",
                chemin.display()
            )
        };
        let mut inacheves = RapportOuverture::default();
        etiquettes::achever(&db, &mut inacheves);
        // Before the projects: what they were being given is written on them.
        code::changements::achever(&db, &mut inacheves);
        search::achever(&db, &mut inacheves);
        durees.apres("repairs");
        let (projets, mut rapport) =
            project::IndexProjets::reconstruire(&db).with_context(contexte)?;
        durees.apres("projects");
        rapport.reunir(&inacheves);
        rapport.suppressions_achevees +=
            liens::achever_les_suppressions(&db, liens::SUPPRIMES_AVEC_LEURS_LIENS)
                + plan::achever_les_suppressions(&db, &projets);
        constraint::achever_les_deliaisons(&db, &mut rapport);
        durees.apres("deletions");
        let (plans, brouillons, quarantaine) =
            plan::IndexPlans::reconstruire(&db, &projets).with_context(contexte)?;
        durees.apres("plans");
        rapport.brouillons_supprimes += brouillons;
        rapport.en_quarantaine.extend(quarantaine);
        let protocoles = protocol::IndexProtocoles::reconstruire(&db, &mut rapport);
        let runs = protocolrun::IndexRuns::reconstruire(&db, &protocoles, &mut rapport);
        durees.apres("protocols");

        let contraintes = constraint::IndexContraintes::reconstruire(&db, &plans, &mut rapport);
        durees.apres("constraints");
        let taches = task::IndexTaches::reconstruire(&db, &projets, &plans, &mut rapport)
            .with_context(contexte)?;
        durees.apres("tasks");
        let auth = auth::IndexAuth::reconstruire(&db, &mut rapport);
        durees.apres("auth");
        let (releases, rapport_releases) =
            release::IndexReleases::reconstruire(&db).with_context(contexte)?;
        durees.apres("releases");
        rapport.brouillons_supprimes += rapport_releases.brouillons_supprimes;
        rapport.suppressions_achevees += rapport_releases.suppressions_achevees;
        rapport
            .en_quarantaine
            .extend(rapport_releases.en_quarantaine);
        let espaces = workspace::IndexEspaces::reconstruire(&db, &projets, &mut rapport)
            .with_context(contexte)?;
        durees.apres("workspaces");
        let notes = note::IndexNotes::reconstruire(&db, &mut rapport).with_context(contexte)?;
        durees.apres("notes");
        conversations::achever_les_liens(&db, &mut rapport);
        let chat = chat::IndexChat::reconstruire(&db, &mut rapport).with_context(contexte)?;
        durees.apres("conversations");
        let decisions =
            decision::IndexDecisions::reconstruire(&db, &projets, &taches, &mut rapport)
                .with_context(contexte)?;
        durees.apres("decisions");
        // After the notes and the decisions: the members of a skill are among them.
        let skills = skill::IndexSkills::reconstruire(&db, (&notes, &decisions), &mut rapport)
            .with_context(contexte)?;
        durees.apres("skills");
        let partage =
            sharing::IndexPartage::reconstruire(&db, &mut rapport).with_context(contexte)?;
        durees.apres("sharing");
        let (federation, brouillons, quarantaine) = federation::IndexFederation::reconstruire(&db)
            .with_context(|| {
                format!(
                    "reconstruction des index fédération de la base obrain {}",
                    chemin.display()
                )
            })?;
        rapport.brouillons_supprimes += brouillons;
        rapport.en_quarantaine.extend(quarantaine);
        let code = code::IndexCode::reconstruire(&db, &projets, &mut rapport);
        durees.apres("code");
        let commits =
            commit::IndexCommits::reconstruire(&db, &mut rapport).with_context(contexte)?;
        durees.apres("commits");

        let surveillance = trigger::IndexSurveillance::reconstruire(&db, &mut rapport);
        let analyse = analytics::IndexAnalyse::reconstruire(&db, &mut rapport);
        let agents = agent::IndexAgents::reconstruire(&db, &mut rapport);
        let ombres = shadow::IndexOmbres::reconstruire(&db, &mut rapport);
        let executions = planrun::IndexExecutions::reconstruire(&db, &plans, &mut rapport)
            .with_context(contexte)?;
        durees.apres("analytics, runs");

        let graphes = featuregraph::IndexGraphes::reconstruire(&db, &mut rapport);
        let documents = document::IndexDocuments::reconstruire(&db, &mut rapport);
        let trajectoires = trajectoire::IndexTrajectoires::reconstruire(&db, &mut rapport);
        let personas = persona::IndexPersonas::reconstruire(&db, &mut rapport);
        durees.apres("graphs, documents, personas");

        let mut etat = Etat {
            projets,
            plans,
            protocoles,
            runs,

            contraintes,
            taches,
            auth,
            releases,
            espaces,
            notes,
            chat,
            decisions,
            federation,
            commits,

            surveillance,
            executions,

            graphes,
            documents,
            personas,
            skills,
            partage,

            code,

            analyse,
            agents,
            ombres,

            epistemique: epistemique::IndexEpistemique::default(),

            liens: liens::IndexLiens::default(),
            conversations: conversations::IndexConversations::default(),
            trajectoires,
        };
        // Last: its edges reach sessions, personas, projects, workspaces and runs, and are
        // resolved against the indexes above. So do those of the releases and milestones,
        // against the tasks, the plans and the commits, those of the sessions, against the
        // tasks, the plans and the runs, and those of the notes, against every domain.
        note::ancres::resoudre(&db, &mut etat, &mut rapport);
        durees.apres("links of the notes");
        etat.epistemique = epistemique::IndexEpistemique::reconstruire(&db, &etat, &mut rapport);
        durees.apres("epistemic");
        etat.liens = liens::IndexLiens::reconstruire(&db, &etat);
        durees.apres("links");
        let aretes = std::mem::take(&mut etat.chat.aretes);
        etat.conversations = conversations::IndexConversations::reconstruire(&db, &etat, aretes);
        durees.apres("links of the conversations");
        durees.dire(&chemin);
        let store = Self {
            interne: Arc::new(Interne {
                db,
                chemin,
                ecrivain: Mutex::new(()),
                tours: Tours::default(),
                noms: etat.code.noms.clone(),
                etat: RwLock::new(etat),
                ferme: AtomicBool::new(false),
                indetermine: AtomicBool::new(false),
                disque: disque::Disque::default(),
                version_du_code: AtomicU64::new(0),
                ecritures: AtomicU64::new(0),
                octets_depuis_flush: AtomicU64::new(0),
                flushs_complets: AtomicU64::new(0),
                durabilite,
                recherche: search::Recherche::default(),
                rapport,
                rapport_entier: OnceLock::new(),
                #[cfg(any(test, feature = "mock-store"))]
                interruption: Mutex::new(None),
                #[cfg(test)]
                pause_durabilite: Mutex::new(None),
                #[cfg(test)]
                debut_lecture_scopee: Mutex::new(None),
                #[cfg(test)]
                debut_attente_ecrivain: Mutex::new(None),
                _jetable: jetable,
            }),
        };
        // What opening repaired is made durable before anything else runs.
        if store.interne.rapport != RapportOuverture::default() {
            store
                .interne
                .db
                .flush_wal()
                .map_err(|e| anyhow!("réparations d'ouverture non rendues durables : {e}"))?;
        }
        Ok(store)
    }

    /// The directory of the base.
    pub fn chemin(&self) -> &Path {
        &self.interne.chemin
    }

    /// The engine under this store, for the way back to Neo4j (`storage::migrator`), which reads all that
    /// it holds.
    pub(crate) fn moteur(&self) -> &ObrainDB {
        &self.interne.db
    }

    /// What opening found and repaired, but for what is searched.
    pub fn rapport_sans_la_recherche(&self) -> &RapportOuverture {
        &self.interne.rapport
    }

    /// What opening found and repaired, and what reading all that is searched did: this reads it if nobody has.
    pub fn rapport_d_ouverture(&self) -> &RapportOuverture {
        self.interne.rapport_entier.get_or_init(|| {
            let mut entier = self.interne.rapport.clone();
            match self.interne.toute_la_recherche() {
                Ok(lus) => lus.iter().for_each(|lu| entier.reunir(&lu.rapport)),
                Err(e) => entier.en_quarantaine.push(format!("recherche : {e:#}")),
            }
            entier
        })
    }

    /// How many fsyncs the WAL has really run (obrain's oracle `wal_fsyncs`): between
    /// two acknowledged writes of the single writer it must have grown. (The other
    /// oracle, `wal_octets_durables`, is only published by the commit path of a
    /// session, not by an explicit `fsync_wal`: it reads 0 here whatever happens.)
    #[doc(hidden)]
    pub fn fsyncs_du_wal(&self) -> Option<u64> {
        self.interne.db.wal_fsyncs()
    }

    /// Flush and close the base. Dropping the store does the same but can only
    /// log a failure; call this where the failure must be seen. Once closed,
    /// EVERY operation on this store refuses, and the directory can be opened
    /// again.
    pub async fn close(&self) -> Result<()> {
        let interne = self.interne.clone();
        tokio::task::spawn_blocking(move || {
            let _lectures = interne.recherche.arreter();
            // The writers drain first: nothing is half-way when we flush.
            let _ecrivain = interne.a_son_tour()?;
            if interne.ferme.swap(true, Ordering::AcqRel) {
                return Ok(());
            }
            search::oublier_les_index(&interne.db);
            interne
                .db
                .close()
                .map_err(|e| anyhow!("fermeture de la base obrain : {e}"))
        })
        .await
        .context("tâche bloquante obrain interrompue")?
    }

    fn garde(&self) -> Result<()> {
        ferme_ou_indetermine(&self.interne)
    }

    /// Run a read, inline, under the read lock of the indexes.
    fn lire<R, F: FnOnce(&ObrainDB, &Etat) -> Result<R>>(&self, f: F) -> Result<R> {
        self.garde()?;
        let etat = self
            .interne
            .etat
            .read()
            .map_err(|_| anyhow!("verrou de l'état obrain empoisonné"))?;
        let _tenu = Tenu::par::<F>("indexes", Duration::ZERO);
        f(&self.interne.db, &etat)
    }

    /// Run a read as ONE snapshot: on the blocking pool, under the writer lock, then the
    /// read lock of the indexes. [`Self::lire`] holds only the index lock, and a writer
    /// changes the base before it takes that lock to publish: a long read under `lire`
    /// could see half of a write. Here no write can start or be under way (PO is the one
    /// writer of the base, and every write runs under this lock), so every read of the
    /// closure sees the same base. It waits for the write under way, and holds the next.
    ///
    /// [`Self::garde`] runs FIRST, as a short-path refusal, and the same two states are
    /// read AGAIN under the writer lock, before anything reads the index or the engine.
    /// Why: the wait itself can end on a failure. A write that was under way when this
    /// read arrived may fail its fsync, which leaves the engine mutated, the indexes on
    /// the state BEFORE that write, and the store indeterminate — answering then would
    /// serve a state that is neither before nor after it. Under the lock that failure is
    /// already published (`indetermine` is set before the writer unlocks), so the refusal
    /// is the same one every other operation gives, by name.
    ///
    /// It is for the rare reads that walk the engine and on which somebody acts, where half of
    /// a write would be a wrong answer. The frequent ones stay under [`Self::lire`]: nobody
    /// reads behind an fsync (module doc, "Locks").
    async fn lire_instantane<R, F>(&self, f: F) -> Result<R>
    where
        R: Send + 'static,
        F: FnOnce(&ObrainDB, &Etat) -> Result<R> + Send + 'static,
    {
        self.garde()?;
        let interne = self.interne.clone();
        tokio::task::spawn_blocking(move || {
            #[cfg(test)]
            {
                // The reader is engaged: it is past `garde`, inside the snapshot read,
                // and about to contend for the writer lock. A test can wait on THIS
                // instead of inferring contention from a timeout.
                if let Some(tx) = interne.debut_attente_ecrivain.lock().unwrap().take() {
                    let _ = tx.send(());
                }
            }
            let _ecrivain = interne.a_son_tour()?;
            ferme_ou_indetermine(&interne)?;
            let _tenu = Tenu::par::<F>("writer", Duration::ZERO);
            let etat = interne
                .etat
                .read()
                .map_err(|_| anyhow!("verrou de l'état obrain empoisonné"))?;
            f(&interne.db, &etat)
        })
        .await
        .context("tâche bloquante obrain interrompue")?
    }

    /// What `lire` tells of each of these, by sections ([`Allure`]) between which the others write: for
    /// a measure over much of the base, which no single state has to answer for. Each section is one
    /// snapshot ([`Self::lire_instantane`]), so nothing is read half written; what has gone since the
    /// list was made is for `lire` to pass over.
    async fn lire_par_sections<T, R, F>(&self, choses: Vec<T>, lire: F) -> Result<Vec<R>>
    where
        T: Send + Sync + 'static,
        R: Send + 'static,
        F: Fn(&ObrainDB, &Etat, &T) -> Result<Vec<R>> + Send + Sync + 'static,
    {
        const AU_PLUS: usize = 1000;
        let commun = Arc::new((choses, lire));
        let (mut lus, mut debut, mut allure) = (Vec::new(), 0, Allure::au_plus(AU_PLUS));
        while debut < commun.0.len() {
            let fin = commun.0.len().min(debut + allure.section);
            let section = commun.clone();
            let lue = self.lire_instantane(move |db, etat| {
                let depuis = Instant::now();
                let (choses, lire) = &*section;
                let mut siens = Vec::new();
                for chose in &choses[debut..fin] {
                    siens.extend(lire(db, etat, chose)?);
                }
                Ok((siens, depuis.elapsed()))
            });
            let (siens, tenu) = lue.await?;
            lus.extend(siens);
            allure.apres(fin - debut, tenu);
            debut = fin;
        }
        Ok(lus)
    }

    /// Run a read of the code graph as ONE snapshot, on the blocking pool, holding nobody.
    ///
    /// `choisir` takes from the indexes what the walk needs, under their lock; `lire` then walks the
    /// engine under none. A write of the code graph changes the engine before it is durable: a read
    /// that one took place during, or that would start during one, is not answered. It starts again,
    /// and after [`ESSAIS_SANS_VERROU`] times it waits for its turn as a writer does. Only the writes
    /// that it could see count ([`Self::ecrire_le_code`]).
    async fn lire_le_graphe<P, R, C, F>(&self, choisir: C, lire: F) -> Result<R>
    where
        R: Send + 'static,
        C: Fn(&Etat) -> Result<P> + Send + 'static,
        F: Fn(&ObrainDB, P) -> Result<R> + Send + 'static,
    {
        self.lire_un_etat_du_graphe(ESSAIS_SANS_VERROU, move |interne| {
            let choisi = choisir(&*lire_l_etat(interne)?)?;
            lire(&interne.db, choisi)
        })
        .await
    }

    /// [`Self::lire_le_graphe`] for a walk that needs the indexes all along. They are held while it
    /// runs, and a writer waits for it to publish: for a short one.
    async fn lire_le_graphe_indexe<R, F>(&self, lire: F) -> Result<R>
    where
        R: Send + 'static,
        F: Fn(&ObrainDB, &Etat) -> Result<R> + Send + 'static,
    {
        self.lire_un_etat_du_graphe(ESSAIS_SANS_VERROU, move |interne| {
            lire(&interne.db, &*lire_l_etat(interne)?)
        })
        .await
    }

    /// [`Self::lire_le_graphe`], for a read that takes the indexes when it wants them. Without a try
    /// (`essais` is 0), it waits for its turn at once: for what the writes of the code graph do not say.
    async fn lire_un_etat_du_graphe<R, F>(&self, essais: usize, lire: F) -> Result<R>
    where
        R: Send + 'static,
        F: Fn(&Interne) -> Result<R> + Send + 'static,
    {
        self.garde()?;
        let interne = self.interne.clone();
        tokio::task::spawn_blocking(move || {
            let essayer = || lire(&interne);
            for _ in 0..essais {
                ferme_ou_indetermine(&interne)?;
                let avant = interne.version_du_code.load(Ordering::SeqCst);
                if avant % 2 == 1 {
                    break;
                }
                let lu = essayer();
                if interne.version_du_code.load(Ordering::SeqCst) == avant {
                    return lu;
                }
            }
            let _ecrivain = interne.a_son_tour()?;
            ferme_ou_indetermine(&interne)?;
            let _tenu = Tenu::par::<F>("writer", Duration::ZERO);
            essayer()
        })
        .await
        .context("tâche bloquante obrain interrompue")?
    }

    /// [`Self::ecrire`] for what changes a file, a symbol, what links them, or a commit (the history of
    /// a file tells it): the reads of the code graph know that it takes place.
    async fn ecrire_le_code<R, F>(&self, f: F) -> Result<R>
    where
        R: Send + 'static,
        F: FnOnce(&mut Ecriture<'_>) -> Result<R> + Send + 'static,
    {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let _en_cours = EcritureDuCode::commencer(&w.interne.version_du_code);
                let rendu = f(w)?;
                if !w.rendu_durable {
                    w.rendre_durable()?;
                }
                Ok(rendu)
            },
        )
        .await
    }

    /// Run a mutation on the blocking pool, as the one writer, and make it
    /// durable before answering.
    ///
    /// `preparer` runs first, on the blocking pool but BEFORE the writer lock: the
    /// place for what touches the filesystem (resolving a root) without holding
    /// anyone. The closure must validate BEFORE it writes (obrain's direct API has
    /// no rollback, so an `Err` has to mean "nothing was written"), must publish to
    /// the index only after its durability step, and must hold the write lock of
    /// the indexes for in-memory work only.
    async fn ecrire<P, R, Prep, F>(&self, preparer: Prep, f: F) -> Result<R>
    where
        P: Send + 'static,
        R: Send + 'static,
        Prep: FnOnce() -> P + Send + 'static,
        F: FnOnce(P, &mut Ecriture<'_>) -> Result<R> + Send + 'static,
    {
        let interne = self.interne.clone();
        tokio::task::spawn_blocking(move || {
            let prepare = preparer();
            let demande = Instant::now();
            let _ecrivain = interne.a_son_tour()?;
            let _tenu = Tenu::par::<F>("writer", demande.elapsed());
            // Checked under the writer lock: `close` takes it too.
            ferme_ou_indetermine(&interne)?;
            interne.disque.de_la_place(&interne.chemin)?;
            let mut ecriture = Ecriture {
                db: &interne.db,
                interne: &interne,
                rendu_durable: false,
                echec_d_une_pose: None,
                etapes: 0,
            };
            let rendu = f(prepare, &mut ecriture)?;
            if !ecriture.rendu_durable {
                ecriture.rendre_durable()?;
            }
            Ok(rendu)
        })
        .await
        .context("tâche bloquante obrain interrompue")?
    }
}

#[async_trait]
impl GraphStore for ObrainGraphStore {
    /// The vectors: a search compares all those that the filter lets through. The other flags speak of what
    /// a query can ask of an engine, and no operation of the contract goes through a query here.
    fn capabilities(&self) -> StoreCapabilities {
        StoreCapabilities {
            vector_search: true,
            vector_filter: true,
            ..StoreCapabilities::default()
        }
    }

    async fn close(&self) -> Result<()> {
        ObrainGraphStore::close(self).await
    }

    fn refuses_writes(&self) -> Option<Unavailable> {
        let interne = &self.interne;
        if interne.indetermine.load(Ordering::Acquire) {
            return Some(Unavailable::Stopped);
        }
        interne.disque.de_la_place(&interne.chemin).err()
    }

    async fn unlink(&self, link: &crate::graph::links::HandLink) -> Result<bool> {
        self.delier(link).await
    }

    async fn get_progress_batch(
        &self,
        kind: ProgressKind,
        ids: &[Uuid],
    ) -> Result<HashMap<Uuid, TaskCounts>> {
        self.progres_par_lot(kind, ids)
    }
}

pub(crate) use search::Documents;
pub use search::{ObrainSearchStore, Rebatis};
pub use trajectoire::ObrainTrajectoryStore;

#[cfg(test)]
mod tests {
    use super::*;

    /// Every property write of a write closure goes through `Ecriture::poser` /
    /// `poser_arete`: a direct engine call would skip the full flush of a value
    /// the WAL does not recover. The only exceptions are marked `hors-poser:`
    /// on the line above, with their reason.
    #[test]
    fn every_property_write_goes_through_the_single_pass_point() {
        let appels = ["set_node_property(", "set_edge_property(", "_with_props("];
        // `mod.rs` holds the pass point; `mesure.rs` is the test-only bulk loader.
        let fautes = appels_sans_excuse(&appels, &["mod.rs", "mesure.rs"], "// hors-poser:");
        assert!(
            fautes.is_empty(),
            "property writes outside `Ecriture::poser`: {fautes:#?}"
        );
    }

    /// A label named to the engine takes one of its 64 bits: `etiquettes.rs` alone does it. The nodes
    /// that a test makes by hand are excused by the same line as above.
    #[test]
    fn no_other_module_names_a_label_to_the_engine() {
        // Without their dot, or this list would be found too.
        let appels = [
            "create_node(",
            "create_node_with_props(",
            "nodes_by_label",
            "get_node_labels(",
            "node_has_label(",
            "all_labels(",
            "labels",
        ];
        let appels = appels.map(|appel| format!(".{appel}"));
        let fautes = appels_sans_excuse(&appels, &["etiquettes.rs", "mesure.rs"], "// hors-poser:");
        assert!(fautes.is_empty(), "{fautes:#?}");
    }

    /// Asked for the nodes that hold a value, the engine declares an index on the property, and from then on
    /// keeps in memory all that is written (`code/noms.rs`).
    #[test]
    fn no_module_asks_the_engine_who_holds_a_value() {
        let appels = ["find_nodes", "create_property_index"].map(|appel| format!(".{appel}"));
        let fautes = appels_sans_excuse(&appels, &[], "// hors-poser:");
        assert!(fautes.is_empty(), "{fautes:#?}");
    }

    /// The lines of this directory that make one of these calls, but for these files and for the lines
    /// that follow this excuse.
    fn appels_sans_excuse(appels: &[impl AsRef<str>], sauf: &[&str], excuse: &str) -> Vec<String> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/obrain");
        let mut fautes = Vec::new();
        let mut a_lire = vec![dir];
        while let Some(chemin) = a_lire.pop() {
            if chemin.is_dir() {
                let contenu = std::fs::read_dir(&chemin).unwrap();
                a_lire.extend(contenu.map(|e| e.unwrap().path()));
                continue;
            }
            let nom = chemin.file_name().unwrap().to_string_lossy().into_owned();
            if !nom.ends_with(".rs") || sauf.contains(&nom.as_str()) {
                continue;
            }
            let texte = std::fs::read_to_string(&chemin).unwrap();
            let lignes: Vec<&str> = texte.lines().collect();
            for (i, ligne) in lignes.iter().enumerate() {
                let code = ligne.split("//").next().unwrap_or("");
                let excusee = i > 0 && lignes[i - 1].trim_start().starts_with(excuse);
                if appels.iter().any(|appel| code.contains(appel.as_ref())) && !excusee {
                    fautes.push(format!("{nom}:{} {}", i + 1, ligne.trim()));
                }
            }
        }
        fautes
    }

    #[test]
    fn a_persisted_v3_header_is_rejected_without_rewriting_it() {
        let dir = tempfile::tempdir().unwrap();
        drop(ObrainGraphStore::open(dir.path(), Creation::Permise).unwrap());

        // The format gate must reject the header before opening any storage zones.
        let meta_path = dir.path().join("substrate.meta");
        let mut meta = std::fs::read(&meta_path).unwrap();
        assert_eq!(&meta[8..12], &4u32.to_le_bytes());
        meta[8..12].copy_from_slice(&3u32.to_le_bytes());
        std::fs::write(&meta_path, &meta).unwrap();

        for creation in [Creation::Interdite, Creation::Permise] {
            let error = ObrainGraphStore::open(dir.path(), creation)
                .err()
                .expect("an existing v3 store must never be upgraded by PO");
            assert!(
                error
                    .to_string()
                    .contains("unsupported format version 3 (expected 4)"),
                "{error}"
            );
            assert_eq!(std::fs::read(&meta_path).unwrap(), meta);
        }
    }

    #[test]
    fn a_base_that_appears_after_the_guard_is_never_migrated() {
        // TOCTOU the author asked to secure: `garde_fou_d_ouverture` sees an
        // empty directory and decides `creer = true`; a v3 PO base then lands at
        // the path BEFORE the open. `ObrainDB::open` (the create path) migrates
        // an older format in place, which would rewrite a base PO never created
        // here. `ouvrir` re-runs the guard right before opening, so the base
        // that appeared is opened at the CURRENT format only — an older one is
        // refused, never migrated.
        let dir = tempfile::tempdir().unwrap();
        // A real v4 PO base, then its header downgraded to v3 — exactly the base
        // that "appears" after the guard ran on an empty directory.
        drop(ObrainGraphStore::open(dir.path(), Creation::Permise).unwrap());
        let meta_path = dir.path().join("substrate.meta");
        let mut meta = std::fs::read(&meta_path).unwrap();
        assert_eq!(&meta[8..12], &4u32.to_le_bytes());
        meta[8..12].copy_from_slice(&3u32.to_le_bytes());
        std::fs::write(&meta_path, &meta).unwrap();

        // The stale `creer = true` a caller got from the guard a moment ago.
        let error = ObrainGraphStore::ouvrir(dir.path().to_path_buf(), Durabilite::Wal, true, None)
            .err()
            .expect("a base that appeared after the guard must never be migrated");
        assert!(
            error
                .to_string()
                .contains("unsupported format version 3 (expected 4)"),
            "{error}"
        );
        // Nothing was rewritten: the header is still the v3 one.
        assert_eq!(std::fs::read(&meta_path).unwrap(), meta);
    }

    /// One that writes without a pause leaves its turn to who waits: it writes once in between.
    #[test]
    fn who_writes_without_a_pause_lets_the_others_in() {
        let tours = Tours::default();
        let (ordre, fini) = (Mutex::new(Vec::new()), AtomicBool::new(false));
        std::thread::scope(|s| {
            s.spawn(|| {
                while !fini.load(Ordering::Acquire) {
                    let _tour = tours.attendre();
                    ordre.lock().unwrap().push('a');
                    std::thread::sleep(Duration::from_millis(1));
                }
            });
            while ordre.lock().unwrap().is_empty() {
                std::thread::yield_now();
            }
            for _ in 0..50 {
                let _tour = tours.attendre();
                ordre.lock().unwrap().push('b');
            }
            fini.store(true, Ordering::Release);
        });
        let ordre: String = ordre.into_inner().unwrap().into_iter().collect();
        let entre_deux = ordre.trim_end_matches('a').split('b').skip(1);
        let attente = entre_deux.map(str::len).max().unwrap();
        assert!(
            attente <= 3,
            "{attente} writes of the other between two: {ordre}"
        );
    }

    #[test]
    fn a_section_is_as_long_as_the_others_can_wait() {
        let mut allure = Allure::au_plus(1000);
        for attendue in [64, 128, 256, 512, 1000, 1000] {
            assert_eq!(allure.section, attendue);
            allure.apres(allure.section, Duration::from_millis(5));
        }
        allure.apres(1000, Duration::from_millis(200));
        assert_eq!(allure.section, 500);
        allure.apres(500, Duration::from_secs(60));
        assert_eq!(allure.section, 125);
        allure.apres(1, Duration::from_secs(60));
        assert_eq!(allure.section, 1);
        assert_eq!(Allure::au_plus(10).section, 10);
    }

    #[test]
    fn a_lock_held_for_long_is_told_by_the_method_that_holds_it() {
        fn nom<F>(_: F) -> &'static str {
            methode_de(std::any::type_name::<F>())
        }
        fn generique<T: Copy>(t: T) -> &'static str {
            nom(move || t)
        }
        assert_eq!(generique("un"), "generique");
        assert_eq!(
            methode_de(
                "a::<impl a::B for a::C<'_>>::create_note<'_, '_>::{{closure}}::{{closure}}"
            ),
            "create_note"
        );
        assert_eq!(methode_de("a::b::ecrire::{{closure}}"), "ecrire");
        assert_eq!(methode_de("seul"), "seul");
    }

    #[test]
    fn a_blob_is_out_of_the_wal_exactly_past_obrain_s_cap() {
        // The tagged blob is one type byte, then the bytes: obrain journals it up
        // to `BLOB_WAL_MAX_BYTES` included.
        let au_plafond = Value::from("E".repeat(PLAFOND_WAL_OBRAIN - 1));
        let au_dela = Value::from("E".repeat(PLAFOND_WAL_OBRAIN));
        assert_eq!(borne_encodee(&au_plafond), PLAFOND_WAL_OBRAIN);
        assert!(!hors_du_wal(&au_plafond));
        assert!(hors_du_wal(&au_dela));
        let octets: Vec<u8> = vec![7; PLAFOND_WAL_OBRAIN];
        assert!(hors_du_wal(&Value::Bytes(octets.into())));
        assert!(hors_du_wal(&Value::Vector(vec![0.5_f32; 3].into())));
        assert!(!hors_du_wal(&Value::from("court")));
        assert!(!hors_du_wal(&Value::from(42_i64)));
        // A list is counted through its elements: past the cap together, out.
        let moitie = Value::from("x".repeat(PLAFOND_WAL_OBRAIN / 2));
        assert!(hors_du_wal(&Value::List(
            vec![moitie.clone(), moitie].into()
        )));
    }
}
