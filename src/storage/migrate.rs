//! Startup migration gate — the pieces PO itself owns for the source → target
//! storage-backend switch.
//!
//! The data copy (reading Neo4j, writing obrain) is the migrator's job: with
//! the `obrain-backend` feature it is `storage::migrator::Neo4jToObrain`
//! (wired by `StorageBackend::from_config`); without it, [`NoMigrator`]. What
//! this module provides is the *guarding* and the *decision*:
//!
//! - a **read-only gate** ([`ReadOnlyGate`], raised by an RAII
//!   [`ReadOnlyScope`]): while a migration is in progress every write route
//!   must refuse with a named answer ([`READ_ONLY_CODE`]);
//! - the **per-type verification** ([`PerTypeCounts`] + [`verify_by_type`]): the
//!   switch is only allowed once the source and the target agree, type by type
//!   (nodes and links — not properties);
//! - the **decision** ([`decide`]) and the **startup run**
//!   ([`run_startup_migration`]): a durable marker ([`DONE_MARKER`]) written in
//!   the target AFTER a passed verification makes the migration happen once; a
//!   target that holds data without the marker is a named refusal; a migration
//!   is serialized across processes by a file lock ([`LOCK_SUFFIX`]);
//! - the **publication**: a copy is made beside the target ([`COPY_SUFFIX`]) and takes its name once
//!   it is whole, verified and marked. Until then nothing is at the target;
//! - the **way back** ([`run_return`]): the whole target is given to an empty
//!   source, verified, then marked ([`RETURNED_MARKER`]): it is not served again.
//!
//! Where the gate is observable: the production factory raises the PROCESS
//! gate ([`process_gate`]) inside `AppState::new`, and `start_server` builds the
//! router only after `AppState::new` returned — so in production no HTTP route
//! exists while a migration runs (the strongest form of "no write route is
//! served"). The router still carries the guard (`create_router`), so a route
//! that ever coexists with a migration answers the named refusal; tests drive
//! it through `create_router_with_gate` with a PRIVATE gate, so they never
//! raise the process gate the other router tests read.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock};

/// The stable `code` a write refused during migration answers with, in the same
/// shape as the other named refusals of the API (`{ "code": … }`).
pub const READ_ONLY_CODE: &str = "migration_read_only";

/// The HTTP status of a write refused during migration: the client was not at
/// fault, the server is mid-switch (503 Service Unavailable).
pub const READ_ONLY_STATUS: u16 = 503;

/// The file, inside the target directory, that says "this target was migrated
/// and verified". Written only after a passed per-type verification; its
/// presence makes every later start serve the target without copying again.
pub const DONE_MARKER: &str = ".po-migration-done";

/// Trace left next to [`DONE_MARKER`] by older binaries when a rollback opened
/// the source. Its presence leaves the return to `default` unproved.
pub const ROLLBACK_MARKER: &str = ".po-migration-rolled-back";

/// The file that says, inside the target directory, that all it holds was given back to the source and
/// verified there: what is written since is in the source, and this target is served no more.
pub const RETURNED_MARKER: &str = ".po-returned";

/// Version of the content of [`DONE_MARKER`] and of [`RETURNED_MARKER`]. 2: the copy has the dates to the
/// nanosecond. One that an older version marked may have cut them to the microsecond: it is refused, and
/// made again.
const MARKER_VERSION: u64 = 2;

/// Suffix of the lock file that serializes a migration across processes. It
/// lives NEXT TO the target directory (`<parent>/.<name>.po-migration.lock`),
/// never inside it, so it never makes the target look non-empty.
pub const LOCK_SUFFIX: &str = ".po-migration.lock";

/// Suffix of the directory where a copy is made, next to the target
/// (`<parent>/.<name>.po-copy`). It is never served there: one rename makes it the target.
pub const COPY_SUFFIX: &str = ".po-copy";

// ── Read-only gate ─────────────────────────────────────────────────────────

/// A read-only gate: read-only while at least one [`ReadOnlyScope`] of it is
/// alive. Cheap to clone (all clones are the same gate). Raised only through
/// the RAII scope, so an early return or a panic always lowers it.
#[derive(Debug, Clone, Default)]
pub struct ReadOnlyGate(Arc<AtomicUsize>);

impl ReadOnlyGate {
    /// A new, private gate (tests; any caller that must not touch the process
    /// gate).
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether writes must be refused with [`READ_ONLY_CODE`].
    pub fn is_read_only(&self) -> bool {
        self.0.load(Ordering::SeqCst) > 0
    }

    /// Raise the gate until the returned scope is dropped.
    pub fn enter(&self) -> ReadOnlyScope {
        self.0.fetch_add(1, Ordering::SeqCst);
        ReadOnlyScope(self.clone())
    }
}

/// The gate the production factory raises and `create_router` observes. Tests
/// never raise it (they use private gates), so parallel router tests cannot see
/// a stray read-only state.
pub fn process_gate() -> &'static ReadOnlyGate {
    static GATE: LazyLock<ReadOnlyGate> = LazyLock::new(ReadOnlyGate::new);
    &GATE
}

/// Whether the process gate is raised.
pub fn is_read_only() -> bool {
    process_gate().is_read_only()
}

/// Holds its gate read-only for its lifetime; dropping it (also on an early
/// return or a panic) lowers it.
#[derive(Debug)]
pub struct ReadOnlyScope(ReadOnlyGate);

impl Drop for ReadOnlyScope {
    fn drop(&mut self) {
        self.0 .0.fetch_sub(1, Ordering::SeqCst);
    }
}

// ── Per-type verification ───────────────────────────────────────────────────

/// Node and relationship counts by type, from one backend. The migrator fills
/// one for the source and one for the target; [`verify_by_type`] compares them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PerTypeCounts {
    /// Node count by label.
    pub nodes: BTreeMap<String, usize>,
    /// Relationship count by relationship type.
    pub relationships: BTreeMap<String, usize>,
}

impl PerTypeCounts {
    /// True when these counts hold no type at all: no label and no
    /// relationship type (an empty store).
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty() && self.relationships.is_empty()
    }
}

/// One per-type difference between the source and the target. A non-empty
/// result of [`verify_by_type`] means the switch must NOT happen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeMismatch {
    /// `"node"` or `"relationship"`.
    pub kind: &'static str,
    /// The label / relationship type that differs.
    pub type_name: String,
    /// Count on the source.
    pub source: usize,
    /// Count on the target.
    pub target: usize,
}

impl fmt::Display for TypeMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} '{}' — source {} vs target {}",
            self.kind, self.type_name, self.source, self.target
        )
    }
}

/// Compare the source and the target per-type counts. The result is empty if
/// and only if every label and every relationship type agrees on both sides.
/// A label/type present on only one side is a mismatch (missing = count 0).
pub fn verify_by_type(source: &PerTypeCounts, target: &PerTypeCounts) -> Vec<TypeMismatch> {
    let mut mismatches = Vec::new();

    for (name, &src) in &source.nodes {
        match target.nodes.get(name) {
            Some(&tgt) if tgt == src => {}
            Some(&tgt) => mismatches.push(TypeMismatch {
                kind: "node",
                type_name: name.clone(),
                source: src,
                target: tgt,
            }),
            None => mismatches.push(TypeMismatch {
                kind: "node",
                type_name: name.clone(),
                source: src,
                target: 0,
            }),
        }
    }
    for (name, &tgt) in &target.nodes {
        if !source.nodes.contains_key(name) {
            mismatches.push(TypeMismatch {
                kind: "node",
                type_name: name.clone(),
                source: 0,
                target: tgt,
            });
        }
    }

    for (name, &src) in &source.relationships {
        match target.relationships.get(name) {
            Some(&tgt) if tgt == src => {}
            Some(&tgt) => mismatches.push(TypeMismatch {
                kind: "relationship",
                type_name: name.clone(),
                source: src,
                target: tgt,
            }),
            None => mismatches.push(TypeMismatch {
                kind: "relationship",
                type_name: name.clone(),
                source: src,
                target: 0,
            }),
        }
    }
    for (name, &tgt) in &target.relationships {
        if !source.relationships.contains_key(name) {
            mismatches.push(TypeMismatch {
                kind: "relationship",
                type_name: name.clone(),
                source: 0,
                target: tgt,
            });
        }
    }

    mismatches
}

// ── The flip decision ───────────────────────────────────────────────────────

/// What the startup does with a backend-switch request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MigrationDecision {
    /// Switch to the target: the source was never modified, and (when asked)
    /// the per-type verification passed.
    Flip {
        /// Source backend name (e.g. `"default"`).
        source: String,
        /// Target backend name (e.g. `"obrain"`).
        target: String,
    },
    /// Stay on the source, and why.
    StayOnSource {
        source: String,
        target: String,
        /// A human-readable reason (rollback, or the per-type mismatches).
        reason: String,
    },
}

/// What the verification step produced. "Not run" and "ran clean" are
/// DIFFERENT states: only a completed, empty mismatch list lets the switch
/// through, so a skipped, failed or erroring verification can never flip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verification {
    /// The verification did not complete (copy failed, counts unreadable, no
    /// migrator wired…); the string says why.
    NotRun(String),
    /// The per-type comparison ran; the list is its mismatches (empty = parity).
    Done(Vec<TypeMismatch>),
}

/// Decide the switch from the configuration and the verification result.
///
/// - `rollback` (a configuration variable) always stays on the source.
/// - A verification that did not run, or that found any mismatch, stays on the
///   source, naming why. There is no way to skip it.
/// - Only `Verification::Done` with no mismatch flips.
pub fn decide(
    source: &str,
    target: &str,
    rollback: bool,
    verification: &Verification,
) -> MigrationDecision {
    let stay = |reason: String| MigrationDecision::StayOnSource {
        source: source.to_string(),
        target: target.to_string(),
        reason,
    };
    if rollback {
        return stay("rollback demanded by configuration — staying on the source".to_string());
    }
    match verification {
        Verification::NotRun(why) => stay(format!(
            "per-type verification did not run ({why}) — the switch needs a passed check, \
             staying on the source"
        )),
        Verification::Done(mismatches) if !mismatches.is_empty() => stay(format!(
            "per-type verification failed ({} mismatch): {}",
            mismatches.len(),
            summarize(mismatches)
        )),
        Verification::Done(_) => MigrationDecision::Flip {
            source: source.to_string(),
            target: target.to_string(),
        },
    }
}

// ── The startup orchestration ───────────────────────────────────────────────

/// The data-copy seam. The real migrator (reading Neo4j, writing obrain) is
/// `storage::migrator::Neo4jToObrain` (feature `obrain-backend`); PO drives it
/// through this trait and owns the gate and the decision. An implementation READS the source and WRITES only to
/// `dest`: the source is never modified, but for the repairs that PO makes there each time it starts
/// ([`Migrator::repair_source`]).
#[async_trait::async_trait]
pub trait Migrator: Send + Sync {
    /// Repairs in the source what PO repairs there when it starts on it. They are written for the source
    /// alone: once copied, nothing would ever make them. An error leaves PO on the source, where the next
    /// start tries again. The default has none.
    async fn repair_source(&self) -> anyhow::Result<()> {
        Ok(())
    }
    /// Per-type counts of the source.
    async fn source_counts(&self) -> anyhow::Result<PerTypeCounts>;
    /// Copy the source into `dest` (an existing, empty directory owned by the
    /// target).
    async fn copy(&self, dest: &Path) -> anyhow::Result<()>;
    /// Per-type counts of what `dest` now holds, read back from the target.
    async fn target_counts(&self, dest: &Path) -> anyhow::Result<PerTypeCounts>;
    /// Writes in the verified copy what the source kept beside its graph: the documents that
    /// are searched. A copy where this fails is not served. The default has nothing to add.
    async fn complete(&self, _dest: &Path) -> anyhow::Result<()> {
        Ok(())
    }
    /// The way back: writes all that `from` holds in the source, which must be empty, and reads it there
    /// again. An error leaves `from` as it was.
    async fn give_back(&self, from: &Path) -> anyhow::Result<GivenBack> {
        anyhow::bail!("nothing here gives {} back", from.display())
    }
    /// Refuses a source that is not the one that was given it all: `to` is [`GivenBack::to`].
    async fn was_given_here(&self, _to: &serde_json::Value) -> anyhow::Result<()> {
        anyhow::bail!("nothing here tells one source from another")
    }
}

/// What a way back gave.
#[derive(Debug, Clone, Default)]
pub struct GivenBack {
    pub counts: PerTypeCounts,
    /// What tells where it is from any other place.
    pub to: serde_json::Value,
}

/// The migrator wired in a build without the `obrain-backend` feature (and in
/// the tests of the gate): every step fails by name,
/// so a migration request fails CLOSED instead of switching blind.
pub struct NoMigrator;

#[async_trait::async_trait]
impl Migrator for NoMigrator {
    async fn source_counts(&self) -> anyhow::Result<PerTypeCounts> {
        anyhow::bail!(
            "no migrator is wired in this build (the data copy lives outside this repository)"
        )
    }
    async fn copy(&self, _dest: &Path) -> anyhow::Result<()> {
        anyhow::bail!("no migrator is wired in this build")
    }
    async fn target_counts(&self, _dest: &Path) -> anyhow::Result<PerTypeCounts> {
        anyhow::bail!("no migrator is wired in this build")
    }
}

/// What the startup asks for.
#[derive(Debug, Clone)]
pub struct MigrationRequest {
    /// Source backend name (`"default"`).
    pub source: String,
    /// Target backend name (`"obrain"`).
    pub target: String,
    /// Stay on the source (configuration rollback).
    pub rollback: bool,
    /// Migrate into a throwaway scratch directory, never the configured target.
    pub disposable: bool,
    /// The configured target directory (`storage.obrain_path`).
    pub configured_dest: Option<PathBuf>,
}

/// What the startup does once the migration step ran.
#[derive(Debug)]
pub enum StartupOutcome {
    /// Serve the target at `dest`: verified now, or by an earlier start whose
    /// [`DONE_MARKER`] is there (`already_migrated`).
    ServeTarget {
        dest: PathBuf,
        already_migrated: bool,
        /// Kept for callers of the old API. Always None now: an unresolved
        /// rollback refuses the start and the trace remains on disk.
        after_rollback: Option<String>,
        /// The scratch directory of a disposable run: removed when dropped, so
        /// the caller hands it to the store that serves it.
        scratch: Option<tempfile::TempDir>,
    },
    /// Stay on the source (configuration rollback, or a non-disposable
    /// migration that did not verify), and why.
    StayOnSource { reason: String },
}

/// A name next to a target directory: `<parent>/.<name><suffix>`.
fn beside(dest: &Path, suffix: &str) -> PathBuf {
    let name = dest.file_name().unwrap_or_else(|| "target".as_ref());
    let mut beside = std::ffi::OsString::from(".");
    beside.push(name);
    beside.push(suffix);
    dest.with_file_name(beside)
}

/// The cross-process lock of a migration into one target directory. Held for
/// its lifetime; the OS releases it if the process dies.
#[derive(Debug)]
pub struct MigrationLock {
    _file: std::fs::File,
    path: PathBuf,
}

impl MigrationLock {
    /// The lock file of a target directory: next to it, never inside it.
    pub fn path_for(dest: &Path) -> PathBuf {
        beside(dest, LOCK_SUFFIX)
    }

    /// Take the lock, or refuse by name when another process holds it (two
    /// processes — `serve` and `orchestrator sync` — must never copy into the
    /// same target at once).
    pub fn acquire(dest: &Path) -> anyhow::Result<Self> {
        use anyhow::Context;
        let path = Self::path_for(dest);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .with_context(|| format!("opening the migration lock {}", path.display()))?;
        match file.try_lock() {
            Ok(()) => Ok(Self { _file: file, path }),
            Err(std::fs::TryLockError::WouldBlock) => anyhow::bail!(
                "storage migration refused: another process is migrating into {} (lock {} \
                 held). Retry once it has finished — it leaves {DONE_MARKER} when it succeeds",
                dest.display(),
                path.display()
            ),
            Err(std::fs::TryLockError::Error(e)) => {
                Err(e).with_context(|| format!("locking {}", path.display()))
            }
        }
    }

    /// Where the lock file is.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Whether `dest` holds anything (an absent directory holds nothing).
pub(crate) fn holds_anything(dest: &Path) -> anyhow::Result<bool> {
    match std::fs::read_dir(dest) {
        Ok(mut entries) => Ok(entries.next().is_some()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(anyhow::Error::new(e).context(format!("reading {}", dest.display()))),
    }
}

/// A configured target with migration or rollback traces cannot clear a
/// return to `default`, unless all it holds was given back ([`run_return`]).
/// This is a read-only refusal, shared by config rollback and direct selection.
/// Removing `migration.from` after a successful return must not let the next
/// startup silently select a different Neo4j. Only a verified return needs
/// to contact the receiver. Other decisions remain local.
pub(super) async fn verifier_retour_default(
    dest: &Path,
    migrator: &dyn Migrator,
) -> anyhow::Result<()> {
    use anyhow::Context;
    if given_already(dest, migrator).await? {
        return Ok(());
    }
    lire_autorite_cible(dest).with_context(|| {
        format!(
            "storage rollback refused for {}: Neo4j lacks what was written since the switch. To \
             go back with all of it, name a Neo4j and a Meilisearch that are empty, and set \
             storage.migration.from to 'obrain'",
            dest.display()
        )
    })
}

/// An older PO could serve Neo4j after the switch. No marker can say
/// whether those writes were reconciled. Preserve both sides until they are.
fn refuse_interrupted_switch(dest: &Path) -> anyhow::Result<()> {
    for name in [
        ROLLBACK_MARKER,
        ".po-migration-rolled-back.tmp",
        ".po-migration-done.tmp",
        ".po-returned.tmp",
    ] {
        let path = dest.join(name);
        match path.symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => anyhow::bail!(
                "storage migration refused: cannot inspect {}: {e}",
                path.display()
            ),
            Ok(_) => anyhow::bail!(
                "storage migration refused: unresolved switch ({}). Preserve both databases and \
                 reconcile the writes on Neo4j and Obrain before restarting. No trace was removed",
                path.display()
            ),
        }
    }
    Ok(())
}

/// A target that was given back is served no more: what is written since is in the source.
pub(super) fn refuse_returned(dest: &Path) -> anyhow::Result<()> {
    if let Some(marker) = read_marker(dest, RETURNED_MARKER)? {
        anyhow::bail!(
            "storage backend refused: all that {} held was given back to Neo4j ({}), where the \
             writes are since then. To leave Neo4j again, migrate into a new empty directory",
            dest.display(),
            marker["verified_at"].as_str().unwrap_or("date unknown")
        );
    }
    refuse_interrupted_switch(dest)?;
    // Direct obrain selection must not bypass validation of an old migration
    // marker. A native base that never went through migration has none.
    read_marker(dest, DONE_MARKER)?;
    Ok(())
}

#[cfg(any(target_os = "linux", target_vendor = "apple"))]
#[allow(clippy::unnecessary_cast)] // st_mode differs in width across targets.
fn lire_autorite_cible(dest: &Path) -> anyhow::Result<()> {
    use anyhow::{bail, Context};
    use rustix::fs::{AtFlags, FileType, Mode, OFlags};
    use rustix::io::Errno;
    use std::ffi::OsStr;

    let ouvrir = |path: &Path| {
        rustix::fs::open(
            path,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .with_context(|| format!("lecture du répertoire {}", path.display()))
    };
    let verifier = |fd: &std::os::fd::OwnedFd, nom: &OsStr, motif: &str| match rustix::fs::statat(
        fd,
        nom,
        AtFlags::SYMLINK_NOFOLLOW,
    ) {
        Err(Errno::NOENT) => Ok(()),
        Err(e) => Err(e).with_context(|| format!("marqueur illisible {}", nom.to_string_lossy())),
        Ok(st) if FileType::from_raw_mode(st.st_mode as _) == FileType::RegularFile => {
            bail!("{motif} ({})", nom.to_string_lossy());
        }
        Ok(_) => bail!(
            "marqueur non régulier ou lien symbolique ({})",
            nom.to_string_lossy()
        ),
    };

    let mut chemin = std::path::absolute(dest)?;
    match std::fs::symlink_metadata(&chemin) {
        Ok(_) => {
            chemin = std::fs::canonicalize(&chemin)?;
            let fd = ouvrir(&chemin)?;
            // Presence is enough to refuse. No marker body is needed to clear
            // this path, so a malformed, foreign or oversized body cannot bypass it.
            for (nom, motif) in [
                (ROLLBACK_MARKER, "état de rollback non réconcilié"),
                (
                    ".po-migration-rolled-back.tmp",
                    "état de rollback non réconcilié",
                ),
                (
                    ".po-writes-since-switch",
                    "écritures post-bascule non réconciliées",
                ),
                (
                    DONE_MARKER,
                    "marqueur de migration présent : continuité non prouvée",
                ),
                (".po-migration-done.tmp", "marqueur de migration temporaire"),
                (".po-returned.tmp", "marqueur de retour temporaire"),
                ("po-obrain-base", "autorité Obrain indéterminée"),
                ("po-base-id", "autorité Obrain indéterminée"),
                ("substrate.meta", "autorité Obrain indéterminée"),
            ] {
                verifier(&fd, OsStr::new(nom), motif)?;
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }

    Ok(())
}

#[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
fn lire_autorite_cible(dest: &Path) -> anyhow::Result<()> {
    if holds_anything(dest)? {
        anyhow::bail!("autorité indéterminée : lecture des marqueurs indisponible");
    }
    Ok(())
}

/// Flush the directory entry of `dir` (a rename or a creation is durable only
/// once its directory is).
fn sync_dir(dir: &Path) -> std::io::Result<()> {
    std::fs::File::open(dir)?.sync_all()
}

/// Write a marker ([`DONE_MARKER`], [`RETURNED_MARKER`]) durably: a non-empty JSON body (version,
/// where the data comes from and goes to, time, the VERIFIED counts), written to a temporary file,
/// fsynced, renamed, and the directory fsynced.
fn write_marker(
    dest: &Path,
    name: &str,
    (source, target): (&str, &str),
    (counts, given_to): (&PerTypeCounts, Option<&serde_json::Value>),
) -> anyhow::Result<()> {
    use std::io::Write;
    let mut body = serde_json::json!({
        "version": MARKER_VERSION,
        "source": source,
        "target": target,
        "verified_at": chrono::Utc::now().to_rfc3339(),
        "nodes": counts.nodes,
        "relationships": counts.relationships,
    });
    if let Some(given_to) = given_to {
        body["given_to"] = given_to.clone();
    }
    let tmp = dest.join(format!("{name}.tmp"));
    {
        let mut f = std::fs::File::create_new(&tmp)?;
        f.write_all(&serde_json::to_vec_pretty(&body)?)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, dest.join(name))?;
    sync_dir(dest)?;
    Ok(())
}

/// Read a marker of `dest` ([`DONE_MARKER`], [`RETURNED_MARKER`]): `Ok(None)` when absent,
/// `Ok(Some(_))` when present AND valid. An empty, unreadable or foreign marker is a named
/// refusal, never "migrated": a crash between the rename and the flush, or a
/// hand-made file, must not make PO serve a target that was never verified.
fn read_marker(dest: &Path, name: &str) -> anyhow::Result<Option<serde_json::Value>> {
    let path = dest.join(name);
    let remedy = || match name == RETURNED_MARKER {
        true => returned_marker_remedy(&path),
        false => marker_remedy(dest),
    };
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // A dangling link is not an absent marker. A FIFO cannot stall startup.
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let mut file = match options.open(&path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => anyhow::bail!(
            "storage migration refused: the marker {} cannot be read ({e}); the target is not \
             served on an unreadable marker. {}",
            path.display(),
            remedy()
        ),
    };
    let invalid = |why: &str| {
        anyhow::anyhow!(
            "storage migration refused: the marker {} is invalid ({why}); the target is not \
             served on a marker that does not prove a verified migration. {}",
            path.display(),
            remedy()
        )
    };
    if !file.metadata()?.is_file() || path.symlink_metadata()?.file_type().is_symlink() {
        return Err(invalid("not a regular file"));
    }
    let mut bytes = Vec::new();
    std::io::Read::read_to_end(&mut file, &mut bytes)
        .map_err(|e| invalid(&format!("cannot be read: {e}")))?;
    if bytes.is_empty() {
        return Err(invalid("empty file"));
    }
    let v: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|e| invalid(&format!("not JSON: {e}")))?;
    if v["version"] != MARKER_VERSION {
        let its = &v["version"];
        return Err(invalid(&format!(
            "version {its} instead of {MARKER_VERSION}"
        )));
    }
    let (source, target) = match name {
        DONE_MARKER => ("default", "obrain"),
        RETURNED_MARKER => ("obrain", "default"),
        _ => return Err(invalid("unknown marker")),
    };
    if v["source"] != source || v["target"] != target {
        return Err(invalid("wrong migration direction"));
    }
    if v["verified_at"]
        .as_str()
        .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
        .is_none()
    {
        return Err(invalid("missing or malformed verification date"));
    }
    for key in ["nodes", "relationships"] {
        if !v[key]
            .as_object()
            .is_some_and(|counts| counts.values().all(serde_json::Value::is_u64))
        {
            return Err(invalid("missing or malformed verified counts"));
        }
    }
    if (name == RETURNED_MARKER) == v["given_to"].is_null() {
        return Err(invalid("missing or unexpected return destination"));
    }
    Ok(Some(v))
}

/// What to do about a target PO refuses to serve or to overwrite: said exactly,
/// because under a supervisor that restarts the process the refusal repeats.
fn marker_remedy(dest: &Path) -> String {
    format!(
        "To recover: preserve {} and the source. Check both for writes since the switch. \
         Once the authoritative source is established, migrate into a new empty directory",
        dest.display()
    )
}

/// What to do about a marker that does not prove that the base was given back.
fn returned_marker_remedy(marker: &Path) -> String {
    format!(
        "To recover: preserve {} and both databases. Restore the verified marker from backup \
         or reconcile writes on both sides before attempting another return",
        marker.display()
    )
}

/// Where a target really is: a copy made beside it has to take its name.
fn place_of(dest: &Path) -> anyhow::Result<PathBuf> {
    use anyhow::Context;
    let absent = |e: &std::io::Error| e.kind() == std::io::ErrorKind::NotFound;
    match std::fs::canonicalize(dest) {
        Err(e) if absent(&e) => match dest.symlink_metadata() {
            Err(e) if absent(&e) => Ok(std::path::absolute(dest)?),
            _ => anyhow::bail!("{} is a link that leads nowhere", dest.display()),
        },
        place => place.with_context(|| format!("finding {}", dest.display())),
    }
}

/// The copy that a start left beside `dest` without finishing it. Nothing serves it, nor deletes it.
pub(super) fn unfinished_copy(dest: &Path) -> anyhow::Result<Option<PathBuf>> {
    use anyhow::Context;
    let copy = beside(&place_of(dest)?, COPY_SUFFIX);
    match copy.symlink_metadata() {
        Ok(_) => Ok(Some(copy)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("reading {}", copy.display())),
    }
}

/// Whether `place` is where another file system is mounted: what is made beside it cannot become it.
fn is_mounted(place: &Path) -> std::io::Result<bool> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let above = place.parent().unwrap_or(place);
        Ok(place.try_exists()? && place.metadata()?.dev() != above.metadata()?.dev())
    }
    #[cfg(not(unix))]
    {
        let _ = place;
        Ok(false)
    }
}

/// Repair the source ([`Migrator::repair_source`]), then read it. `Err` = the named reason.
async fn read_source(
    req: &MigrationRequest,
    migrator: &dyn Migrator,
) -> Result<PerTypeCounts, String> {
    // A disposable copy may come from a base that another PO serves, of an older version: it reads, only.
    if req.disposable {
        tracing::warn!(
            "storage migration: a disposable copy leaves the source as it is; it lacks the repairs that \
             PO would make there when it starts"
        );
    } else {
        migrator
            .repair_source()
            .await
            .map_err(|e| format!("the source could not be repaired before its copy: {e:#}"))?;
    }
    migrator
        .source_counts()
        .await
        .map_err(|e| format!("source unreadable: {e}"))
}

/// Copy the source into `dest`, an empty directory, read it back, verify per type against `src`, then
/// complete the copy ([`Migrator::complete`]). ALWAYS copies and verifies, an empty source included: an
/// empty source only allows a target that reads back empty too. `Err` = the named reason.
async fn copy_and_verify(
    req: &MigrationRequest,
    src: &PerTypeCounts,
    dest: &Path,
    migrator: &dyn Migrator,
) -> Result<(), String> {
    migrator
        .copy(dest)
        .await
        .map_err(|e| format!("copy failed: {e}"))?;
    // The source is read live, not frozen (see `storage::migrator`): re-read its
    // per-type counts AFTER the copy and refuse if they moved. This detects a
    // writer that added or removed nodes/links during the copy; it does NOT
    // detect a property update that changes no count.
    let after = migrator
        .source_counts()
        .await
        .map_err(|e| format!("source unreadable after the copy: {e}"))?;
    let moved = verify_by_type(src, &after);
    if !moved.is_empty() {
        return Err(format!(
            "the source changed during the copy (an external writer?): {}",
            summarize(&moved)
        ));
    }
    let tgt = migrator
        .target_counts(dest)
        .await
        .map_err(|e| format!("target unreadable: {e}"))?;
    match decide(
        &req.source,
        &req.target,
        false,
        &Verification::Done(verify_by_type(src, &tgt)),
    ) {
        MigrationDecision::Flip { .. } => {}
        MigrationDecision::StayOnSource { reason, .. } => return Err(reason),
    }
    migrator
        .complete(dest)
        .await
        .map_err(|e| format!("the copy could not be completed: {e:#}"))
}

/// Run the startup migration. The caller holds `_held` (the read-only scope of
/// the gate) until the chosen backend is built.
///
/// - **rollback**: stay on the source only when the target has no authority or
///   rollback trace. A disposable environment never falls back on the real source.
/// - **disposable**: copy into a fresh scratch directory and verify; ANY
///   failure is a refusal to start (`Err`), and the scratch is removed.
/// - otherwise, under the cross-process [`MigrationLock`] of the target:
///   - [`DONE_MARKER`] present → serve the target, no copy;
///   - target holds data without the marker → refusal to start (never
///     overwritten, never a silent fall back on the source);
///   - a copy that another start did not finish ([`unfinished_copy`]) → stay on the source, and say
///     what to delete;
///   - copy + verify BESIDE the target ([`COPY_SUFFIX`]): parity → write the marker, give the copy
///     the name of the target, serve it; else remove the copy, and stay on the source with the reason.
///     The target itself is not touched before that.
pub async fn run_startup_migration(
    req: &MigrationRequest,
    migrator: &dyn Migrator,
    _held: &ReadOnlyScope,
) -> anyhow::Result<StartupOutcome> {
    use anyhow::Context;
    if req.disposable {
        if req.rollback {
            anyhow::bail!(
                "storage migration refused: rollback and disposable are both set — a disposable \
                 environment is a migrated COPY and never starts on the real source"
            );
        }
        let scratch = tempfile::Builder::new()
            .prefix("po-disposable-")
            .tempdir()
            .map_err(|e| anyhow::anyhow!("cannot create the disposable directory: {e}"))?;
        let copied = async {
            let src = read_source(req, migrator).await?;
            copy_and_verify(req, &src, scratch.path(), migrator).await
        };
        return match copied.await {
            Ok(()) => Ok(StartupOutcome::ServeTarget {
                dest: scratch.path().to_path_buf(),
                already_migrated: false,
                after_rollback: None,
                scratch: Some(scratch),
            }),
            // `scratch` is dropped here: the failed copy is removed.
            Err(reason) => anyhow::bail!(
                "disposable environment refused, nothing started (the real source is never \
                 served in a disposable run): {reason}"
            ),
        };
    }

    if req.rollback {
        if let Some(dest) = req.configured_dest.as_deref() {
            verifier_retour_default(dest, migrator).await?;
        }
        return Ok(StartupOutcome::StayOnSource {
            reason: "rollback demanded by configuration — staying on the source".into(),
        });
    }

    let Some(dest) = req.configured_dest.clone() else {
        anyhow::bail!(
            "storage migration refused: no target directory configured for '{}' \
             (storage.obrain_path)",
            req.target
        );
    };
    // A migrated target needs no lock and no write access to its parent: the
    // marker is read first, so `serve` and `sync` started together on a migrated
    // target both start. It is read AGAIN under the lock below, because another
    // process may finish its migration while this one waits for the lock.
    if read_marker(&dest, DONE_MARKER)?.is_some() {
        return served(dest);
    }
    let _lock = MigrationLock::acquire(&dest)?;
    if read_marker(&dest, DONE_MARKER)?.is_some() {
        return served(dest);
    }
    if holds_anything(&dest)? {
        anyhow::bail!(
            "storage migration refused: the target {} already holds data but carries no \
             {DONE_MARKER} (an interrupted or unverified copy, or another base). PO neither \
             overwrites it nor falls back on the source silently. {}",
            dest.display(),
            marker_remedy(&dest)
        );
    }
    let stay = |reason: String| Ok(StartupOutcome::StayOnSource { reason });
    if let Some(left) = unfinished_copy(&dest)? {
        return stay(format!(
            "an earlier copy stopped before it was whole, and {} is what it wrote. PO deletes nothing that \
             another start wrote: delete that directory, then restart to copy again",
            left.display()
        ));
    }
    let place = place_of(&dest)?;
    if is_mounted(&place).with_context(|| format!("reading {}", place.display()))? {
        return stay(format!(
            "a file system is mounted on {}: a copy made beside it cannot take its place. Name a \
             directory inside it (storage.obrain_path)",
            place.display()
        ));
    }
    let src = match read_source(req, migrator).await {
        Ok(src) => src,
        Err(reason) => return stay(format!("{reason} — nothing was copied")),
    };
    let copy = beside(&place, COPY_SUFFIX);
    if let Err(e) = std::fs::create_dir(&copy) {
        return stay(format!("cannot copy into {}: {e}", copy.display()));
    }
    let way = (req.source.as_str(), req.target.as_str());
    let made = copy_and_verify(req, &src, &copy, migrator).await;
    let made = made.and_then(|()| {
        write_marker(&copy, DONE_MARKER, way, (&src, None)).map_err(|e| {
            format!("verified, but {DONE_MARKER} could not be written there: {e:#}")
        })?;
        // Whole or not at all: the system puts it in the place of a directory that is absent or empty,
        // and refuses one that holds anything.
        std::fs::rename(&copy, &place)
            .map_err(|e| format!("the copy cannot become {}: {e}", place.display()))
    });
    if let Err(reason) = made {
        // This start made it and nothing serves it; left there, it could fill the disk of the source.
        let removed = match std::fs::remove_dir_all(&copy) {
            Ok(()) => "what this copy wrote is removed, so the next start copies again".to_string(),
            Err(e) => format!(
                "what this copy wrote could NOT be removed ({e}): delete {}, then restart to copy again",
                copy.display()
            ),
        };
        return stay(format!("{reason} — {removed}"));
    }
    let parent = place.parent().unwrap_or(&place);
    sync_dir(parent).with_context(|| {
        format!(
            "the copy is at {}, but the disk did not confirm it: restart",
            place.display()
        )
    })?;
    Ok(StartupOutcome::ServeTarget {
        dest,
        already_migrated: false,
        after_rollback: None,
        scratch: None,
    })
}

/// Whether `from` was given back already. A source that is not the one that was given it is refused: PO would
/// serve it without what `from` held.
async fn given_already(from: &Path, migrator: &dyn Migrator) -> anyhow::Result<bool> {
    use anyhow::Context;
    let Some(marker) = read_marker(from, RETURNED_MARKER)? else {
        return Ok(false);
    };
    refuse_interrupted_switch(from)?;
    let here = migrator.was_given_here(&marker["given_to"]).await;
    here.with_context(|| {
        format!(
            "storage way back refused: {} was given back already, on {}, and not to what is named \
             now. Name the Neo4j and the Meilisearch that have it. Preserve {} and both databases",
            from.display(),
            marker["verified_at"].as_str().unwrap_or("an unknown date"),
            from.join(RETURNED_MARKER).display()
        )
    })?;
    Ok(true)
}

/// The way back: all that the target `from` holds is given to the source, which must be empty, and
/// verified there; then `from` is marked ([`RETURNED_MARKER`]), and served no more. One that was
/// given back to this source already is left alone.
///
/// Nothing of `from` changes before the marker, so a way back that fails can be tried again, once the
/// source is emptied of what it wrote there. The caller holds `_held` until the source is built.
pub async fn run_return(
    from: &Path,
    migrator: &dyn Migrator,
    _held: &ReadOnlyScope,
) -> anyhow::Result<()> {
    use anyhow::Context;
    if given_already(from, migrator).await? {
        return Ok(());
    }
    anyhow::ensure!(
        holds_anything(from)?,
        "storage way back refused: {} holds no base to give back",
        from.display()
    );
    let _lock = MigrationLock::acquire(from)?;
    refuse_interrupted_switch(from)?;
    if given_already(from, migrator).await? {
        return Ok(());
    }
    let given = migrator.give_back(from).await.with_context(|| {
        format!(
            "storage way back failed: {} is as it was, and can be served or given back again; what \
             was written in the source must be emptied first",
            from.display()
        )
    })?;
    let given = (&given.counts, Some(&given.to));
    write_marker(from, RETURNED_MARKER, ("obrain", "default"), given).with_context(|| {
        format!(
            "all was given back and verified, but {} could not be marked with {RETURNED_MARKER}",
            from.display()
        )
    })
}

/// Only a reconciled target can be served after an earlier switch.
fn served(dest: PathBuf) -> anyhow::Result<StartupOutcome> {
    refuse_returned(&dest)?;
    Ok(StartupOutcome::ServeTarget {
        dest,
        already_migrated: true,
        after_rollback: None,
        scratch: None,
    })
}

/// A short, bounded summary of the mismatches for the logged reason.
fn summarize(mismatches: &[TypeMismatch]) -> String {
    const MAX: usize = 5;
    let mut parts: Vec<String> = mismatches.iter().take(MAX).map(|m| m.to_string()).collect();
    if mismatches.len() > MAX {
        parts.push(format!("… and {} more", mismatches.len() - MAX));
    }
    parts.join("; ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(nodes: &[(&str, usize)], rels: &[(&str, usize)]) -> PerTypeCounts {
        PerTypeCounts {
            nodes: nodes.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
            relationships: rels.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
        }
    }

    #[test]
    fn identical_counts_verify_clean() {
        let a = counts(&[("Project", 3), ("Note", 7)], &[("LINKED_TO", 4)]);
        let b = a.clone();
        assert!(verify_by_type(&a, &b).is_empty());
    }

    #[test]
    fn a_count_difference_is_named_per_type() {
        let a = counts(&[("Project", 3)], &[("LINKED_TO", 4)]);
        let b = counts(&[("Project", 2)], &[("LINKED_TO", 4)]);
        let m = verify_by_type(&a, &b);
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].kind, "node");
        assert_eq!(m[0].type_name, "Project");
        assert_eq!(m[0].source, 3);
        assert_eq!(m[0].target, 2);
    }

    #[test]
    fn a_type_missing_on_one_side_is_a_mismatch() {
        let a = counts(&[("Project", 3)], &[("LINKED_TO", 4)]);
        let b = counts(
            &[("Project", 3), ("Note", 1)],
            &[("LINKED_TO", 4), ("DEPENDS_ON", 2)],
        );
        let m = verify_by_type(&a, &b);
        assert_eq!(m.len(), 2, "{m:?}");
        assert!(m
            .iter()
            .any(|x| x.kind == "node" && x.type_name == "Note" && x.source == 0));
        assert!(m
            .iter()
            .any(|x| x.kind == "relationship" && x.type_name == "DEPENDS_ON" && x.source == 0));
    }

    #[test]
    fn is_empty_means_no_type_at_all() {
        assert!(PerTypeCounts::default().is_empty());
        assert!(!counts(&[("Project", 1)], &[]).is_empty());
        assert!(!counts(&[], &[("LINKED_TO", 1)]).is_empty());
    }

    fn flip() -> MigrationDecision {
        MigrationDecision::Flip {
            source: "default".into(),
            target: "obrain".into(),
        }
    }

    #[test]
    fn decide_flips_only_on_a_completed_clean_verification() {
        assert_eq!(
            decide("default", "obrain", false, &Verification::Done(vec![])),
            flip()
        );
    }

    #[test]
    fn decide_never_flips_without_a_verification() {
        match decide(
            "default",
            "obrain",
            false,
            &Verification::NotRun("x".into()),
        ) {
            MigrationDecision::StayOnSource { reason, .. } => {
                assert!(reason.contains("did not run"), "{reason}")
            }
            other => panic!("expected StayOnSource, got {other:?}"),
        }
    }

    #[test]
    fn decide_stays_on_source_on_a_mismatch_and_names_it() {
        let m = vec![TypeMismatch {
            kind: "node",
            type_name: "Project".into(),
            source: 3,
            target: 2,
        }];
        match decide("default", "obrain", false, &Verification::Done(m)) {
            MigrationDecision::StayOnSource { source, reason, .. } => {
                assert_eq!(source, "default");
                assert!(reason.contains("Project"), "{reason}");
                assert!(reason.contains('3'), "{reason}");
            }
            other => panic!("expected StayOnSource, got {other:?}"),
        }
    }

    #[test]
    fn decide_rollback_wins_over_a_clean_verification() {
        assert!(matches!(
            decide("default", "obrain", true, &Verification::Done(vec![])),
            MigrationDecision::StayOnSource { .. }
        ));
    }

    // ── The startup run, over a scripted migrator ──────────────────────────

    /// A scripted migrator over in-memory "stores": `src` is the source's
    /// counts; `copy` writes the copied counts into `dest` (minus one Project
    /// when `lose`, plus one stray node when `extra`); every `dest` it copied
    /// into is recorded. It checks that it always runs under its gate.
    struct Fake {
        gate: ReadOnlyGate,
        src: PerTypeCounts,
        lose: bool,
        extra: bool,
        fail_repair: bool,
        repaired: std::sync::atomic::AtomicUsize,
        fail_copy: bool,
        fail_complete: bool,
        fail_give_back: bool,
        given_back: std::sync::Mutex<Vec<PathBuf>>,
        /// The name of the source.
        is: &'static str,
        /// The source's counts move during the copy (an external writer).
        drift: bool,
        reads: std::sync::atomic::AtomicUsize,
        /// The target: while a copy is made, its lock is held and it holds nothing.
        target: Option<PathBuf>,
        /// What someone else does in the target meanwhile.
        meanwhile: fn(&Path),
        copied_into: std::sync::Mutex<Vec<PathBuf>>,
    }
    impl Fake {
        fn new(gate: &ReadOnlyGate, src: PerTypeCounts) -> Self {
            Self {
                gate: gate.clone(),
                src,
                lose: false,
                extra: false,
                fail_repair: false,
                repaired: Default::default(),
                fail_copy: false,
                fail_complete: false,
                fail_give_back: false,
                given_back: Default::default(),
                is: "one",
                drift: false,
                reads: Default::default(),
                target: None,
                meanwhile: |_| {},
                copied_into: Default::default(),
            }
        }
        fn copies(&self) -> usize {
            self.copied_into.lock().unwrap().len()
        }
    }
    #[async_trait::async_trait]
    impl Migrator for Fake {
        async fn repair_source(&self) -> anyhow::Result<()> {
            assert!(self.gate.is_read_only(), "the repair is before any request");
            let repaired = &self.repaired;
            let before = repaired.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            assert!(self.copies() <= before, "what is copied is repaired");
            anyhow::ensure!(!self.fail_repair, "2026-11-some-repair: no space left");
            Ok(())
        }
        async fn source_counts(&self) -> anyhow::Result<PerTypeCounts> {
            assert!(
                self.gate.is_read_only(),
                "the source must be read under the gate"
            );
            let mut c = self.src.clone();
            // The first read is the start of the copy; later ones come after it.
            if self.drift && self.reads.fetch_add(1, std::sync::atomic::Ordering::SeqCst) > 0 {
                *c.nodes.get_mut("Note").unwrap() += 1;
            }
            Ok(c)
        }
        async fn copy(&self, dest: &Path) -> anyhow::Result<()> {
            assert!(self.gate.is_read_only(), "the copy must run under the gate");
            self.copied_into.lock().unwrap().push(dest.to_path_buf());
            if let Some(target) = &self.target {
                let err = MigrationLock::acquire(target)
                    .expect_err("the migration lock must be held DURING the copy")
                    .to_string();
                assert!(err.contains("another process is migrating"), "{err}");
                assert!(
                    !holds_anything(target).unwrap(),
                    "it is made somewhere else"
                );
                (self.meanwhile)(target);
            }
            if self.fail_copy {
                anyhow::bail!("disk full");
            }
            let mut c = self.src.clone();
            if self.lose {
                *c.nodes.get_mut("Project").unwrap() -= 1;
            }
            if self.extra {
                c.nodes.insert("Stray".into(), 1);
            }
            std::fs::write(dest.join("nodes"), serde_json::to_string(&c.nodes)?)?;
            std::fs::write(dest.join("rels"), serde_json::to_string(&c.relationships)?)?;
            Ok(())
        }
        async fn target_counts(&self, dest: &Path) -> anyhow::Result<PerTypeCounts> {
            Ok(PerTypeCounts {
                nodes: serde_json::from_str(&std::fs::read_to_string(dest.join("nodes"))?)?,
                relationships: serde_json::from_str(&std::fs::read_to_string(dest.join("rels"))?)?,
            })
        }
        async fn complete(&self, dest: &Path) -> anyhow::Result<()> {
            assert!(self.gate.is_read_only(), "nobody writes meanwhile");
            assert!(!dest.join(DONE_MARKER).exists(), "it is not served yet");
            anyhow::ensure!(!self.fail_complete, "no room left");
            Ok(std::fs::write(dest.join("completed"), "")?)
        }
        async fn was_given_here(&self, to: &serde_json::Value) -> anyhow::Result<()> {
            anyhow::ensure!(to == self.is, "this is {}, that was {to}", self.is);
            Ok(())
        }
        async fn give_back(&self, from: &Path) -> anyhow::Result<GivenBack> {
            assert!(self.gate.is_read_only(), "nobody writes meanwhile");
            assert!(MigrationLock::acquire(from).is_err(), "nor migrates");
            self.given_back.lock().unwrap().push(from.to_path_buf());
            anyhow::ensure!(!self.fail_give_back, "that Neo4j holds 3 nodes");
            Ok(GivenBack {
                counts: self.src.clone(),
                to: self.is.into(),
            })
        }
    }

    fn data() -> PerTypeCounts {
        counts(&[("Project", 3), ("Note", 7)], &[("LINKED_TO", 4)])
    }

    fn request(dest: &Path) -> MigrationRequest {
        MigrationRequest {
            source: "default".into(),
            target: "obrain".into(),
            rollback: false,
            disposable: false,
            configured_dest: Some(dest.to_path_buf()),
        }
    }

    /// The lock of the target named `base`, which stays.
    const LOCK: &str = ".base.po-migration.lock";

    fn all_in(dir: &Path) -> Vec<String> {
        let names = std::fs::read_dir(dir).unwrap();
        let mut names: Vec<_> = names
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort_unstable();
        names
    }

    fn stay_reason(o: StartupOutcome) -> String {
        match o {
            StartupOutcome::StayOnSource { reason } => reason,
            other => panic!("expected StayOnSource, got {other:?}"),
        }
    }

    fn a_base(root: &Path) -> PathBuf {
        let base = root.join("base");
        std::fs::create_dir(&base).unwrap();
        std::fs::write(base.join("substrate.meta"), "a base").unwrap();
        base
    }

    /// What was written since the switch goes back once; the base stays, and is served no more.
    #[tokio::test]
    async fn a_base_is_given_back_once_and_served_no_more() {
        let (gate, root) = (ReadOnlyGate::new(), tempfile::tempdir().unwrap());
        let base = a_base(root.path());
        let (fake, held) = (Fake::new(&gate, data()), gate.enter());
        let refused = format!(
            "{:#}",
            verifier_retour_default(&base, &fake).await.unwrap_err()
        );
        assert!(refused.contains("storage.migration.from"), "{refused}");
        refuse_returned(&base).unwrap();
        for _ in 0..2 {
            run_return(&base, &fake, &held).await.unwrap();
        }
        assert_eq!(
            *fake.given_back.lock().unwrap(),
            std::slice::from_ref(&base)
        );
        let marker = read_marker(&base, RETURNED_MARKER).unwrap().unwrap();
        assert_eq!(
            (&marker["source"], &marker["nodes"]["Note"]),
            (&"obrain".into(), &7.into())
        );
        assert!(base.join("substrate.meta").exists());
        verifier_retour_default(&base, &fake).await.unwrap();
        let refused = refuse_returned(&base).unwrap_err().to_string();
        assert!(refused.contains("given back to Neo4j"), "{refused}");
    }

    /// What was given to one source is not in another, which would be served without it.
    #[tokio::test]
    async fn a_base_that_was_given_back_elsewhere_is_a_named_refusal() {
        let (gate, root) = (ReadOnlyGate::new(), tempfile::tempdir().unwrap());
        let base = a_base(root.path());
        let (mut fake, held) = (Fake::new(&gate, data()), gate.enter());
        run_return(&base, &fake, &held).await.unwrap();
        let marker = std::fs::read(base.join(RETURNED_MARKER)).unwrap();
        fake.is = "another";
        let restart = verifier_retour_default(&base, &fake).await.unwrap_err();
        assert!(
            format!("{restart:#}").contains("this is another"),
            "{restart:#}"
        );
        let refused = format!("{:#}", run_return(&base, &fake, &held).await.unwrap_err());
        assert!(
            refused.contains("this is another") && refused.contains(RETURNED_MARKER),
            "{refused}"
        );
        assert_eq!(fake.given_back.lock().unwrap().len(), 1);
        assert_eq!(std::fs::read(base.join(RETURNED_MARKER)).unwrap(), marker);
        fake.is = "one";
        run_return(&base, &fake, &held).await.unwrap();
        assert_eq!(fake.given_back.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn a_way_back_that_fails_leaves_the_base_as_it_was() {
        let (gate, root) = (ReadOnlyGate::new(), tempfile::tempdir().unwrap());
        let base = a_base(root.path());
        let (mut fake, held) = (Fake::new(&gate, data()), gate.enter());
        fake.fail_give_back = true;
        let failed = format!("{:#}", run_return(&base, &fake, &held).await.unwrap_err());
        assert!(
            failed.contains("holds 3 nodes") && failed.contains("emptied first"),
            "{failed}"
        );
        assert_eq!(std::fs::read_dir(&base).unwrap().count(), 1);
        refuse_returned(&base).unwrap();
        fake.fail_give_back = false;
        run_return(&base, &fake, &held).await.unwrap();
        assert!(refuse_returned(&base).is_err());
    }

    #[tokio::test]
    async fn nothing_is_given_back_of_what_is_not_a_base() {
        let (gate, root) = (ReadOnlyGate::new(), tempfile::tempdir().unwrap());
        let (fake, held) = (Fake::new(&gate, data()), gate.enter());
        let (absent, empty) = (root.path().join("absent/base"), root.path().join("empty"));
        std::fs::create_dir(&empty).unwrap();
        for base in [&absent, &empty] {
            let refused = run_return(base, &fake, &held)
                .await
                .unwrap_err()
                .to_string();
            assert!(refused.contains("holds no base"), "{refused}");
        }
        assert!(
            !root.path().join("absent").exists(),
            "nothing is created there"
        );

        let base = a_base(root.path());
        std::fs::write(base.join(RETURNED_MARKER), "").unwrap();
        let answers = [
            run_return(&base, &fake, &held).await,
            verifier_retour_default(&base, &fake).await,
            refuse_returned(&base),
        ];
        for refused in answers.map(|answer| answer.unwrap_err().to_string()) {
            assert!(refused.contains("is invalid (empty file)"), "{refused}");
            assert!(refused.contains("preserve"), "{refused}");
        }
        assert!(fake.given_back.lock().unwrap().is_empty());
    }

    /// DEFECT C. The copy faithfully holds what it read at the start, so the
    /// target matches the FIRST source counts; only the re-read after the copy
    /// shows the source moved.
    #[tokio::test]
    async fn a_source_whose_counts_moved_during_the_copy_is_refused_and_cleaned() {
        let gate = ReadOnlyGate::new();
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("base");
        let mut m = Fake::new(&gate, data());
        m.drift = true;
        let scope = gate.enter();
        let reason = stay_reason(
            run_startup_migration(&request(&dest), &m, &scope)
                .await
                .unwrap(),
        );
        assert!(
            reason.contains("source changed during the copy"),
            "{reason}"
        );
        assert!(reason.contains("Note"), "the type is named: {reason}");
        assert_eq!(all_in(dir.path()), [LOCK], "the copy was removed");
    }

    #[tokio::test]
    async fn parity_serves_the_target_and_marks_it_after_the_verification() {
        let gate = ReadOnlyGate::new();
        let root = tempfile::tempdir().unwrap();
        let dest = root.path().join("base");
        let ro = gate.enter();
        let fake = Fake::new(&gate, data());
        let o = run_startup_migration(&request(&dest), &fake, &ro)
            .await
            .unwrap();
        assert!(
            matches!(&o, StartupOutcome::ServeTarget { dest: d, already_migrated: false, scratch: None, .. } if *d == dest),
            "{o:?}"
        );
        assert_eq!(fake.copies(), 1);
        assert_eq!(
            fake.copied_into.lock().unwrap()[0],
            beside(&dest, COPY_SUFFIX)
        );
        assert_eq!(all_in(root.path()), [LOCK, "base"]);
        let marker: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dest.join(DONE_MARKER)).unwrap()).unwrap();
        assert_eq!(marker["nodes"]["Project"], 3, "{marker}");
        assert!(dest.join("completed").exists());
    }

    /// Regression (HIGH): `from: default` is permanent configuration, so every
    /// restart used to copy again into the obrain base already in service.
    #[tokio::test]
    async fn a_second_start_serves_the_marked_target_without_copying_again() {
        let gate = ReadOnlyGate::new();
        let root = tempfile::tempdir().unwrap();
        let dest = root.path().join("base");
        {
            let ro = gate.enter();
            run_startup_migration(&request(&dest), &Fake::new(&gate, data()), &ro)
                .await
                .unwrap();
        }
        // The target lives on: writes made since the switch.
        std::fs::write(dest.join("written-since"), "x").unwrap();
        let ro = gate.enter();
        let again = Fake::new(&gate, data());
        let o = run_startup_migration(&request(&dest), &again, &ro)
            .await
            .unwrap();
        assert!(
            matches!(
                o,
                StartupOutcome::ServeTarget {
                    already_migrated: true,
                    ..
                }
            ),
            "{o:?}"
        );
        assert_eq!(again.copies(), 0, "a migrated target is never copied over");
        assert!(dest.join("written-since").exists());
    }

    #[tokio::test]
    async fn a_target_holding_data_without_the_marker_is_a_named_refusal() {
        let gate = ReadOnlyGate::new();
        let root = tempfile::tempdir().unwrap();
        let dest = root.path().join("base");
        std::fs::create_dir_all(&dest).unwrap();
        std::fs::write(dest.join("substrate.meta"), "someone else's").unwrap();
        let ro = gate.enter();
        let fake = Fake::new(&gate, data());
        let err = run_startup_migration(&request(&dest), &fake, &ro)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("already holds data") && err.contains(DONE_MARKER),
            "{err}"
        );
        // It says exactly what to do (a supervisor restarts the process, so the
        // refusal repeats until the operator acts).
        assert!(
            err.contains("preserve")
                && err.contains(&dest.display().to_string())
                && err.contains("new empty directory"),
            "{err}"
        );
        assert_eq!(fake.copies(), 0, "never overwritten");
        assert_eq!(
            std::fs::read_to_string(dest.join("substrate.meta")).unwrap(),
            "someone else's"
        );
    }

    #[tokio::test]
    async fn a_parity_gap_stays_on_the_source_says_why_and_writes_no_marker() {
        let gate = ReadOnlyGate::new();
        let root = tempfile::tempdir().unwrap();
        let dest = root.path().join("base");
        let ro = gate.enter();
        let mut fake = Fake::new(&gate, data());
        fake.lose = true;
        let reason = stay_reason(
            run_startup_migration(&request(&dest), &fake, &ro)
                .await
                .unwrap(),
        );
        assert!(
            reason.contains("Project") && reason.contains("source 3 vs target 2"),
            "{reason}"
        );
        assert!(!dest.join(DONE_MARKER).exists(), "no marker without parity");
    }

    #[tokio::test]
    async fn a_copy_error_and_a_missing_migrator_stay_on_the_source() {
        let gate = ReadOnlyGate::new();
        let root = tempfile::tempdir().unwrap();
        let ro = gate.enter();
        let mut fake = Fake::new(&gate, data());
        fake.fail_copy = true;
        let reason = stay_reason(
            run_startup_migration(&request(&root.path().join("a")), &fake, &ro)
                .await
                .unwrap(),
        );
        assert!(reason.contains("disk full"), "{reason}");
        let reason = stay_reason(
            run_startup_migration(&request(&root.path().join("b")), &NoMigrator, &ro)
                .await
                .unwrap(),
        );
        assert!(reason.contains("no migrator"), "{reason}");
    }

    /// A copy that would be served without what the source kept beside its graph is not
    /// served: the source stays, and the next start copies again.
    #[tokio::test]
    async fn a_copy_that_cannot_be_completed_stays_on_the_source() {
        let gate = ReadOnlyGate::new();
        let root = tempfile::tempdir().unwrap();
        let dest = root.path().join("base");
        let ro = gate.enter();
        let mut fake = Fake::new(&gate, data());
        fake.fail_complete = true;
        let run = run_startup_migration(&request(&dest), &fake, &ro).await;
        let reason = stay_reason(run.unwrap());
        assert!(reason.contains("no room left"), "{reason}");
        assert_eq!(all_in(root.path()), [LOCK], "what it wrote is removed");
        fake.fail_complete = false;
        let run = run_startup_migration(&request(&dest), &fake, &ro).await;
        assert!(matches!(run.unwrap(), StartupOutcome::ServeTarget { .. }));
    }

    /// Regression (MEDIUM): an empty source used to switch to a target that
    /// was never copied nor read back.
    #[tokio::test]
    async fn an_empty_source_still_copies_and_verifies_the_target() {
        let gate = ReadOnlyGate::new();
        let root = tempfile::tempdir().unwrap();
        let ro = gate.enter();
        // A target that does not read back empty: refused.
        let mut fake = Fake::new(&gate, PerTypeCounts::default());
        fake.extra = true;
        let reason = stay_reason(
            run_startup_migration(&request(&root.path().join("a")), &fake, &ro)
                .await
                .unwrap(),
        );
        assert!(reason.contains("Stray"), "{reason}");
        // A target that reads back empty too: served, after a real copy.
        let fake = Fake::new(&gate, PerTypeCounts::default());
        let o = run_startup_migration(&request(&root.path().join("b")), &fake, &ro)
            .await
            .unwrap();
        assert!(matches!(o, StartupOutcome::ServeTarget { .. }), "{o:?}");
        assert_eq!(fake.copies(), 1, "the empty source was copied and verified");
    }

    /// Regression (MEDIUM, plausible): two processes (`serve` and `orchestrator
    /// sync`) used to be able to copy into the same target at once.
    #[tokio::test]
    async fn a_migration_already_running_elsewhere_is_a_named_refusal() {
        let gate = ReadOnlyGate::new();
        let root = tempfile::tempdir().unwrap();
        let dest = root.path().join("base");
        // Another open file description holding the lock = another process.
        let other = MigrationLock::acquire(&dest).unwrap();
        assert!(
            !other.path().starts_with(&dest),
            "the lock is never inside the target"
        );
        let ro = gate.enter();
        let fake = Fake::new(&gate, data());
        let err = run_startup_migration(&request(&dest), &fake, &ro)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("another process is migrating"), "{err}");
        assert_eq!(fake.copies(), 0);
        drop(other);
        run_startup_migration(&request(&dest), &fake, &ro)
            .await
            .unwrap();
        assert_eq!(fake.copies(), 1, "once released, the migration runs");
    }

    #[tokio::test]
    async fn rollback_refuses_a_migrated_target_without_creating_a_trace() {
        let gate = ReadOnlyGate::new();
        let root = tempfile::tempdir().unwrap();
        let dest = root.path().join("base");
        {
            let ro = gate.enter();
            run_startup_migration(&request(&dest), &Fake::new(&gate, data()), &ro)
                .await
                .unwrap();
        }
        let mut req = request(&dest);
        req.rollback = true;
        let ro = gate.enter();
        let fake = Fake::new(&gate, data());
        let err = run_startup_migration(&req, &fake, &ro).await.unwrap_err();
        assert!(
            err.to_string().contains("storage rollback refused"),
            "{err:#}"
        );
        assert!(!dest.join(ROLLBACK_MARKER).exists());
        assert_eq!(fake.copies(), 0);
    }

    #[tokio::test]
    async fn disposable_copies_into_a_scratch_dir_removed_with_it() {
        let gate = ReadOnlyGate::new();
        let root = tempfile::tempdir().unwrap();
        let configured = root.path().join("base");
        let mut req = request(&configured);
        req.disposable = true;
        let ro = gate.enter();
        let fake = Fake::new(&gate, data());
        let o = run_startup_migration(&req, &fake, &ro).await.unwrap();
        let StartupOutcome::ServeTarget {
            dest,
            scratch: Some(scratch),
            ..
        } = o
        else {
            panic!("expected a disposable ServeTarget, got {o:?}")
        };
        assert_eq!(dest, scratch.path());
        assert_ne!(dest, configured, "never the configured target");
        assert!(
            dest.join("nodes").exists(),
            "the copy landed in the scratch"
        );
        assert!(!configured.exists(), "the configured target is untouched");
        drop(scratch);
        assert!(!dest.exists(), "the scratch is removed with its owner");
    }

    /// Regression (HIGH): a disposable run that failed used to start on the
    /// REAL source with writes open. Every failure is now a refusal, and the
    /// scratch copy is removed.
    #[tokio::test]
    async fn every_disposable_failure_is_a_refusal_and_leaves_no_scratch() {
        let gate = ReadOnlyGate::new();
        let root = tempfile::tempdir().unwrap();
        let ro = gate.enter();
        let mut req = request(&root.path().join("base"));
        req.disposable = true;

        let mut gap = Fake::new(&gate, data());
        gap.lose = true;
        let mut broken = Fake::new(&gate, data());
        broken.fail_copy = true;
        for (name, m) in [
            ("gap", &gap as &dyn Migrator),
            ("copy error", &broken as &dyn Migrator),
        ] {
            let err = run_startup_migration(&req, m, &ro)
                .await
                .expect_err(name)
                .to_string();
            assert!(
                err.contains("disposable environment refused"),
                "{name}: {err}"
            );
        }
        for scratch in gap
            .copied_into
            .lock()
            .unwrap()
            .iter()
            .chain(broken.copied_into.lock().unwrap().iter())
        {
            assert!(
                !scratch.exists(),
                "scratch {} left behind",
                scratch.display()
            );
        }
        let err = run_startup_migration(&req, &NoMigrator, &ro)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("no migrator"), "{err}");

        req.rollback = true;
        let err = run_startup_migration(&req, &Fake::new(&gate, data()), &ro)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("never starts on the real source"), "{err}");
    }

    #[test]
    fn a_scope_lowers_its_gate_on_drop_and_on_panic_and_gates_are_independent() {
        let gate = ReadOnlyGate::new();
        let other = ReadOnlyGate::new();
        {
            let _a = gate.enter();
            let _b = gate.enter();
            assert!(gate.is_read_only());
            assert!(!other.is_read_only(), "a private gate is not shared");
        }
        assert!(!gate.is_read_only());
        let g = gate.clone();
        let _ = std::panic::catch_unwind(move || {
            let _s = g.enter();
            panic!("boom");
        });
        assert!(!gate.is_read_only(), "a panic lowers the gate too");
    }

    // ── Review round 3 ─────────────────────────────────────────────────────

    /// The migration lock is held for the whole copy: a second process is
    /// refused DURING `copy`, and the lock is free again afterwards.
    #[tokio::test]
    async fn the_lock_is_held_during_the_copy_and_released_after() {
        let gate = ReadOnlyGate::new();
        let root = tempfile::tempdir().unwrap();
        let dest = root.path().join("base");
        let ro = gate.enter();
        let mut fake = Fake::new(&gate, data());
        fake.target = Some(dest.clone());
        run_startup_migration(&request(&dest), &fake, &ro)
            .await
            .unwrap();
        assert_eq!(fake.copies(), 1);
        MigrationLock::acquire(&dest).expect("released after the migration");
    }

    async fn migrated(gate: &ReadOnlyGate, dest: &Path) {
        let ro = gate.enter();
        run_startup_migration(&request(dest), &Fake::new(gate, data()), &ro)
            .await
            .unwrap();
    }

    /// The source is repaired before it is copied, once. A repair that fails leaves PO on the source, with
    /// nothing copied; a disposable copy, whose source may be served elsewhere, repairs nothing.
    #[tokio::test]
    async fn the_source_is_repaired_before_its_copy_and_only_then() {
        use std::sync::atomic::Ordering;
        let gate = ReadOnlyGate::new();
        let root = tempfile::tempdir().unwrap();
        let dest = root.path().join("base");

        let mut fake = Fake::new(&gate, data());
        fake.fail_repair = true;
        let ro = gate.enter();
        let stayed = run_startup_migration(&request(&dest), &fake, &ro).await;
        let StartupOutcome::StayOnSource { reason } = stayed.unwrap() else {
            panic!("a source that is not repaired is not left");
        };
        assert!(
            reason.contains("2026-11-some-repair: no space left"),
            "{reason}"
        );
        assert_eq!(fake.copies(), 0);
        assert!(!holds_anything(&dest).unwrap());

        fake.fail_repair = false;
        for already in [false, true] {
            let served = run_startup_migration(&request(&dest), &fake, &ro).await;
            assert!(matches!(served.unwrap(),
                StartupOutcome::ServeTarget { already_migrated, .. } if already_migrated == already));
            assert_eq!(
                fake.repaired.load(Ordering::SeqCst),
                2,
                "with the one that failed"
            );
        }

        let fake = Fake::new(&gate, data());
        let disposable = MigrationRequest {
            disposable: true,
            ..request(&dest)
        };
        run_startup_migration(&disposable, &fake, &ro)
            .await
            .unwrap();
        assert_eq!(
            (fake.copies(), fake.repaired.load(Ordering::SeqCst)),
            (1, 0)
        );
    }

    /// Restores the permissions of a directory when dropped (so the temp dir
    /// can be removed even when an assertion fails).
    struct Perms(PathBuf);
    impl Drop for Perms {
        fn drop(&mut self) {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o755));
        }
    }

    /// Regression: the lock was taken before the marker was looked at, so a
    /// read-only parent refused a target that needed no migration at all.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_marked_target_in_a_read_only_parent_starts() {
        use std::os::unix::fs::PermissionsExt;
        let gate = ReadOnlyGate::new();
        let root = tempfile::tempdir().unwrap();
        let parent = root.path().join("parent");
        let dest = parent.join("base");
        migrated(&gate, &dest).await;
        let _restore = Perms(parent.clone());
        std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o555)).unwrap();
        let _ = std::fs::remove_file(MigrationLock::path_for(&dest));

        let ro = gate.enter();
        let again = Fake::new(&gate, data());
        let o = run_startup_migration(&request(&dest), &again, &ro)
            .await
            .unwrap();
        assert!(
            matches!(
                o,
                StartupOutcome::ServeTarget {
                    already_migrated: true,
                    ..
                }
            ),
            "{o:?}"
        );
        assert_eq!(again.copies(), 0);
    }

    /// Regression: `serve` and `sync` started together on a migrated target got
    /// a false "another process is migrating".
    #[tokio::test]
    async fn two_concurrent_starts_on_a_marked_target_both_succeed() {
        let gate = ReadOnlyGate::new();
        let root = tempfile::tempdir().unwrap();
        let dest = root.path().join("base");
        migrated(&gate, &dest).await;
        // Even while a lock is held on it (another process mid-check).
        let _held = MigrationLock::acquire(&dest).unwrap();
        let (ro_a, ro_b) = (gate.enter(), gate.enter());
        let (fa, fb) = (Fake::new(&gate, data()), Fake::new(&gate, data()));
        let req = request(&dest);
        let (a, b) = tokio::join!(
            run_startup_migration(&req, &fa, &ro_a),
            run_startup_migration(&req, &fb, &ro_b)
        );
        for o in [a.unwrap(), b.unwrap()] {
            assert!(
                matches!(
                    o,
                    StartupOutcome::ServeTarget {
                        already_migrated: true,
                        ..
                    }
                ),
                "{o:?}"
            );
        }
        assert_eq!(fa.copies() + fb.copies(), 0);
    }

    /// The marker is durable evidence, not a name: an empty or foreign file is
    /// a named refusal, never "migrated", and a valid one carries the verified
    /// counts.
    #[tokio::test]
    async fn an_empty_or_unreadable_marker_is_a_named_refusal_not_a_migrated_target() {
        let gate = ReadOnlyGate::new();
        let root = tempfile::tempdir().unwrap();
        let dest = root.path().join("base");
        migrated(&gate, &dest).await;
        let marker = read_marker(&dest, DONE_MARKER)
            .unwrap()
            .expect("valid marker");
        assert_eq!(marker["version"], 2);
        assert_eq!(marker["nodes"]["Note"], 7);
        assert_eq!(marker["relationships"]["LINKED_TO"], 4);

        for (why, body) in [
            ("empty", ""),
            ("not json", "garbage"),
            (
                "foreign version",
                r#"{"version":99,"nodes":{},"relationships":{}}"#,
            ),
            ("no counts", r#"{"version":2}"#),
            (
                "a copy that cut its dates",
                r#"{"version":1,"nodes":{"Note":7},"relationships":{},
                    "narrowings":{"sub_microsecond_datetimes":5}}"#,
            ),
        ] {
            std::fs::write(dest.join(DONE_MARKER), body).unwrap();
            let ro = gate.enter();
            let fake = Fake::new(&gate, data());
            let err = run_startup_migration(&request(&dest), &fake, &ro)
                .await
                .expect_err(why)
                .to_string();
            assert!(
                err.contains("is invalid") && err.contains("preserve"),
                "{why}: {err}"
            );
            assert_eq!(fake.copies(), 0, "{why}: never overwritten");
        }
    }

    #[tokio::test]
    async fn legacy_or_interrupted_switches_preserve_both_sides_across_restarts() {
        let gate = ReadOnlyGate::new();
        let held = gate.enter();
        for trace in [
            ROLLBACK_MARKER,
            ".po-migration-rolled-back.tmp",
            ".po-migration-done.tmp",
            ".po-returned.tmp",
        ] {
            let root = tempfile::tempdir().unwrap();
            let base = root.path().join("base");
            migrated(&gate, &base).await;
            let fake = Fake::new(&gate, data());
            let marker = std::fs::read(base.join(DONE_MARKER)).unwrap();
            std::fs::write(base.join(trace), "2026-11-29T00:00:00Z").unwrap();
            for _ in 0..2 {
                let err = run_startup_migration(&request(&base), &fake, &held)
                    .await
                    .unwrap_err();
                assert!(format!("{err:#}").contains(trace), "{err:#}");
                assert!(verifier_retour_default(&base, &fake).await.is_err());
                assert!(refuse_returned(&base).is_err());
                assert!(run_return(&base, &fake, &held).await.is_err());
                assert_eq!(std::fs::read(base.join(DONE_MARKER)).unwrap(), marker);
                assert_eq!(
                    std::fs::read_to_string(base.join(trace)).unwrap(),
                    "2026-11-29T00:00:00Z"
                );
            }
            assert_eq!(fake.copies(), 0);
            assert!(fake.given_back.lock().unwrap().is_empty());
        }
    }

    #[tokio::test]
    async fn a_foreign_marker_cannot_switch_the_direction_or_clear_a_return() {
        let (gate, root) = (ReadOnlyGate::new(), tempfile::tempdir().unwrap());
        let base = root.path().join("base");
        migrated(&gate, &base).await;
        let fake = Fake::new(&gate, data());
        let held = gate.enter();
        let marker = read_marker(&base, DONE_MARKER).unwrap().unwrap();
        let bytes = serde_json::to_vec(&marker).unwrap();
        std::fs::write(base.join(RETURNED_MARKER), &bytes).unwrap();
        for answer in [
            verifier_retour_default(&base, &fake).await,
            run_return(&base, &fake, &held).await,
            refuse_returned(&base),
        ] {
            let error = answer.unwrap_err();
            assert!(
                error.to_string().contains("wrong migration direction"),
                "{error:#}"
            );
        }
        assert_eq!(std::fs::read(base.join(RETURNED_MARKER)).unwrap(), bytes);
        std::fs::remove_file(base.join(RETURNED_MARKER)).unwrap();
        for (field, invalid) in [
            ("verified_at", serde_json::json!("yesterday")),
            ("nodes", serde_json::json!({"Project": -1})),
            ("relationships", serde_json::json!({"LINKED_TO": "4"})),
            ("given_to", serde_json::json!("elsewhere")),
        ] {
            let mut corrupted = marker.clone();
            corrupted[field] = invalid;
            std::fs::write(base.join(DONE_MARKER), corrupted.to_string()).unwrap();
            assert!(refuse_returned(&base).is_err());
            assert!(run_startup_migration(&request(&base), &fake, &held)
                .await
                .is_err());
        }
        assert_eq!(fake.copies(), 0);
        assert!(fake.given_back.lock().unwrap().is_empty());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_link_to_a_return_marker_does_not_authorize_either_store() {
        let (gate, root) = (ReadOnlyGate::new(), tempfile::tempdir().unwrap());
        let base = a_base(root.path());
        let fake = Fake::new(&gate, data());
        let held = gate.enter();
        run_return(&base, &fake, &held).await.unwrap();
        let marker = base.join(RETURNED_MARKER);
        let other = root.path().join("elsewhere");
        std::fs::rename(&marker, &other).unwrap();
        std::os::unix::fs::symlink(&other, &marker).unwrap();
        for _ in 0..2 {
            assert!(verifier_retour_default(&base, &fake).await.is_err());
            assert!(refuse_returned(&base).is_err());
            assert!(run_return(&base, &fake, &held).await.is_err());
            assert!(marker.is_symlink());
            if other.exists() {
                std::fs::remove_file(&other).unwrap();
            }
        }
        assert_eq!(fake.given_back.lock().unwrap().len(), 1);
    }

    /// Regression (operational trap): a failed non-disposable copy left data in
    /// the target, so every later start refused — a loop under a supervisor.
    #[tokio::test]
    async fn a_failed_copy_leaves_the_target_empty_so_the_next_start_retries() {
        let gate = ReadOnlyGate::new();
        let root = tempfile::tempdir().unwrap();
        let dest = root.path().join("base");
        let ro = gate.enter();
        let mut gap = Fake::new(&gate, data());
        gap.lose = true;
        let reason = stay_reason(
            run_startup_migration(&request(&dest), &gap, &ro)
                .await
                .unwrap(),
        );
        assert!(
            reason.contains("is removed, so the next start copies again"),
            "{reason}"
        );
        assert_eq!(all_in(root.path()), [LOCK]);
        let ok = Fake::new(&gate, data());
        let o = run_startup_migration(&request(&dest), &ok, &ro)
            .await
            .unwrap();
        assert!(matches!(o, StartupOutcome::ServeTarget { .. }), "{o:?}");
    }

    /// A copy takes the place of a target that is empty, where it really is: a link that leads there stays.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_copy_takes_the_place_of_an_empty_target_through_its_link() {
        let gate = ReadOnlyGate::new();
        let root = tempfile::tempdir().unwrap();
        let (disk, link) = (root.path().join("disk"), root.path().join("link"));
        std::fs::create_dir_all(disk.join("base")).unwrap();
        std::os::unix::fs::symlink(disk.join("base"), &link).unwrap();
        migrated(&gate, &link).await;
        assert!(link.symlink_metadata().unwrap().is_symlink());
        assert!(link.join(DONE_MARKER).exists());
        assert_eq!(all_in(&disk), ["base"], "nothing is left beside it");

        let nowhere = root.path().join("nowhere");
        std::os::unix::fs::symlink(root.path().join("absent"), &nowhere).unwrap();
        let (fake, ro) = (Fake::new(&gate, data()), gate.enter());
        let refused = run_startup_migration(&request(&nowhere), &fake, &ro).await;
        let refused = refused.unwrap_err().to_string();
        assert!(refused.contains("leads nowhere"), "{refused}");
        assert_eq!(fake.copies(), 0);
    }

    /// What a start left when it was killed is not a base, even with a marker in it: it is said, kept as it is,
    /// and nothing is copied over it.
    #[tokio::test]
    async fn a_copy_that_stopped_is_neither_served_nor_removed() {
        let gate = ReadOnlyGate::new();
        let root = tempfile::tempdir().unwrap();
        let dest = root.path().join("base");
        migrated(&gate, &dest).await;
        let left = beside(&dest, COPY_SUFFIX);
        std::fs::rename(&dest, &left).unwrap();
        let held = all_in(&left);

        let (fake, ro) = (Fake::new(&gate, data()), gate.enter());
        for _ in 0..2 {
            let stayed = run_startup_migration(&request(&dest), &fake, &ro).await;
            let reason = stay_reason(stayed.unwrap());
            assert!(reason.contains(&left.display().to_string()), "{reason}");
        }
        assert_eq!((fake.copies(), all_in(&left)), (0, held));
        assert!(!dest.exists());

        std::fs::remove_dir_all(&left).unwrap();
        let served = run_startup_migration(&request(&dest), &fake, &ro).await;
        assert!(matches!(
            served.unwrap(),
            StartupOutcome::ServeTarget { .. }
        ));
    }

    /// A copy never takes the place of what came there meanwhile: PO stays on its source, and that is kept.
    #[tokio::test]
    async fn what_came_in_the_target_meanwhile_is_kept() {
        let gate = ReadOnlyGate::new();
        let root = tempfile::tempdir().unwrap();
        let dest = root.path().join("base");
        let (mut fake, ro) = (Fake::new(&gate, data()), gate.enter());
        fake.target = Some(dest.clone());
        fake.meanwhile = |target| {
            std::fs::create_dir(target).unwrap();
            std::fs::write(target.join("substrate.meta"), "of someone").unwrap();
        };
        let stayed = run_startup_migration(&request(&dest), &fake, &ro).await;
        let reason = stay_reason(stayed.unwrap());
        assert!(reason.contains("cannot become"), "{reason}");
        assert_eq!(all_in(root.path()), [LOCK, "base"]);
        let kept = std::fs::read_to_string(dest.join("substrate.meta"));
        assert_eq!(
            (kept.unwrap().as_str(), all_in(&dest).len()),
            ("of someone", 1)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_mounted_file_system_is_told_from_a_directory() {
        let root = tempfile::tempdir().unwrap();
        assert!(is_mounted(Path::new("/proc")).unwrap());
        assert!(!is_mounted(root.path()).unwrap());
        assert!(!is_mounted(&root.path().join("absent")).unwrap());
    }
}
