//! Grants: which secrets an agent may use, where, and until when.
//!
//! This is what makes the vault non-blocking. Instead of the user typing a
//! secret every time an agent needs it, they grant once — "these secrets, for
//! this project (or this session, or anywhere), until this time" — and agents
//! within that scope use them without asking.
//!
//! Two independent conditions must BOTH hold for an agent to read a secret:
//! the vault is open (the key is in memory — bounded by the unlock duration),
//! and a grant covers the request (bounded by scope and its own expiry). The
//! user's "unlock for a period, a scope, or both" is exactly the choice of which
//! of the two bounds to tighten.
//!
//! Grants hold no secret material, so they persist while the vault is locked;
//! they are merely inert until it is opened again.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::{BTreeSet, HashMap};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Upper bound on a grant's lifetime. The unlock duration already bounds actual
/// use; this only stops a grant from quietly outliving the reason it was made.
pub const MAX_GRANT: Duration = Duration::days(30);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum GrantScope {
    /// One chat session.
    Session(String),
    /// Every session working on this project.
    Project(String),
    /// Every session. The widest grant; the unlock duration is then the only
    /// bound, so the UI must say so.
    Anywhere,
    /// A provider instance (its id): the SERVER reads the secret to authenticate
    /// to that instance's endpoint. Never covers an agent's request, and no
    /// session/project/anywhere grant covers a provider read — a key granted
    /// to agents is not thereby sent to an endpoint, and the reverse.
    Provider(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "names", rename_all = "snake_case")]
pub enum SecretSelector {
    All,
    Names(BTreeSet<String>),
}

impl SecretSelector {
    fn includes(&self, name: &str) -> bool {
        match self {
            Self::All => true,
            Self::Names(names) => names.contains(name),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Grant {
    pub id: Uuid,
    pub secrets: SecretSelector,
    pub scope: GrantScope,
    pub created_at: DateTime<Utc>,
    pub expires_at: DateTime<Utc>,
    /// Why it was granted, in the user's words — shown when reviewing grants.
    #[serde(default)]
    pub note: Option<String>,
}

/// Who is asking for what.
#[derive(Debug, Clone, Copy)]
pub struct AccessRequest<'a> {
    pub secret: &'a str,
    pub session_id: &'a str,
    /// Project the session works on, when it has one.
    pub project_slug: Option<&'a str>,
}

/// Why access was refused — precise, because "denied" alone leaves the agent
/// (and the user reading its message) guessing what to do next.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Denied {
    #[error("the vault is locked — the user must unlock it")]
    VaultLocked,
    #[error("no such secret in the vault")]
    UnknownSecret,
    #[error("no grant covers this secret for this session — ask the user (vault request_secret)")]
    NoGrant,
    #[error("vault grants cannot be read")]
    GrantsUnavailable,
}

impl Grant {
    pub(super) fn covers(&self, req: &AccessRequest<'_>, now: DateTime<Utc>) -> bool {
        if now >= self.expires_at || !self.secrets.includes(req.secret) {
            return false;
        }
        match &self.scope {
            GrantScope::Anywhere => true,
            GrantScope::Session(id) => id == req.session_id,
            GrantScope::Project(slug) => req.project_slug == Some(slug.as_str()),
            GrantScope::Provider(_) => false,
        }
    }

    /// Whether this grant lets the server read `secret` for the provider
    /// instance `instance`. Only a [`GrantScope::Provider`] grant for that
    /// exact instance does.
    fn covers_provider(&self, secret: &str, instance: &str, now: DateTime<Utc>) -> bool {
        now < self.expires_at
            && self.secrets.includes(secret)
            && matches!(&self.scope, GrantScope::Provider(id) if id == instance)
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct GrantFile {
    grants: Vec<Grant>,
}

// Lock a stable sibling, NOT the JSON inode replaced at every commit.
// Acquisition is blocking and bounded; asynchronous callers must acquire
// it on a blocking worker. The writer and tool lifecycle use separate locks.
pub(crate) fn lock_file(path: &Path) -> io::Result<std::fs::File> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).truncate(false).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let lock = opts.open(path)?;
    // A suspended engine must not block a request indefinitely. Contention
    // normally only lasts for a small JSON write and fsync.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    loop {
        match lock.try_lock() {
            Ok(()) => return Ok(lock),
            Err(std::fs::TryLockError::WouldBlock) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            Err(err) => return Err(err.into()),
        }
    }
}

/// The startup snapshot and explicit local approvals are an upper bound,
/// not a cache. Another engine can revoke a grant but a file edit by a
/// same-user process cannot widen access in an already running engine.
#[derive(Debug)]
pub struct GrantBook {
    pub(super) path: PathBuf,
    approved: Mutex<Vec<Grant>>,
}

impl GrantBook {
    pub fn load(path: impl Into<PathBuf>) -> io::Result<Self> {
        let path = path.into();
        let approved = Mutex::new(Self::read(&path)?.grants);
        Ok(Self { path, approved })
    }

    fn read(path: &Path) -> io::Result<GrantFile> {
        match std::fs::read(path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(GrantFile::default()),
            Err(e) => Err(e),
        }
    }

    pub fn default_path_beside(vault_path: &Path) -> PathBuf {
        vault_path.with_file_name("vault-grants.json")
    }

    // Match the entire record, not just its UUID: the selector, scope or
    // expiration could have been edited in place. Never re-admit a grant
    // once its removal has been observed, even if an old file reappears.
    fn narrow(approved: &mut Vec<Grant>, disk: &[Grant], now: DateTime<Utc>) {
        let current: HashMap<_, _> = disk.iter().map(|g| (g.id, g)).collect();
        approved.retain(|g| now < g.expires_at && current.get(&g.id) == Some(&g));
    }

    fn approvals(&self) -> io::Result<std::sync::MutexGuard<'_, Vec<Grant>>> {
        self.approved
            .lock()
            .map_err(|_| io::Error::other("grant state unavailable"))
    }

    /// The management view and access decisions use the same effective set.
    pub(super) fn active(&self, now: DateTime<Utc>) -> io::Result<Vec<Grant>> {
        let mut approved = self.approvals()?;
        Self::narrow(&mut approved, &Self::read(&self.path)?.grants, now);
        Ok(approved.clone())
    }

    pub fn list(&self, now: DateTime<Utc>) -> Vec<Grant> {
        self.active(now).unwrap_or_else(|e| {
            tracing::warn!(kind = ?e.kind(), "vault: cannot list grants");
            Vec::new()
        })
    }

    pub(super) fn writer(&self) -> io::Result<GrantWriter<'_>> {
        Ok(GrantWriter {
            book: self,
            _lock: lock_file(&self.path.with_extension("json.lock"))?,
        })
    }

    pub fn create(
        &self,
        secrets: SecretSelector,
        scope: GrantScope,
        duration: Duration,
        note: Option<String>,
        now: DateTime<Utc>,
    ) -> Result<Grant, std::io::Error> {
        self.writer()?.create(secrets, scope, duration, note, now)
    }

    /// Returns whether a grant was removed.
    pub fn revoke(&self, id: Uuid, now: DateTime<Utc>) -> Result<bool, std::io::Error> {
        self.writer()?.update(now, None, |grants| {
            let before = grants.len();
            grants.retain(|g| g.id != id);
            before != grants.len()
        })
    }

    /// Remove every grant for this exact instance from the snapshot read
    /// under the writer lock, never from a list captured before an await.
    pub(super) fn revoke_provider(&self, instance: &str, now: DateTime<Utc>) -> io::Result<()> {
        self.writer()?.update(now, None, |grants| {
            let before = grants.len();
            grants.retain(|g| !matches!(&g.scope, GrantScope::Provider(id) if id == instance));
            before != grants.len()
        })?;
        Ok(())
    }

    fn find(
        &self,
        now: DateTime<Utc>,
        predicate: impl Fn(&Grant) -> bool,
    ) -> Result<Grant, Denied> {
        self.active(now)
            .map_err(|_| Denied::GrantsUnavailable)?
            .into_iter()
            .find(predicate)
            .ok_or(Denied::NoGrant)
    }

    /// Does some active grant cover this request? Checks the grant only — the
    /// caller must separately check that the vault is open and the secret exists
    /// (see [`authorize`]).
    pub fn covering(&self, req: &AccessRequest<'_>, now: DateTime<Utc>) -> Option<Grant> {
        self.find(now, |g| g.covers(req, now)).ok()
    }

    /// The grant that lets the server read `secret` for a provider instance.
    pub fn covering_provider(
        &self,
        secret: &str,
        instance: &str,
        now: DateTime<Utc>,
    ) -> Option<Grant> {
        self.find(now, |g| g.covers_provider(secret, instance, now))
            .ok()
    }
}

/// Keep the OS lock through the caller's final proof check and publication.
pub(super) struct GrantWriter<'a> {
    book: &'a GrantBook,
    _lock: std::fs::File,
}

impl GrantWriter<'_> {
    fn update(
        &self,
        now: DateTime<Utc>,
        approval: Option<&Grant>,
        change: impl FnOnce(&mut Vec<Grant>) -> bool,
    ) -> io::Result<bool> {
        // Merge with ALL committed records, including grants that this engine
        // does not trust. Never hold the in-process mutex during lock waits or fsync.
        let mut file = GrantBook::read(&self.book.path)?;
        file.grants.retain(|g| now < g.expires_at);
        let changed = change(&mut file.grants);
        if changed {
            let bytes = serde_json::to_vec_pretty(&file)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            write_private(&self.book.path, &bytes)?;
        }
        let mut approved = self.book.approvals()?;
        GrantBook::narrow(&mut approved, &file.grants, now);
        if let Some(grant) = approval {
            approved.push(grant.clone());
        }
        Ok(changed)
    }

    pub(super) fn create(
        &self,
        secrets: SecretSelector,
        scope: GrantScope,
        duration: Duration,
        note: Option<String>,
        now: DateTime<Utc>,
    ) -> Result<Grant, std::io::Error> {
        let duration = duration.clamp(Duration::minutes(1), MAX_GRANT);
        let grant = Grant {
            id: Uuid::new_v4(),
            secrets,
            scope,
            created_at: now,
            expires_at: now + duration,
            note,
        };
        self.update(now, Some(&grant), |grants| {
            grants.push(grant.clone());
            true
        })?;
        Ok(grant)
    }
}

/// The decision point for the SERVER reading a provider credential. Same
/// order as [`authorize`]: a locked vault first — and the caller must then
/// stop, not try another provider.
pub fn authorize_provider(
    vault_unlocked: bool,
    secret_exists: bool,
    book: &GrantBook,
    secret: &str,
    instance: &str,
    now: DateTime<Utc>,
) -> Result<Uuid, Denied> {
    if !vault_unlocked {
        return Err(Denied::VaultLocked);
    }
    if !secret_exists {
        return Err(Denied::UnknownSecret);
    }
    book.find(now, |g| g.covers_provider(secret, instance, now))
        .map(|g| g.id)
}

/// The single decision point for an agent reading a secret. Order matters for
/// the message the agent gets: a locked vault is reported first, because no
/// grant can help until the user opens it.
pub fn authorize(
    vault_unlocked: bool,
    secret_exists: bool,
    book: &GrantBook,
    req: &AccessRequest<'_>,
    now: DateTime<Utc>,
) -> Result<Uuid, Denied> {
    if !vault_unlocked {
        return Err(Denied::VaultLocked);
    }
    if !secret_exists {
        return Err(Denied::UnknownSecret);
    }
    book.find(now, |g| g.covers(req, now)).map(|g| g.id)
}

/// Same atomic, owner-only write as the vault file: temp file created 0600,
/// flushed, renamed over the original.
fn write_private(path: &Path, bytes: &[u8]) -> Result<(), std::io::Error> {
    use std::io::Write;
    let tmp = path.with_extension("json.tmp");
    {
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    fn t0() -> DateTime<Utc> {
        DateTime::parse_from_rfc3339("2026-10-01T09:00:00Z")
            .unwrap()
            .with_timezone(&Utc)
    }

    fn book() -> (tempfile::TempDir, GrantBook) {
        let dir = tempfile::tempdir().unwrap();
        let b = GrantBook::load(dir.path().join("vault-grants.json")).unwrap();
        (dir, b)
    }

    fn req<'a>(secret: &'a str, session: &'a str, project: Option<&'a str>) -> AccessRequest<'a> {
        AccessRequest {
            secret,
            session_id: session,
            project_slug: project,
        }
    }

    fn names(ns: &[&str]) -> SecretSelector {
        SecretSelector::Names(ns.iter().map(|s| s.to_string()).collect())
    }

    fn provider_grant(b: &GrantBook) -> Grant {
        b.create(
            names(&["demo-secret"]),
            GrantScope::Provider("deepseek".into()),
            Duration::days(30),
            None,
            t0(),
        )
        .unwrap()
    }

    #[test]
    fn external_records_never_expand_an_open_engine_even_after_a_local_write() {
        let (_d, engine) = book();
        let other = GrantBook::load(&engine.path).unwrap();
        let external = provider_grant(&other);
        assert_eq!(
            authorize_provider(true, true, &engine, "demo-secret", "deepseek", t0()),
            Err(Denied::NoGrant)
        );
        let local = engine
            .create(
                names(&["agent-only"]),
                GrantScope::Anywhere,
                MAX_GRANT,
                None,
                t0(),
            )
            .unwrap();
        assert_eq!(engine.list(t0()), vec![local.clone()]);
        // A stale local writer neither approved nor erased the other record.
        assert_eq!(
            GrantBook::load(&engine.path).unwrap().list(t0()),
            vec![external, local]
        );
    }

    #[test]
    fn changing_a_grant_in_place_or_restoring_an_observed_revocation_cannot_reauthorize() {
        let (_d, engine) = book();
        let original = provider_grant(&engine);
        let before = std::fs::read(&engine.path).unwrap();
        let mut edited = original.clone();
        edited.scope = GrantScope::Anywhere;
        edited.secrets = SecretSelector::All;
        let data = serde_json::to_vec(&GrantFile {
            grants: vec![edited],
        })
        .unwrap();
        std::fs::write(&engine.path, data).unwrap();
        assert_eq!(
            authorize(true, true, &engine, &req("other", "s", None), t0()),
            Err(Denied::NoGrant)
        );
        std::fs::write(&engine.path, &before).unwrap();
        assert!(engine.list(t0()).is_empty());

        let reader = GrantBook::load(&engine.path).unwrap();
        assert!(engine.revoke(original.id, t0()).unwrap());
        assert!(reader.list(t0()).is_empty());
        std::fs::write(&engine.path, &before).unwrap();
        assert!(reader.list(t0()).is_empty());
    }

    #[test]
    fn stale_writer_keeps_an_unexpired_provider_grant_and_never_resurrects_it() {
        let (_d, first) = book();
        let second = GrantBook::load(&first.path).unwrap();
        let provider = provider_grant(&first);
        let later = t0() + Duration::days(7);
        let agent = second
            .create(
                names(&["demo-secret"]),
                GrantScope::Anywhere,
                Duration::hours(1),
                None,
                later,
            )
            .unwrap();
        let reopen = || GrantBook::load(&second.path).unwrap();
        assert_eq!(
            authorize_provider(true, true, &reopen(), "demo-secret", "deepseek", later),
            Ok(provider.id)
        );
        assert!(first.revoke(agent.id, later).unwrap());
        assert!(second.revoke(provider.id, later).unwrap());
        assert!(!first.revoke(provider.id, later).unwrap());
        assert!(GrantBook::load(&first.path).unwrap().list(later).is_empty());
    }

    #[test]
    fn a_stalled_writer_does_not_block_reads_or_leave_a_phantom_grant() {
        let (_d, engine) = book();
        let grant = provider_grant(&engine);
        let held = lock_file(&engine.path.with_extension("json.lock")).unwrap();
        assert_eq!(engine.list(t0()), vec![grant.clone()]);
        let error = engine
            .create(
                SecretSelector::All,
                GrantScope::Anywhere,
                MAX_GRANT,
                None,
                t0(),
            )
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::WouldBlock);
        drop(held);
        assert_eq!(engine.list(t0()), vec![grant.clone()]);
        assert_eq!(
            GrantBook::load(&engine.path).unwrap().list(t0()),
            vec![grant]
        );
    }

    #[test]
    fn independent_writers_do_not_drop_concurrent_grants() {
        let (_d, b) = book();
        let start = std::sync::Barrier::new(6);
        std::thread::scope(|s| {
            for i in 0..6 {
                let writer = GrantBook::load(&b.path).unwrap();
                let start = &start;
                s.spawn(move || {
                    start.wait();
                    writer
                        .create(
                            names(&["demo-secret"]),
                            GrantScope::Provider(format!("instance-{i}")),
                            Duration::hours(1),
                            None,
                            t0(),
                        )
                        .unwrap();
                });
            }
        });
        assert_eq!(GrantBook::load(&b.path).unwrap().list(t0()).len(), 6);
    }

    #[test]
    fn unreadable_grant_state_is_not_used_or_replaced_by_a_cached_copy() {
        let (_d, b) = book();
        let grant = provider_grant(&b);
        std::fs::write(&b.path, b"broken").unwrap();
        assert_eq!(
            authorize_provider(true, true, &b, "demo-secret", "deepseek", t0()),
            Err(Denied::GrantsUnavailable)
        );
        assert!(b.active(t0()).is_err());
        assert!(b.list(t0()).is_empty());
        assert!(b.revoke(grant.id, t0()).is_err());
        assert!(b
            .create(
                SecretSelector::All,
                GrantScope::Anywhere,
                Duration::hours(1),
                None,
                t0()
            )
            .is_err());
        assert_eq!(std::fs::read(&b.path).unwrap(), b"broken");
    }

    #[test]
    fn a_project_grant_covers_its_sessions_and_nothing_else() {
        let (_d, b) = book();
        b.create(
            names(&["demo-secret"]),
            GrantScope::Project("po".into()),
            Duration::hours(2),
            None,
            t0(),
        )
        .unwrap();
        assert!(b
            .covering(&req("demo-secret", "s1", Some("po")), t0())
            .is_some());
        assert!(b
            .covering(&req("demo-secret", "s2", Some("po")), t0())
            .is_some());
        assert!(b
            .covering(&req("demo-secret", "s1", Some("obrain")), t0())
            .is_none());
        assert!(b.covering(&req("demo-secret", "s1", None), t0()).is_none());
        assert!(b.covering(&req("github", "s1", Some("po")), t0()).is_none());
    }

    #[test]
    fn a_session_grant_covers_that_session_only() {
        let (_d, b) = book();
        b.create(
            SecretSelector::All,
            GrantScope::Session("s1".into()),
            Duration::hours(1),
            None,
            t0(),
        )
        .unwrap();
        assert!(b
            .covering(&req("anything", "s1", Some("po")), t0())
            .is_some());
        assert!(b
            .covering(&req("anything", "s2", Some("po")), t0())
            .is_none());
    }

    #[test]
    fn an_expired_grant_covers_nothing() {
        let (_d, b) = book();
        b.create(
            SecretSelector::All,
            GrantScope::Anywhere,
            Duration::minutes(30),
            None,
            t0(),
        )
        .unwrap();
        let later = t0() + Duration::minutes(30);
        assert!(b.covering(&req("x", "s", None), later).is_none());
        assert!(b.list(later).is_empty());
    }

    #[test]
    fn revocation_is_immediate() {
        let (_d, b) = book();
        let g = b
            .create(
                SecretSelector::All,
                GrantScope::Anywhere,
                Duration::hours(1),
                None,
                t0(),
            )
            .unwrap();
        assert!(b.revoke(g.id, t0()).unwrap());
        assert!(b.covering(&req("x", "s", None), t0()).is_none());
        assert!(
            !b.revoke(g.id, t0()).unwrap(),
            "revoking twice reports nothing removed"
        );
    }

    #[test]
    fn a_locked_vault_denies_even_with_a_valid_grant() {
        let (_d, b) = book();
        b.create(
            SecretSelector::All,
            GrantScope::Anywhere,
            Duration::hours(1),
            None,
            t0(),
        )
        .unwrap();
        let r = req("demo-secret", "s1", Some("po"));
        assert_eq!(
            authorize(false, true, &b, &r, t0()),
            Err(Denied::VaultLocked)
        );
        assert!(authorize(true, true, &b, &r, t0()).is_ok());
    }

    #[test]
    fn the_denial_says_what_to_do_next() {
        let (_d, b) = book();
        let r = req("demo-secret", "s1", Some("po"));
        assert_eq!(
            authorize(true, false, &b, &r, t0()),
            Err(Denied::UnknownSecret)
        );
        assert_eq!(authorize(true, true, &b, &r, t0()), Err(Denied::NoGrant));
        assert!(Denied::NoGrant.to_string().contains("request_secret"));
    }

    #[test]
    fn grants_survive_a_reload() {
        let (d, b) = book();
        b.create(
            names(&["demo-secret"]),
            GrantScope::Project("po".into()),
            Duration::hours(2),
            Some("demo service".into()),
            t0(),
        )
        .unwrap();
        let reloaded = GrantBook::load(d.path().join("vault-grants.json")).unwrap();
        assert_eq!(reloaded.list(t0()).len(), 1);
        assert!(reloaded
            .covering(&req("demo-secret", "s9", Some("po")), t0())
            .is_some());
    }

    #[test]
    fn grant_duration_is_bounded() {
        let (_d, b) = book();
        let g = b
            .create(
                SecretSelector::All,
                GrantScope::Anywhere,
                Duration::days(365),
                None,
                t0(),
            )
            .unwrap();
        assert_eq!(g.expires_at, t0() + MAX_GRANT);
    }

    #[test]
    fn scope_serialises_in_snake_case() {
        // Known trap in this codebase: enums reaching the UI in PascalCase.
        let json = serde_json::to_string(&GrantScope::Project("po".into())).unwrap();
        assert_eq!(json, r#"{"kind":"project","value":"po"}"#);
    }
}
