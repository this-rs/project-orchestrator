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

use std::collections::BTreeSet;
use std::io;
use std::path::{Path, PathBuf};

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

/// Each engine can outlive a change made by another. Only the path is
/// long-lived: a grant (or a revocation) takes effect at atomic replacement.
#[derive(Debug)]
pub struct GrantBook {
    path: PathBuf,
}

impl GrantBook {
    pub fn load(path: impl Into<PathBuf>) -> io::Result<Self> {
        let book = Self { path: path.into() };
        book.read()?; // Preserve the startup check for malformed stores.
        Ok(book)
    }

    fn read(&self) -> io::Result<GrantFile> {
        match std::fs::read(&self.path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(GrantFile::default()),
            Err(e) => Err(e),
        }
    }

    pub fn default_path_beside(vault_path: &Path) -> PathBuf {
        vault_path.with_file_name("vault-grants.json")
    }

    /// Active grants only; expired ones are dropped from view (and from disk on
    /// the next write).
    pub(super) fn active(&self, now: DateTime<Utc>) -> io::Result<Vec<Grant>> {
        let mut grants = self.read()?.grants;
        grants.retain(|g| now < g.expires_at);
        Ok(grants)
    }

    pub fn list(&self, now: DateTime<Utc>) -> Vec<Grant> {
        self.active(now).unwrap_or_else(|e| {
            tracing::warn!(kind = ?e.kind(), "vault: cannot list grants");
            Vec::new()
        })
    }

    // Lock a stable sibling, NOT the JSON inode replaced at every commit.
    // Serialize the entire read/modify/rename across processes. No await or
    // callbacks into the vault while holding the OS lock.
    fn writer_lock(&self) -> io::Result<std::fs::File> {
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut opts = std::fs::OpenOptions::new();
        opts.create(true).truncate(false).read(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let lock = opts.open(self.path.with_extension("json.lock"))?;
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

    fn update(
        &self,
        now: DateTime<Utc>,
        change: impl FnOnce(&mut Vec<Grant>) -> bool,
    ) -> io::Result<bool> {
        let _lock = self.writer_lock()?;
        let mut grants = self.active(now)?;
        if !change(&mut grants) {
            return Ok(false);
        }
        let bytes = serde_json::to_vec_pretty(&GrantFile { grants })
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        write_private(&self.path, &bytes)?;
        Ok(true)
    }

    pub fn create(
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
        self.update(now, |grants| {
            grants.push(grant.clone());
            true
        })?;
        Ok(grant)
    }

    /// Returns whether a grant was removed.
    pub fn revoke(&self, id: Uuid, now: DateTime<Utc>) -> Result<bool, std::io::Error> {
        self.update(now, |grants| {
            let before = grants.len();
            grants.retain(|g| g.id != id);
            before != grants.len()
        })
    }

    /// Remove every grant for this exact instance from the snapshot read
    /// under the writer lock, never from a list captured before an await.
    pub(super) fn revoke_provider(&self, instance: &str, now: DateTime<Utc>) -> io::Result<()> {
        self.update(now, |grants| {
            let before = grants.len();
            grants.retain(|g| !matches!(&g.scope, GrantScope::Provider(id) if id == instance));
            before != grants.len()
        })?;
        Ok(())
    }

    fn find(&self, predicate: impl Fn(&Grant) -> bool) -> Result<Grant, Denied> {
        self.read()
            .map_err(|_| Denied::GrantsUnavailable)?
            .grants
            .into_iter()
            .find(predicate)
            .ok_or(Denied::NoGrant)
    }

    /// Does some active grant cover this request? Checks the grant only — the
    /// caller must separately check that the vault is open and the secret exists
    /// (see [`authorize`]).
    pub fn covering(&self, req: &AccessRequest<'_>, now: DateTime<Utc>) -> Option<Grant> {
        self.find(|g| g.covers(req, now)).ok()
    }

    /// The grant that lets the server read `secret` for a provider instance.
    pub fn covering_provider(
        &self,
        secret: &str,
        instance: &str,
        now: DateTime<Utc>,
    ) -> Option<Grant> {
        self.find(|g| g.covers_provider(secret, instance, now)).ok()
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
    book.find(|g| g.covers_provider(secret, instance, now))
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
    book.find(|g| g.covers(req, now)).map(|g| g.id)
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
        assert!(authorize_provider(true, true, &b, "demo-secret", "deepseek", t0()).is_err());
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
