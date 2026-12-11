//! The PATH the server's provider processes are given.
//!
//! A server started by a service manager (launchd here, a GUI launcher on a desktop)
//! inherits the bare `PATH` of that manager. MESURÉ le 02/12/2026 on the running
//! `orchestrator serve`: `PATH=/usr/bin:/bin:/usr/sbin:/sbin`, while `chat.process_path`
//! of `config.yaml` held the login shell's. A `codex` installed by Homebrew
//! (`/opt/homebrew/bin/codex`), an `opencode` under `~/.npm-global/bin`, a `claude` under
//! `~/.local/bin` are then invisible: the person who DID install them is told "the
//! command-line tool is not installed, or absent from its PATH" — for the session AND for
//! the health probe, which start the same program.
//!
//! `chat.process_path` (`CHAT_PROCESS_PATH`) is the operator's answer to that, and this
//! module is where the processes that are NOT started by the chat configuration read it.
//! A provider is built by [`crate::chat::provider::native_factory`], which has no
//! `ChatManager` at hand: the listing probes it, and a session opens on it. The value is
//! recorded at boot (`lib.rs`) and whenever the setting changes
//! (`ChatManager::update_process_path`) — one value, one writer per change, and the same
//! shape as [`crate::chat::cli_version::set_configured_cli_path`].

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;

/// The variable an operator can set instead of the chat setting (the same precedence
/// the chat configuration applies: the configured value wins).
pub const OPERATOR_PATH_ENV: &str = "CHAT_PROCESS_PATH";

/// Selects an explicit nonblank setting, then a nonblank boot-time alternative.
/// The winning bytes are preserved: relative entries and empty PATH components
/// keep their meaning. The fallback is not read when the explicit setting wins.
fn select_path(
    configured: Option<String>,
    boot_path: impl FnOnce() -> Option<String>,
) -> Option<String> {
    configured
        .filter(|value| !value.trim().is_empty())
        .or_else(|| boot_path().filter(|value| !value.trim().is_empty()))
}

/// The effective PATH of a local setting: configured, then the boot environment,
/// then `None` (inherit the service PATH). This never reads the global setting.
/// A legacy manager keeps its own explicit configuration authoritative; snapshot
/// callers supply the recorded value they already read with its generation.
pub(crate) fn path_with_boot_fallback(configured: Option<String>) -> Option<String> {
    select_path(configured, || std::env::var(OPERATOR_PATH_ENV).ok())
}

static OPERATOR_PATH: RwLock<Option<String>> = RwLock::new(None);

/// Bumped once per ACTUAL change of [`OPERATOR_PATH`]. It tells a construction that
/// started before an update apart from one that started after, which is what keeps an
/// old build from being accepted as the entry of a new PATH (see
/// [`crate::chat::manager::ChatManager::provider_for`]).
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// Records the operator's PATH: at boot, and whenever it is changed at runtime.
///
/// A blank value means "not configured", never "an empty PATH": an empty `PATH` would
/// hide every program instead of leaving the inherited one. The generation is bumped
/// only when the effective value actually changes, so a redundant write costs nothing.
pub fn set_operator_path(path: Option<String>) {
    let normalized = path.filter(|value| !value.trim().is_empty());
    let mut guard = OPERATOR_PATH.write().unwrap_or_else(|e| e.into_inner());
    let generation = GENERATION.load(Ordering::SeqCst);
    let next = next_generation(guard.as_deref(), normalized.as_deref(), generation);
    if next != generation {
        *guard = normalized;
        // Store, not fetch-add: the write lock is held, so this is the pair `capture`
        // reads under its read lock — value and generation change together or not at all.
        GENERATION.store(next, Ordering::SeqCst);
    }
}

/// The generation after writing `next` over `current`: bumped iff the effective value
/// CHANGES. Pure, so the rule is proven without touching the process-wide state — a
/// shared-static test cannot make the delta deterministic while other tests mutate it.
fn next_generation(current: Option<&str>, next: Option<&str>, generation: u64) -> u64 {
    if current == next {
        generation
    } else {
        generation + 1
    }
}

/// The current generation of the operator PATH (see [`set_operator_path`]).
pub fn operator_path_generation() -> u64 {
    GENERATION.load(Ordering::SeqCst)
}

/// An immutable picture of the process environment a provider is BUILT and LAUNCHED with.
///
/// Captured ONCE at a boundary (a cache lookup, a health probe, a listing) and threaded
/// through the factory and the cache key, so a construction cannot read the operator's
/// PATH twice and build one provider from two different readings. Reuse of a cached
/// provider is decided by [`Self::same_path`], the observable policy: two snapshots that
/// name the same PATH describe the same launch, whatever their generation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LaunchSnapshot {
    /// The operator's PATH at capture time (`None` = the server's own).
    pub process_path: Option<String>,
    /// The generation the PATH had at capture time.
    pub generation: u64,
}

impl LaunchSnapshot {
    /// The operator's PATH and generation as they are right now, read as ONE pair.
    ///
    /// The value and its generation are taken under the SAME read guard: `set_operator_path`
    /// bumps the generation while holding the write lock, so a reader cannot see the value
    /// from one era and the generation from another. The split read (value, then generation)
    /// let a build from PATH A carry generation B and then be accepted as the entry of B.
    pub fn capture() -> Self {
        let (stored, generation) = {
            let guard = OPERATOR_PATH.read().unwrap_or_else(|e| e.into_inner());
            // Reading the generation WHILE holding the guard is what makes the pair atomic;
            // the writer bumps it before releasing the write lock.
            ((*guard).clone(), operator_path_generation())
        };
        // The env fallback is applied after the guard: it is static for the life of the
        // process (a boot-time alternative to the stored value), so it cannot split the pair.
        let process_path = path_with_boot_fallback(stored);
        Self {
            process_path,
            generation,
        }
    }

    /// A snapshot pinned to an explicit PATH (a caller that already read the setting),
    /// with the generation it carries now.
    pub fn from_process_path(process_path: Option<String>) -> Self {
        Self {
            process_path: process_path.filter(|value| !value.trim().is_empty()),
            generation: operator_path_generation(),
        }
    }

    /// Whether two snapshots describe the same launch policy: the same PATH, hence the
    /// same set of programs a bare name can resolve to. A cached provider built under one
    /// is valid under the other.
    pub fn same_path(&self, other: &Self) -> bool {
        self.process_path == other.process_path
    }
}

/// Runs `f` with the launch snapshot read under ONE path read-guard, held for `f`'s WHOLE
/// body, so a `set_operator_path` on ANOTHER thread cannot change the PATH between the reading
/// and the end of `f`'s critical section (the publication of a provider must not decide under
/// one PATH and publish under another — review of fc017e37f).
///
/// `f` MUST NOT `.await`: this is a std `RwLock` read guard and holding it across an await is
/// the deadlock the lock order forbids. The intended use holds the async cache/prober locks
/// FIRST, then calls this with only synchronous writes inside.
pub(crate) fn with_launch_snapshot<R>(f: impl FnOnce(&LaunchSnapshot) -> R) -> R {
    let guard = OPERATOR_PATH.read().unwrap_or_else(|e| e.into_inner());
    // The generation is read under the same guard the writer bumps it under, so the pair is
    // one reading.
    let generation = operator_path_generation();
    let process_path = path_with_boot_fallback((*guard).clone());
    let snapshot = LaunchSnapshot {
        process_path,
        generation,
    };
    let out = f(&snapshot);
    drop(guard);
    out
}

/// The PATH a provider process is given: what was recorded, else [`OPERATOR_PATH_ENV`].
///
/// `None` means "the server's own", whatever it inherited: nothing is invented.
pub fn operator_path() -> Option<String> {
    path_with_boot_fallback(
        OPERATOR_PATH
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone(),
    )
}

/// Serialises every test that MUTATES the process-wide recorded PATH, across modules: a
/// test asserting what `operator_path()` returns after a write is only meaningful when no
/// other test changes the value in between. Hold it for the whole mutating test.
#[cfg(test)]
pub(crate) static OPERATOR_PATH_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    /// A pure priority table: no environment or process-wide setting is mutated.
    #[test]
    fn configured_path_then_boot_fallback_preserves_nonblank_bytes() {
        let cases = [
            (Some("/configured"), Some("/boot"), Some("/configured")),
            (Some("/configured"), None, Some("/configured")),
            (Some("/configured"), Some("  "), Some("/configured")),
            (None, Some("/boot"), Some("/boot")),
            (Some(""), Some("/boot"), Some("/boot")),
            (Some(" \t\n"), Some("/boot"), Some("/boot")),
            (None, None, None),
            (Some(""), None, None),
            (Some("  "), None, None),
            (None, Some(""), None),
            (None, Some(" \t"), None),
            (Some(""), Some(" \t"), None),
            (
                Some(" relative::/bin "),
                Some("/boot"),
                Some(" relative::/bin "),
            ),
            (None, Some(" boot::/bin "), Some(" boot::/bin ")),
        ];
        for (configured, boot, expected) in cases {
            assert_eq!(
                select_path(configured.map(str::to_owned), || boot.map(str::to_owned)).as_deref(),
                expected,
                "configured={configured:?}, boot={boot:?}"
            );
        }
        assert_eq!(
            select_path(Some("/configured".into()), || {
                panic!("a winning configured PATH must not read the boot fallback")
            })
            .as_deref(),
            Some("/configured")
        );
    }

    /// One test for the whole static: it is process-wide, so two tests writing it could
    /// not run in parallel without racing each other.
    #[test]
    fn the_operator_path_is_what_was_recorded_and_a_blank_value_means_none() {
        // Serialise against the other tests that mutate the process-wide PATH (the factory
        // ones), so the path assertions below cannot be perturbed by a concurrent writer.
        // The generation RULE is proven separately, on a pure function, where it cannot flake.
        let _guard = OPERATOR_PATH_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let before = operator_path();
        set_operator_path(Some("/opt/homebrew/bin:/usr/bin".to_string()));
        assert_eq!(
            operator_path().as_deref(),
            Some("/opt/homebrew/bin:/usr/bin")
        );
        // A blank value is "not configured", not an empty PATH.
        set_operator_path(Some("   ".to_string()));
        assert_eq!(operator_path(), None);
        // Restored: the other tests of this process see what they saw.
        set_operator_path(before.clone());
        assert_eq!(operator_path(), before);
    }

    /// The generation bumps iff the effective value CHANGES — the rule `set_operator_path`
    /// applies — tested on a pure function so it is deterministic even while other tests
    /// mutate the shared static. (A delta assertion on the static itself is the flaky test
    /// this replaces: any concurrent writer perturbs the interval it measures.)
    #[test]
    fn a_generation_bumps_only_when_the_path_changes() {
        assert_eq!(next_generation(None, None, 7), 7, "no value, no bump");
        assert_eq!(next_generation(Some("/a"), Some("/a"), 7), 7, "redundant");
        assert_eq!(next_generation(Some("/a"), Some("/b"), 7), 8, "changed");
        assert_eq!(next_generation(None, Some("/b"), 7), 8, "set from unset");
        assert_eq!(next_generation(Some("/a"), None, 7), 8, "cleared");
        // A blank is normalised to `None` upstream, so an all-space value is the `None` arm.
        assert_eq!(next_generation(None, None, u64::MAX), u64::MAX);
    }

    /// A snapshot pins the PATH it was given; two snapshots naming the same PATH describe
    /// the same launch even at different generations, while a different PATH is a
    /// different launch — the rule a cache reuses a provider on.
    ///
    /// Needs no mutation of the process-wide recorded value: `from_process_path` pins the
    /// PATH itself, so it runs freely alongside every other test.
    #[test]
    fn a_launch_snapshot_reuses_on_the_same_path_and_a_pinned_path_wins() {
        let first = LaunchSnapshot::from_process_path(Some("/first:/bin".to_string()));
        assert_eq!(first.process_path.as_deref(), Some("/first:/bin"));
        let same = LaunchSnapshot::from_process_path(Some("/first:/bin".to_string()));
        assert!(first.same_path(&same), "the same PATH is the same launch");
        let other = LaunchSnapshot::from_process_path(Some("/second:/bin".to_string()));
        assert!(
            !first.same_path(&other),
            "a changed PATH is a different launch"
        );
        // A blank explicit PATH is "not configured", like `set_operator_path`.
        let blank = LaunchSnapshot::from_process_path(Some("   ".to_string()));
        assert_eq!(blank.process_path, None);
        assert!(!blank.same_path(&first));
    }

    /// The read-guard is held for the WHOLE closure: a concurrent write cannot be taken while
    /// `f` runs. Deterministic, no await/thread/delay — a write is impossible iff a read guard
    /// is held. A mutation that dropped the guard BEFORE `f` would make `try_write` succeed and
    /// this assertion fail (review of 107d2db43 — my earlier "not testable" reserve was wrong).
    #[test]
    fn with_launch_snapshot_holds_the_read_guard_for_the_whole_closure() {
        let write_blocked = with_launch_snapshot(|_| OPERATOR_PATH.try_write().is_err());
        assert!(
            write_blocked,
            "the PATH read guard must be held during the closure"
        );
    }
}
