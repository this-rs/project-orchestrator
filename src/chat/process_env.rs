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

use std::sync::RwLock;

/// The variable an operator can set instead of the chat setting (the same precedence
/// the chat configuration applies: the configured value wins).
pub const OPERATOR_PATH_ENV: &str = "CHAT_PROCESS_PATH";

static OPERATOR_PATH: RwLock<Option<String>> = RwLock::new(None);

/// Records the operator's PATH: at boot, and whenever it is changed at runtime.
///
/// A blank value means "not configured", never "an empty PATH": an empty `PATH` would
/// hide every program instead of leaving the inherited one.
pub fn set_operator_path(path: Option<String>) {
    *OPERATOR_PATH.write().unwrap_or_else(|e| e.into_inner()) =
        path.filter(|value| !value.trim().is_empty());
}

/// The PATH a provider process is given: what was recorded, else [`OPERATOR_PATH_ENV`].
///
/// `None` means "the server's own", whatever it inherited: nothing is invented.
pub fn operator_path() -> Option<String> {
    OPERATOR_PATH
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .or_else(|| std::env::var(OPERATOR_PATH_ENV).ok())
        .filter(|value| !value.trim().is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One test for the whole static: it is process-wide, so two tests writing it could
    /// not run in parallel without racing each other.
    #[test]
    fn the_operator_path_is_what_was_recorded_and_a_blank_value_means_none() {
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
}
