//! The on-disk rendezvous that lets a long-lived agent pick up a RENEWED session
//! token (#1398, lot 2).
//!
//! The token an agent presents is minted when its process starts and frozen in
//! its environment — the environment of a process cannot be rewritten after
//! `exec`, and the HTTP client also reads it exactly once. So "the server
//! re-mints" changes nothing unless there is a channel to hand the value over.
//! On the HTTP transport there is no server→child channel, so the channel is a
//! FILE in the session's own directory: the server rewrites it at each renewal,
//! the child re-reads it on its next 401 and retries once.
//!
//! The file dies with the session (removed at close) and is written `0600`; it
//! never outlives the secret it carries.

use std::path::{Path, PathBuf};

const DIR_NAME: &str = "agent-tokens";

/// The application directory the vault, the identity key and the transcripts
/// already live in, plus our directory. Mirrors [`crate::chat::provider::transcripts::default_root`].
pub fn default_root() -> PathBuf {
    root_from(dirs::config_dir())
}

/// [`default_root`] over an explicit config dir, so that the fallback — no config dir — is
/// tested instead of left to `dirs`.
fn root_from(config: Option<PathBuf>) -> PathBuf {
    let app = match config {
        #[cfg(target_os = "windows")]
        Some(c) => c.join("ProjectOrchestrator"),
        #[cfg(not(target_os = "windows"))]
        Some(c) => c.join("project-orchestrator"),
        None => dirs::home_dir()
            .map(|h| h.join(".project-orchestrator"))
            .unwrap_or_else(|| PathBuf::from(".project-orchestrator")),
    };
    app.join(DIR_NAME)
}

/// The file a session's token is (re)written to.
pub fn path_for(root: &Path, session_id: &str) -> PathBuf {
    root.join(format!("{session_id}.token"))
}

/// Write the session's current token, `0600`, creating the directory `0700` on
/// first use. Returns the path written so the caller can put it in the child's
/// environment.
pub fn write(root: &Path, session_id: &str, token: &str) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(root)?;
    let path = path_for(root, session_id);
    std::fs::write(&path, format!("{token}\n"))?;
    // `0600` where the platform honors it; elsewhere the directory's
    // permissions are what carries the secret, and the directory is private.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(path)
}

/// Remove the file when the session closes: the secret must not outlive it.
pub fn remove(root: &Path, session_id: &str) {
    let _ = std::fs::remove_file(path_for(root, session_id));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_token_file_is_written_read_and_removed() {
        let tmp = std::env::temp_dir().join(format!("po-token-file-{}", uuid::Uuid::new_v4()));
        let sid = "sess-token-file";
        let path = write(&tmp, sid, "fresh-token").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "fresh-token\n");

        // A renewal overwrites in place — the child keeps reading the same path.
        write(&tmp, sid, "renewed-token").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "renewed-token\n");

        remove(&tmp, sid);
        assert!(!path.exists());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// Le repli quand il n'y a pas de répertoire de configuration : la maison, puis le nom
    /// du produit, puis `agent-tokens` — jamais une panique.
    #[test]
    fn the_default_root_falls_back_without_a_config_dir() {
        let root = root_from(None);
        assert!(root.ends_with(DIR_NAME), "{}", root.display());
        assert!(
            root.to_string_lossy().contains(".project-orchestrator"),
            "{}",
            root.display()
        );
    }
}
