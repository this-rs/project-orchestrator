//! The proactive half of token renewal (#1398, lot 2): re-mint the session token
//! BEFORE it expires, retire the previous one with a grace window, and rewrite
//! the file the child re-reads on its next 401.
//!
//! There is no cancellation handle to store: the loop is its own lifecycle. It
//! keeps the `jti` it last minted, and each wake it first asks whether that
//! token is still live — closing the session revokes it (`agent_tokens::revoke_session`),
//! so the loop stops, drops the file, and unregisters itself. A session that
//! stays open is renewed every `lifetime / 2`, well before the wall.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::{LazyLock, Mutex};

use crate::auth::jwt::{self, AgentSessionBinding, Claims};
use crate::auth::{agent_tokens, token_file};

/// Sessions with a live renewal loop, so a resume (which re-runs `po_mcp_env`)
/// never starts a second loop for the same session.
static RENEWING: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(|| Mutex::new(HashSet::new()));

/// Spawn the renewal loop for one session, or do nothing if it already runs.
///
/// `initial_jti` is the token minted at spawn; the loop re-checks it each wake,
/// so a session closed before its first renewal does not get a fresh token.
#[allow(clippy::too_many_arguments)]
pub fn spawn(
    root: PathBuf,
    session_id: String,
    initial_jti: String,
    claims: Claims,
    binding: Option<AgentSessionBinding>,
    secret: String,
    lifetime_secs: u64,
) {
    {
        let mut set = RENEWING.lock().unwrap_or_else(|e| e.into_inner());
        if !set.insert(session_id.clone()) {
            return;
        }
    }
    tokio::spawn(async move {
        let sleep = std::time::Duration::from_secs((lifetime_secs / 2).max(1));
        let mut current_jti = initial_jti;
        loop {
            tokio::time::sleep(sleep).await;
            // Closed in the meantime? Then the token we last minted is revoked,
            // and a renewal would hand a dead session a live credential.
            if !agent_tokens::is_live(&current_jti) {
                break;
            }
            match jwt::generate_session_token(&claims, binding.as_ref(), &secret, lifetime_secs) {
                Ok((token, jti)) => {
                    agent_tokens::register_renewal(&jti, &session_id);
                    if token_file::write(&root, &session_id, &token).is_ok() {
                        current_jti = jti;
                    }
                }
                Err(e) => tracing::warn!(
                    session_id = %session_id,
                    error = %e,
                    "session token renewal failed — the session keeps its current token"
                ),
            }
        }
        token_file::remove(&root, &session_id);
        RENEWING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&session_id);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::jwt::generate_session_token;

    const SECRET: &str = "test-secret-key-minimum-32-chars!!";

    fn human() -> Claims {
        Claims {
            sub: uuid::Uuid::new_v4().to_string(),
            email: "alice@ffs.holdings".to_string(),
            name: "Alice".to_string(),
            iat: 0,
            exp: 0,
            token_type: None,
            scope: None,
            jti: None,
        }
    }

    /// #1398, lot 2 : the loop re-mints the token BEFORE it expires and rewrites
    /// the file; the previous token stays valid (grace window); closing the
    /// session makes the loop stop and drop the file.
    #[tokio::test(start_paused = true)]
    async fn a_live_session_is_renewed_and_its_file_rewritten() {
        let root = std::env::temp_dir().join(format!("po-renewal-{}", uuid::Uuid::new_v4()));
        let sid = "sess-renewal-loop";
        let binding = AgentSessionBinding {
            session_id: sid.to_string(),
            ceiling: Some("default".to_string()),
            tool_profile: None,
            third_party: false,
        };
        let (token0, jti0) = generate_session_token(&human(), Some(&binding), SECRET, 2).unwrap();
        agent_tokens::register(&jti0, Some(sid));
        token_file::write(&root, sid, &token0).unwrap();

        spawn(
            root.clone(),
            sid.to_string(),
            jti0.clone(),
            human(),
            Some(binding),
            SECRET.to_string(),
            2,
        );

        // Let the task start and register its first sleep BEFORE advancing the
        // clock, otherwise `advance` runs ahead of a sleep that is not yet armed.
        tokio::task::yield_now().await;
        tokio::time::advance(std::time::Duration::from_secs(2)).await;
        tokio::task::yield_now().await;

        let fresh = std::fs::read_to_string(token_file::path_for(&root, sid)).unwrap();
        assert_ne!(
            fresh.trim(),
            token0.trim(),
            "the file must carry a renewed token"
        );
        assert!(
            agent_tokens::is_live(&jti0),
            "the previous token stays valid through the grace window"
        );

        // Closing the session ends the loop and the file goes with it.
        agent_tokens::revoke_session(sid);
        tokio::task::yield_now().await;
        tokio::time::advance(std::time::Duration::from_secs(2)).await;
        tokio::task::yield_now().await;
        assert!(
            !token_file::path_for(&root, sid).exists(),
            "the file must not outlive the session"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Une seule boucle par session : un second spawn pour le même identifiant rend la main
    /// sans démarrer de tâche ni réécrire le fichier.
    #[tokio::test(start_paused = true)]
    async fn a_second_spawn_for_the_same_session_is_a_no_op() {
        let root = std::env::temp_dir().join(format!("po-renewal-{}", uuid::Uuid::new_v4()));
        let sid = "sess-renewal-duplicate";
        let binding = AgentSessionBinding {
            session_id: sid.to_string(),
            ceiling: Some("default".to_string()),
            tool_profile: None,
            third_party: false,
        };
        let (token0, jti0) = generate_session_token(&human(), Some(&binding), SECRET, 2).unwrap();
        agent_tokens::register(&jti0, Some(sid));
        token_file::write(&root, sid, &token0).unwrap();

        spawn(
            root.clone(),
            sid.to_string(),
            jti0.clone(),
            human(),
            Some(binding.clone()),
            SECRET.to_string(),
            2,
        );
        // The guard has already seen this session: the second spawn returns at once.
        spawn(
            root.clone(),
            sid.to_string(),
            jti0.clone(),
            human(),
            Some(binding),
            SECRET.to_string(),
            2,
        );

        tokio::task::yield_now().await;
        // Nothing renewed before the lifetime: the file still carries the original token.
        assert_eq!(
            std::fs::read_to_string(token_file::path_for(&root, sid))
                .unwrap()
                .trim(),
            token0.trim()
        );

        agent_tokens::revoke_session(sid);
        let _ = std::fs::remove_dir_all(&root);
    }
}
