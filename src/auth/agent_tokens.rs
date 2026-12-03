//! Live `agent_session` tokens.
//!
//! A chat session's MCP subprocess authenticates with a JWT that sits in the
//! agent's environment — and, for a third-party CLI, in that CLI's config file.
//! A signature and an expiry are not enough for such a token: it must stop
//! working when the session it was minted for is closed.
//!
//! This is an ALLOW list, not a revocation list: a `jti` is valid only while it
//! is registered here. The registry lives in memory, so a server restart
//! invalidates every agent token — which is correct, since a restart also kills
//! every agent subprocess that held one (they are children of the server and
//! each resume mints a fresh token).
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::{HashMap, HashSet};
use std::sync::{LazyLock, RwLock};

/// `jti` → session id (`None` for a token minted without a session).
static LIVE: LazyLock<RwLock<HashMap<String, Option<String>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// Tokens a session's renewal has SUPERSEDED, kept usable for a grace window:
/// `jti → (deadline, session)`.
///
/// [`register`] drops a session's previous token outright, which is right at
/// spawn (the previous holder is gone) and wrong at RENEWAL: the running process
/// still presents the old token until it picks the new one up, so dropping it
/// would turn every renewal into a race — the very failure the renewal is there
/// to remove (#1398, lot 2).
struct Retiring {
    /// Until when the superseded token stays valid.
    deadline: std::time::Instant,
    /// The session it belonged to, so closing that session drops it early.
    session: Option<String>,
}

static RETIRING: LazyLock<RwLock<HashMap<String, Retiring>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// How long a renewed session keeps presenting its previous token as valid.
const RENEWAL_OVERLAP: std::time::Duration = std::time::Duration::from_secs(120);

/// Sessions taken out of `trust` after their token was minted (H6). A third
/// party's `full` profile is what trust grants it: the token, minted once, keeps
/// saying `full`, so the REST boundary reads this set to apply the restricted
/// profile while the session is out of trust.
static OUT_OF_TRUST: LazyLock<RwLock<HashSet<String>>> =
    LazyLock::new(|| RwLock::new(HashSet::new()));

/// Register a freshly minted token. Minting a token for a session supersedes
/// the tokens that session held before: a new token is minted only when the
/// agent process is (re)spawned, so the previous holder is gone. The new token
/// is minted for the session's current mode: it is no longer out of trust.
pub fn register(jti: &str, session_id: Option<&str>) {
    #[cfg(test)]
    if let Some(sid) = session_id {
        MINTED
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .entry(sid.to_string())
            .or_default()
            .push(jti.to_string());
    }
    let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
    if let Some(sid) = session_id {
        live.retain(|_, s| s.as_deref() != Some(sid));
        set_out_of_trust(sid, false);
    }
    live.insert(jti.to_string(), session_id.map(str::to_string));
}

/// Register the token that REPLACES a session's current one, keeping the
/// previous one valid for [`RENEWAL_OVERLAP`] (or `grace`).
///
/// Returns how many previous tokens were retired — 0 when the session held none
/// (a first mint, which should use [`register`] instead).
pub fn register_renewal(jti: &str, session_id: &str) -> usize {
    register_renewal_with(jti, session_id, RENEWAL_OVERLAP)
}

/// [`register_renewal`] with an explicit grace window: `Duration::ZERO` means
/// "no overlap", which is exactly [`register`]'s behaviour and what the tests
/// use to show what a renewal without the window would cost.
pub fn register_renewal_with(jti: &str, session_id: &str, grace: std::time::Duration) -> usize {
    let deadline = std::time::Instant::now() + grace;
    let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
    let mut retiring = RETIRING.write().unwrap_or_else(|e| e.into_inner());

    let superseded: Vec<String> = live
        .iter()
        .filter(|(_, s)| s.as_deref() == Some(session_id))
        .map(|(old, _)| old.clone())
        .collect();
    for old in &superseded {
        live.remove(old);
        retiring.insert(
            old.clone(),
            Retiring {
                deadline,
                session: Some(session_id.to_string()),
            },
        );
    }
    live.insert(jti.to_string(), Some(session_id.to_string()));
    superseded.len()
}

/// Record that a live session left `trust` (`true`) or came back to it.
pub fn set_out_of_trust(session_id: &str, out: bool) {
    let mut set = OUT_OF_TRUST.write().unwrap_or_else(|e| e.into_inner());
    if out {
        set.insert(session_id.to_string());
    } else {
        set.remove(session_id);
    }
}

/// Whether the session left `trust` after its token was minted.
pub fn is_out_of_trust(session_id: &str) -> bool {
    OUT_OF_TRUST
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains(session_id)
}

/// Whether a token is still usable — registered, or retired but inside its
/// renewal grace window.
pub fn is_live(jti: &str) -> bool {
    let registered = {
        let live = LIVE.read().unwrap_or_else(|e| e.into_inner());
        live.contains_key(jti)
    };
    if registered {
        return true;
    }
    let mut retiring = RETIRING.write().unwrap_or_else(|e| e.into_inner());
    match retiring.get(jti) {
        Some(r) if r.deadline > std::time::Instant::now() => true,
        Some(_) => {
            // Past its window: swept on the way out, so the map stays bounded.
            retiring.remove(jti);
            false
        }
        None => false,
    }
}

/// Sessions whose `nexus-tools` profile token (B40) is live. Kept apart from [`LIVE`]: that map
/// is keyed by `jti` and a new entry there supersedes the session's other tokens, which would
/// revoke the project-orchestrator token of the very same session.
static TOOLS_LIVE: LazyLock<RwLock<std::collections::HashSet<String>>> =
    LazyLock::new(|| RwLock::new(std::collections::HashSet::new()));

/// Sessions whose **vault token** is live (decision 5f…, lot 1 of #1398). Kept apart from
/// [`LIVE`] for the same reason as [`TOOLS_LIVE`]: `LIVE` is keyed by `jti`, and `register`
/// there supersedes the session's other tokens — a vault `jti` in it would revoke the very
/// `agent_session` token of the same session.
///
/// Keyed by SESSION, not by `jti`, on purpose: the native channel mints a vault token on
/// EVERY message (`mcp::channel_caps`), so a `jti`-keyed registry would grow without bound.
/// Here the entry is one per session whatever the number of mints, and revocation — which is
/// per session, at close — loses nothing.
static VAULT_LIVE: LazyLock<RwLock<HashSet<String>>> =
    LazyLock::new(|| RwLock::new(HashSet::new()));

/// Record that a session holds a vault token. Idempotent: the native channel calls it on
/// every message it serves.
pub fn register_vault(session_id: &str) {
    VAULT_LIVE
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(session_id.to_string());
}

/// Whether a session may present a vault token: it holds one, and it has not been closed.
/// Fail closed — an unknown session is not live.
pub fn vault_live(session_id: &str) -> bool {
    VAULT_LIVE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains(session_id)
}

/// Number of live vault sessions — for the bound test only.
#[cfg(test)]
pub fn vault_live_count() -> usize {
    VAULT_LIVE.read().unwrap_or_else(|e| e.into_inner()).len()
}

/// Registers the `nexus-tools` profile token minted for a session. A new one (the session is
/// resumed, the process restarted) replaces the previous: the key is per process.
pub fn register_tools(session_id: &str) {
    TOOLS_LIVE
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(session_id.to_string());
}

/// Whether the session's `nexus-tools` token is still usable.
pub fn tools_live(session_id: &str) -> bool {
    TOOLS_LIVE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains(session_id)
}

/// Sessions whose `nexus-tools` was launched `--unscoped` (decision fce98b8a), and whether the
/// lift still holds: `true` while the session stays in trust as a person chose it, `false` once
/// it left trust. The process keeps its roots unenforced until it is relaunched, so while the
/// value is `false` the backend confines the file tools itself ([`must_confine_unscoped`]).
static UNSCOPED: LazyLock<RwLock<HashMap<String, bool>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// Records how the session's `nexus-tools` was just launched: `--unscoped` (the lift holds) or
/// not (nothing to confine).
pub fn set_launched_unscoped(session_id: &str, unscoped: bool) {
    let mut map = UNSCOPED.write().unwrap_or_else(|e| e.into_inner());
    if unscoped {
        map.insert(session_id.to_string(), true);
    } else {
        map.remove(session_id);
    }
}

/// Whether the lift of a session launched `--unscoped` still holds. No effect on a session
/// launched scoped: a lift chosen later takes effect at its next launch.
pub fn set_scope_lift_live(session_id: &str, live: bool) {
    if let Some(value) = UNSCOPED
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .get_mut(session_id)
    {
        *value = live;
    }
}

/// Whether the session's `nexus-tools` runs `--unscoped` and the lift holds: what the session
/// reports as `file_scope: "unscoped"` in its capabilities.
pub fn is_scope_lifted(session_id: &str) -> bool {
    UNSCOPED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(session_id)
        .is_some_and(|live| *live)
}

/// Sessions where a PERSON chose trust and it still holds: the owner switched to it (REST create
/// or WebSocket switch on their own session), and the session has not left it since. Read by the
/// network gate: Rock'n roll opens the network only for a session a person put in trust, never
/// for one that is merely in `bypassPermissions` (the runner, a protocol executor, a delegated
/// task, a session nobody owns), and the same flag as the file-scope lift
/// ([`set_scope_lift_live`]) feeds it, set and cleared at the same two places.
static PERSON_TRUST: LazyLock<RwLock<HashSet<String>>> =
    LazyLock::new(|| RwLock::new(HashSet::new()));

/// Records whether a person's choice of trust holds for the session.
pub fn set_person_trust(session_id: &str, holds: bool) {
    let mut set = PERSON_TRUST.write().unwrap_or_else(|e| e.into_inner());
    if holds {
        set.insert(session_id.to_string());
    } else {
        set.remove(session_id);
    }
}

/// Whether a person's choice of trust holds for the session right now.
pub fn person_trust(session_id: &str) -> bool {
    PERSON_TRUST
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains(session_id)
}

/// Whether the session's `nexus-tools` runs `--unscoped` while its lift no longer holds: the
/// backend must then refuse every file tool call outside the session's directories.
pub fn must_confine_unscoped(session_id: &str) -> bool {
    UNSCOPED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(session_id)
        .is_some_and(|live| !live)
}

/// Revoke every token minted for a session: the `agent_session` JWTs, the `nexus-tools`
/// profile token and the vault token. Returns how many were revoked.
pub fn revoke_session(session_id: &str) -> usize {
    let vault = usize::from(
        VAULT_LIVE
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(session_id),
    );
    set_out_of_trust(session_id, false);
    set_person_trust(session_id, false);
    UNSCOPED
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .remove(session_id);
    let tools = usize::from(
        TOOLS_LIVE
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(session_id),
    );
    // A closed session must not stay reachable through a retired token's grace
    // window: closing is the one authority, renewal never outlives it.
    let retiring = {
        let mut retiring = RETIRING.write().unwrap_or_else(|e| e.into_inner());
        let holding = retiring
            .iter()
            .filter(|(_, r)| r.session.as_deref() == Some(session_id))
            .count();
        retiring.retain(|_, r| r.session.as_deref() != Some(session_id));
        holding
    };
    let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
    let before = live.len();
    live.retain(|_, s| s.as_deref() != Some(session_id));
    before - live.len() + tools + vault + retiring
}

/// Revoke the token `jti` minted for `session_id` — and only it: another token of the
/// session (a concurrent resume that succeeded) is untouched — with the session's
/// `nexus-tools` profile token, which is kept per session. Returns how many were revoked.
pub fn revoke_minted(session_id: &str, jti: &str) -> usize {
    let tools = usize::from(
        TOOLS_LIVE
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(session_id),
    );
    let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
    let own = live
        .get(jti)
        .is_some_and(|s| s.as_deref() == Some(session_id));
    if own {
        live.remove(jti);
    }
    usize::from(own) + tools
}

/// Every `jti` ever registered for a session, live or not: what a test reads to prove a
/// token WAS minted before it checks that none is left.
#[cfg(test)]
static MINTED: LazyLock<RwLock<HashMap<String, Vec<String>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

#[cfg(test)]
pub fn minted_for(session_id: &str) -> Vec<String> {
    MINTED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(session_id)
        .cloned()
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    #[test]
    fn a_registered_token_is_live_until_its_session_is_revoked() {
        register("jti-a", Some("sess-a"));
        register("jti-b", Some("sess-b"));
        assert!(is_live("jti-a"));
        assert_eq!(revoke_session("sess-a"), 1);
        assert!(!is_live("jti-a"));
        assert!(is_live("jti-b"), "another session's token is untouched");
        revoke_session("sess-b");
    }

    #[test]
    fn an_unknown_token_is_not_live() {
        assert!(!is_live("never-registered"));
    }

    /// #1398 : the vault token has its own liveness, keyed by session — and it
    /// must survive a resume (which mints a new agent token) to die only when
    /// the session closes.
    #[test]
    fn the_vault_token_lives_and_dies_with_its_session_alone() {
        let sid = "sess-vault-a";
        register_vault(sid);
        assert!(vault_live(sid));

        // A resume mints a new agent_session token for the same session; that
        // `register` supersedes the session's tokens in LIVE and must leave the
        // vault family alone.
        register("jti-vault-a", Some(sid));
        assert!(vault_live(sid), "a resume must not revoke the vault token");

        // Closing the session revokes both credentials of the session.
        assert_eq!(revoke_session(sid), 2, "agent token + vault token");
        assert!(!vault_live(sid));
        assert!(!is_live("jti-vault-a"));
    }

    /// #1398, lot 2 : a renewal must NOT drop the token the running process is
    /// still presenting — otherwise every renewal is a race.
    #[test]
    fn a_renewed_session_keeps_its_previous_token_for_the_grace_window() {
        let sid = "sess-renew-a";
        register("jti-renew-old", Some(sid));
        let retired =
            register_renewal_with("jti-renew-new", sid, std::time::Duration::from_secs(60));

        assert_eq!(retired, 1, "the previous token is retired, not dropped");
        assert!(is_live("jti-renew-new"), "the fresh token works");
        assert!(
            is_live("jti-renew-old"),
            "the token still in the child's hand must work during the window"
        );
        revoke_session(sid);
        assert!(!is_live("jti-renew-old"));
        assert!(!is_live("jti-renew-new"));
    }

    /// The window is what buys the overlap: with NO grace, a renewal kills the
    /// token the child is still presenting — exactly the race this exists to
    /// prevent. This is the rouge-sans of the window.
    #[test]
    fn without_a_grace_window_a_renewal_cuts_the_previous_token_at_once() {
        let sid = "sess-renew-b";
        register("jti-renew-b-old", Some(sid));
        register_renewal_with("jti-renew-b-new", sid, std::time::Duration::ZERO);

        assert!(is_live("jti-renew-b-new"));
        assert!(
            !is_live("jti-renew-b-old"),
            "no overlap: the old token dies the moment the new one is minted"
        );
        revoke_session(sid);
    }

    /// Closing the session is the ONE authority: renewal never outlives it, not
    /// even through a grace window.
    #[test]
    fn closing_a_session_drops_its_retiring_tokens_too() {
        let sid = "sess-renew-c";
        register("jti-renew-c-old", Some(sid));
        register_renewal_with("jti-renew-c-new", sid, std::time::Duration::from_secs(3600));
        assert!(is_live("jti-renew-c-old"));

        let revoked = revoke_session(sid);
        assert!(revoked >= 2, "agent token + retiring token, got {revoked}");
        assert!(!is_live("jti-renew-c-old"));
        assert!(!is_live("jti-renew-c-new"));
    }

    /// A retired token is swept once its window has passed, so the map cannot
    /// grow with every renewal a long session makes.
    #[test]
    fn a_retired_token_is_swept_out_once_its_window_passes() {
        let sid = "sess-renew-d";
        register("jti-renew-d-old", Some(sid));
        register_renewal_with("jti-renew-d-new", sid, std::time::Duration::ZERO);

        assert!(!is_live("jti-renew-d-old"));
        // Two lookups: the first notices the deadline, the second finds nothing.
        assert!(!is_live("jti-renew-d-old"));
        assert!(is_live("jti-renew-d-new"));
        revoke_session(sid);
    }

    /// Fail closed: a session nobody registered has no vault access at all.
    #[test]
    fn an_unknown_session_has_no_vault_access() {
        assert!(!vault_live("never-registered-vault"));
    }

    #[test]
    fn a_new_token_for_a_session_supersedes_the_previous_one() {
        register("jti-old", Some("sess-respawn"));
        register("jti-new", Some("sess-respawn"));
        assert!(!is_live("jti-old"));
        assert!(is_live("jti-new"));
        revoke_session("sess-respawn");
    }

    #[test]
    fn a_persons_choice_of_trust_is_per_session_and_dies_with_the_session() {
        assert!(
            !person_trust("sess-pt"),
            "nobody chose trust: closed by default"
        );
        set_person_trust("sess-pt", true);
        assert!(person_trust("sess-pt"));
        assert!(!person_trust("sess-other"), "another session is untouched");
        set_person_trust("sess-pt", false);
        assert!(!person_trust("sess-pt"), "leaving trust takes it back");
        set_person_trust("sess-pt", true);
        revoke_session("sess-pt");
        assert!(!person_trust("sess-pt"), "a closed session keeps nothing");
    }

    #[test]
    fn a_token_without_a_session_is_not_swept_by_a_session_revocation() {
        register("jti-free", None);
        revoke_session("anything");
        assert!(is_live("jti-free"));
    }
}
