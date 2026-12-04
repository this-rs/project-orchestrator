//! Engine-side authority of the private channel (desktop, no HTTP listener).
//!
//! The channel ([`super::channel`]) carries MCP JSON-RPC. Who may connect, and as
//! whom, is decided here: [`ChannelAuthority::authenticate`] turns a handshake
//! credential into the engine's own [`ChannelCaps`] (profile, canonical session,
//! bearer and vault token the ENGINE presents). The peer supplies only the credential.
//!
//! - **auth ON**: the credential is the session's signed JWT (`PO_AUTH_TOKEN`). It is
//!   verified with the engine secret, must be an agent session token, and its `jti`
//!   must be live in [`agent_tokens`]. The bearer the engine presents is that token;
//!   the vault token is minted by the ENGINE for the same session, never taken from
//!   the peer. `close_session` revokes the session, and the channel re-checks on
//!   every message.
//! - **auth OFF**: there is no secret to sign with, so the engine mints an opaque
//!   per-session token, registered in [`agent_tokens`] under its session. It carries
//!   the profile and session it was minted with, and no bearer and no vault token.
//!
//! Neither mode opens an HTTP listener or falls back to one.

use crate::auth::agent_tokens;
use crate::auth::jwt::{agent_session_binding, decode_jwt, generate_vault_token};
use crate::auth::tool_profile::ToolProfile;
use crate::mcp::channel::ChannelCaps;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Marker the engine sets on every native child. A child that carries it never
/// reaches the engine over HTTP, whatever else its environment holds (a `.env` in
/// the chat's directory, for instance, can supply `PO_SERVER_URL`).
pub const TRANSPORT_ENV: &str = "PO_MCP_TRANSPORT";
pub const NATIVE_TRANSPORT: &str = "native";

/// Whether the environment marks the child as native. `get` reads one variable.
pub fn native_marked(get: impl Fn(&str) -> Option<String>) -> bool {
    get(TRANSPORT_ENV).as_deref() == Some(NATIVE_TRANSPORT)
}

/// How the `mcp_server` children of an engine reach it.
#[derive(Clone, Default)]
pub enum McpTransport {
    /// HTTP on loopback (`orchestrator serve`, remote agents): `PO_SERVER_URL`.
    #[default]
    Http,
    /// Native desktop (no HTTP listener): the private channel, or NOTHING when it
    /// could not be bound. Never `PO_SERVER_URL`.
    Native(Option<Arc<ChannelAuthority>>),
}

impl McpTransport {
    pub fn is_native(&self) -> bool {
        matches!(self, Self::Native(_))
    }

    pub fn authority(&self) -> Option<&Arc<ChannelAuthority>> {
        match self {
            Self::Native(authority) => authority.as_ref(),
            Self::Http => None,
        }
    }
}

#[derive(Clone)]
struct Minted {
    session_id: String,
    profile: ToolProfile,
}

/// The engine's channel authority: where it listens, the secret that signs session
/// tokens (auth ON), the lifetime of the vault tokens it mints, and the tokens it
/// minted while auth is OFF.
pub struct ChannelAuthority {
    endpoint: PathBuf,
    jwt_secret: Option<String>,
    vault_ttl_secs: u64,
    minted: Mutex<HashMap<String, Minted>>,
}

impl ChannelAuthority {
    /// `jwt_secret` is `Some` exactly when auth is ON.
    pub fn new(endpoint: PathBuf, jwt_secret: Option<String>, vault_ttl_secs: u64) -> Self {
        Self {
            endpoint,
            jwt_secret,
            vault_ttl_secs,
            minted: Mutex::new(HashMap::new()),
        }
    }

    /// The endpoint the channel server listens on (`PO_MCP_CHANNEL` for the child).
    pub fn endpoint(&self) -> &Path {
        &self.endpoint
    }

    /// Mint a handshake token for one session, with auth OFF. Revoked with the
    /// session through [`agent_tokens::revoke_session`]. `None` in auth ON.
    pub fn mint_offline(&self, session_id: &str, profile: ToolProfile) -> Option<String> {
        if self.jwt_secret.is_some() {
            return None;
        }
        let token = format!(
            "{}{}",
            uuid::Uuid::new_v4().simple(),
            uuid::Uuid::new_v4().simple()
        );
        agent_tokens::register(&token, Some(session_id));
        let mut minted = self.minted.lock().ok()?;
        // Tokens of closed sessions are dead already: drop them so the map stays bounded.
        minted.retain(|t, _| agent_tokens::is_live(t));
        minted.insert(
            token.clone(),
            Minted {
                session_id: session_id.to_string(),
                profile,
            },
        );
        Some(token)
    }

    /// Turn a handshake credential into the engine's own caps, or refuse it.
    pub fn authenticate(&self, token: &str) -> Option<ChannelCaps> {
        match &self.jwt_secret {
            Some(secret) => self.authenticate_jwt(token, secret),
            None => {
                if !agent_tokens::is_live(token) {
                    return None;
                }
                let minted = self.minted.lock().ok()?.get(token)?.clone();
                Some(ChannelCaps {
                    tool_profile: minted.profile,
                    session_id: Some(minted.session_id),
                    auth_token: None,
                    vault_token: None,
                })
            }
        }
    }

    fn authenticate_jwt(&self, token: &str, secret: &str) -> Option<ChannelCaps> {
        let claims = decode_jwt(token, secret).ok()?;
        let jti = claims.jti.as_deref()?;
        if !agent_tokens::is_live(jti) {
            return None;
        }
        let binding = agent_session_binding(&claims)?;
        // The effective profile, exactly as the HTTP middleware computes it: a third
        // party's `full` is what trust grants (H6), so out of trust since the token was
        // minted it is restricted again. Decided BEFORE any vault access.
        let mut profile = ToolProfile::from_name(binding.tool_profile.as_deref());
        if binding.third_party
            && profile == ToolProfile::Full
            && agent_tokens::is_out_of_trust(&binding.session_id)
        {
            profile = ToolProfile::Restricted;
        }
        // Vault only for a profile that holds the `vault` tool, minted by the engine for
        // this session from the claims it just verified (never taken from the peer).
        let vault = if profile.allows_tool("vault") {
            // Liveness is per session, so recording it on every message keeps
            // the registry at one entry: the token is re-minted per message
            // (#1398, and the native channel is what makes renewal cheap).
            agent_tokens::register_vault(&binding.session_id);
            generate_vault_token(&claims, &binding.session_id, secret, self.vault_ttl_secs).ok()
        } else {
            None
        };
        Some(ChannelCaps {
            tool_profile: profile,
            session_id: Some(binding.session_id),
            auth_token: Some(token.to_string()),
            vault_token: vault,
        })
    }

    /// The validator the current [`super::channel::ChannelServer`] takes. The channel
    /// calls it on every message, so a revoked session stops at once.
    pub fn validator(
        self: &Arc<Self>,
    ) -> impl Fn(&str) -> Option<ChannelCaps> + Send + Sync + 'static {
        let authority = Arc::clone(self);
        move |token: &str| authority.authenticate(token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::jwt::{
        generate_session_token, vault_token_session, AgentSessionBinding, Claims,
    };

    const SECRET: &str = "channel-caps-test-secret";
    const TTL: u64 = 3600;

    fn off() -> Arc<ChannelAuthority> {
        Arc::new(ChannelAuthority::new(
            PathBuf::from("/tmp/unused-po-mcp.sock"),
            None,
            TTL,
        ))
    }

    fn on() -> Arc<ChannelAuthority> {
        Arc::new(ChannelAuthority::new(
            PathBuf::from("/tmp/unused-po-mcp.sock"),
            Some(SECRET.to_string()),
            TTL,
        ))
    }

    fn account() -> Claims {
        Claims {
            sub: "user-1".into(),
            email: "user@example.test".into(),
            name: "User".into(),
            iat: 0,
            exp: 0,
            token_type: None,
            scope: None,
            jti: None,
        }
    }

    /// A live signed session token, as the chat manager mints it.
    fn session_token(session: &str, profile: Option<&str>, secret: &str) -> String {
        session_token_of(session, profile, secret, false)
    }

    fn session_token_of(
        session: &str,
        profile: Option<&str>,
        secret: &str,
        third_party: bool,
    ) -> String {
        let binding = AgentSessionBinding {
            session_id: session.to_string(),
            ceiling: Some("default".to_string()),
            tool_profile: profile.map(str::to_string),
            third_party,
        };
        let (token, jti) =
            generate_session_token(&account(), Some(&binding), secret, 3600).unwrap();
        agent_tokens::register(&jti, Some(session));
        token
    }

    #[test]
    fn native_is_marked_by_the_engine_and_a_decoy_url_changes_nothing() {
        let marked = |k: &str| match k {
            TRANSPORT_ENV => Some(NATIVE_TRANSPORT.to_string()),
            // A decoy the child's `.env` could supply: it must not win.
            "PO_SERVER_URL" => Some("http://127.0.0.1:9".to_string()),
            _ => None,
        };
        assert!(native_marked(marked));
        assert!(!native_marked(|_| None));
        assert!(!native_marked(
            |k| (k == TRANSPORT_ENV).then(|| "http".to_string())
        ));
    }

    #[test]
    fn transport_defaults_to_http_and_native_is_explicit_without_an_authority() {
        assert!(!McpTransport::default().is_native());
        let unbound = McpTransport::Native(None);
        assert!(unbound.is_native(), "native does not depend on the bind");
        assert!(unbound.authority().is_none());
        assert!(McpTransport::Native(Some(off())).authority().is_some());
        assert!(McpTransport::Http.authority().is_none());
    }

    #[test]
    fn auth_off_caps_carry_the_minted_session_and_profile_and_nothing_else() {
        let authority = off();
        let token = authority
            .mint_offline("caps-off-a", ToolProfile::ReadOnly)
            .unwrap();
        let caps = authority.authenticate(&token).expect("minted token");
        assert_eq!(caps.session_id.as_deref(), Some("caps-off-a"));
        assert_eq!(caps.tool_profile, ToolProfile::ReadOnly);
        assert!(caps.auth_token.is_none() && caps.vault_token.is_none());
        assert!(authority.authenticate("not-minted-here").is_none());
        assert!(authority.authenticate("").is_none());
    }

    #[test]
    fn auth_off_token_is_revoked_with_its_session() {
        let authority = off();
        let token = authority
            .mint_offline("caps-off-b", ToolProfile::Restricted)
            .unwrap();
        assert!(authority.authenticate(&token).is_some());
        agent_tokens::revoke_session("caps-off-b");
        assert!(authority.authenticate(&token).is_none());
        // Minting again prunes the dead one: the map does not grow with closed sessions.
        let _ = authority.mint_offline("caps-off-b2", ToolProfile::Full);
        assert_eq!(authority.minted.lock().unwrap().len(), 1);
    }

    #[test]
    fn auth_off_tokens_are_distinct_per_mint() {
        let authority = off();
        let a = authority
            .mint_offline("caps-off-c", ToolProfile::Full)
            .unwrap();
        let b = authority
            .mint_offline("caps-off-c", ToolProfile::Full)
            .unwrap();
        assert_ne!(a, b);
        assert_eq!(a.len(), 64);
    }

    /// #1398 : the native channel mints a vault token on EVERY message. Liveness
    /// being keyed by session, the registry must not grow with the number of
    /// messages — this is what makes the `jti` per message affordable.
    #[test]
    fn a_vault_mint_per_message_does_not_grow_the_registry() {
        let authority = on();
        let token = session_token("caps-vault-bound", Some("full"), SECRET);
        let before = agent_tokens::vault_live_count();

        for _ in 0..1000 {
            let caps = authority.authenticate(&token).expect("a live session");
            assert!(
                caps.vault_token.is_some(),
                "a full profile holds the vault tool"
            );
        }

        let after = agent_tokens::vault_live_count();
        // The family is keyed by SESSION, so 1000 mints cannot cost 1000
        // entries. The bound is asserted with a wide margin on purpose: other
        // tests run in parallel and register their own sessions, so the exact
        // number is not ours to pin — "not one per message" is.
        assert!(
            after.saturating_sub(before) < 100,
            "1000 mints must not add one entry each, got {before} -> {after}"
        );
        agent_tokens::revoke_session("caps-vault-bound");
    }

    #[test]
    fn auth_on_never_mints_an_offline_token() {
        assert!(on().mint_offline("caps-on-m", ToolProfile::Full).is_none());
    }

    #[test]
    fn auth_on_caps_are_the_engine_view_of_a_live_signed_session() {
        let authority = on();
        let token = session_token("caps-on-a", Some("read_only"), SECRET);
        let caps = authority.authenticate(&token).expect("signed live token");
        assert_eq!(caps.session_id.as_deref(), Some("caps-on-a"));
        assert_eq!(caps.tool_profile, ToolProfile::ReadOnly);
        // The bearer the engine presents is the very token it verified.
        assert_eq!(caps.auth_token.as_deref(), Some(token.as_str()));
        // A read-only profile holds no `vault` tool: no vault token.
        assert!(caps.vault_token.is_none());
        // The validator the channel calls gives the same answer.
        let validate = authority.validator();
        assert_eq!(
            validate(&token).map(|c| c.tool_profile),
            Some(ToolProfile::ReadOnly)
        );
    }

    #[test]
    fn auth_on_full_session_gets_an_engine_minted_vault_token_for_itself() {
        let authority = on();
        let token = session_token("caps-on-v", None, SECRET);
        let caps = authority.authenticate(&token).unwrap();
        let vault = caps.vault_token.expect("engine-minted vault token");
        let claims = decode_jwt(&vault, SECRET).unwrap();
        assert_eq!(vault_token_session(&claims), Some("caps-on-v"));
    }

    #[test]
    fn auth_on_third_party_out_of_trust_is_restricted_and_loses_the_vault() {
        let authority = on();
        let token = session_token_of("caps-on-t", None, SECRET, true);
        let trusted = authority.authenticate(&token).unwrap();
        assert_eq!(trusted.tool_profile, ToolProfile::Full);
        assert!(trusted.vault_token.is_some());
        // Leaves trust: same token, narrower caps, no vault — what the protocol must
        // notice on its next message (close or rebuild the connection's transport).
        agent_tokens::set_out_of_trust("caps-on-t", true);
        let out = authority.authenticate(&token).unwrap();
        assert_eq!(out.tool_profile, ToolProfile::Restricted);
        assert!(out.vault_token.is_none());
        // Back in trust: full again.
        agent_tokens::set_out_of_trust("caps-on-t", false);
        assert_eq!(
            authority.authenticate(&token).unwrap().tool_profile,
            ToolProfile::Full
        );
    }

    #[test]
    fn auth_on_token_without_profile_is_full_and_a_revoked_one_is_refused() {
        let authority = on();
        let token = session_token("caps-on-b", None, SECRET);
        assert_eq!(
            authority.authenticate(&token).unwrap().tool_profile,
            ToolProfile::Full
        );
        agent_tokens::revoke_session("caps-on-b");
        assert!(authority.authenticate(&token).is_none());
    }

    #[test]
    fn auth_on_refuses_a_token_signed_with_another_secret() {
        let forged = session_token("caps-on-f", None, "another-secret");
        assert!(on().authenticate(&forged).is_none());
    }

    #[test]
    fn auth_on_refuses_garbage_and_an_offline_token() {
        let authority = on();
        assert!(authority.authenticate("garbage").is_none());
        let offline = off().mint_offline("caps-on-d", ToolProfile::Full).unwrap();
        assert!(authority.authenticate(&offline).is_none());
    }
}
