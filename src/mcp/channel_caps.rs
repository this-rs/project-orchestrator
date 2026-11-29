//! Session capabilities of the engine's private channel (desktop, no HTTP listener).
//!
//! The channel ([`super::channel`]) carries MCP JSON-RPC and knows nothing of
//! sessions. This module decides who may connect, and as whom:
//!
//! - **auth ON**: the handshake credential is the session's signed JWT
//!   (`PO_AUTH_TOKEN`). It is verified with the engine secret, must be an agent
//!   session token, and its `jti` must be live in [`agent_tokens`]. When the peer
//!   also presents its vault token, that one must verify and be bound to the SAME
//!   session. `close_session` revokes the session token like any other.
//! - **auth OFF**: there is no secret to sign with, so the engine mints an opaque
//!   per-session token, registers it in [`agent_tokens`] under its session (the same
//!   revocation path), and keeps the identity it was minted with. A token that was
//!   not minted here is never accepted, and a vault token is refused (none exists).
//!
//! Neither mode opens an HTTP listener or falls back to one: [`McpTransport`] is the
//! explicit state the chat manager reads, and it does not depend on the channel
//! having bound.

use crate::auth::agent_tokens;
use crate::auth::jwt::{agent_session_binding, decode_jwt, vault_token_session};
use crate::auth::tool_profile::ToolProfile;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// How the `mcp_server` children of an engine reach it.
#[derive(Clone, Default)]
pub enum McpTransport {
    /// HTTP on loopback (`orchestrator serve`, remote agents): `PO_SERVER_URL`.
    #[default]
    Http,
    /// Native desktop (no HTTP listener): the private channel, or NOTHING when it
    /// could not be bound. Never `PO_SERVER_URL`: an HTTP fallback would reach a
    /// port nobody opened, or someone else's.
    Native(Option<Arc<ChannelCaps>>),
}

impl McpTransport {
    pub fn is_native(&self) -> bool {
        matches!(self, Self::Native(_))
    }

    pub fn channel(&self) -> Option<&Arc<ChannelCaps>> {
        match self {
            Self::Native(channel) => channel.as_ref(),
            Self::Http => None,
        }
    }
}

/// Who a validated handshake is: the canonical session identity, not only a profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelIdentity {
    /// The chat session the credential is bound to.
    pub session_id: String,
    /// The tool profile the session was granted.
    pub profile: ToolProfile,
    /// The account behind the session (auth ON). `None` in auth OFF.
    pub subject: Option<String>,
    pub email: Option<String>,
}

#[derive(Clone)]
struct Minted {
    session_id: String,
    profile: ToolProfile,
}

/// What the engine offers its private channel: where it listens, the secret that
/// signs session tokens (auth ON), and the tokens it minted while auth is OFF.
pub struct ChannelCaps {
    endpoint: PathBuf,
    jwt_secret: Option<String>,
    minted: Mutex<HashMap<String, Minted>>,
}

impl ChannelCaps {
    /// `jwt_secret` is `Some` exactly when auth is ON.
    pub fn new(endpoint: PathBuf, jwt_secret: Option<String>) -> Self {
        Self {
            endpoint,
            jwt_secret,
            minted: Mutex::new(HashMap::new()),
        }
    }

    /// The socket the channel server listens on (`PO_MCP_CHANNEL` for the child).
    pub fn endpoint(&self) -> &Path {
        &self.endpoint
    }

    /// Mint a handshake token for one session, with auth OFF. Revoked with the
    /// session through [`agent_tokens::revoke_session`]. `None` in auth ON: a token
    /// there is the signed one, never this.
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

    /// Validate a handshake and return the canonical identity it stands for.
    /// `vault_token` is the peer's `PO_VAULT_TOKEN`, when it presents one.
    pub fn authenticate(&self, token: &str, vault_token: Option<&str>) -> Option<ChannelIdentity> {
        match &self.jwt_secret {
            Some(secret) => authenticate_jwt(token, vault_token, secret),
            None => {
                if vault_token.is_some() || !agent_tokens::is_live(token) {
                    return None;
                }
                let minted = self.minted.lock().ok()?.get(token)?.clone();
                Some(ChannelIdentity {
                    session_id: minted.session_id,
                    profile: minted.profile,
                    subject: None,
                    email: None,
                })
            }
        }
    }

    /// The handshake validator the current [`super::channel::ChannelServer`] ABI
    /// takes: the profile of the identity [`Self::authenticate`] returns.
    pub fn validator(
        self: &Arc<Self>,
    ) -> impl Fn(&str) -> Option<ToolProfile> + Send + Sync + 'static {
        let caps = Arc::clone(self);
        move |token: &str| {
            caps.authenticate(token, None)
                .map(|identity| identity.profile)
        }
    }
}

fn authenticate_jwt(
    token: &str,
    vault_token: Option<&str>,
    secret: &str,
) -> Option<ChannelIdentity> {
    let claims = decode_jwt(token, secret).ok()?;
    let jti = claims.jti.as_deref()?;
    if !agent_tokens::is_live(jti) {
        return None;
    }
    let binding = agent_session_binding(&claims)?;
    if let Some(vault) = vault_token {
        let vault_claims = decode_jwt(vault, secret).ok()?;
        if vault_token_session(&vault_claims)? != binding.session_id {
            return None;
        }
    }
    Some(ChannelIdentity {
        profile: ToolProfile::from_name(binding.tool_profile.as_deref()),
        session_id: binding.session_id,
        subject: Some(claims.sub.clone()),
        email: Some(claims.email.clone()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::jwt::{
        generate_session_token, generate_vault_token, AgentSessionBinding, Claims,
    };

    const SECRET: &str = "channel-caps-test-secret";

    fn off() -> Arc<ChannelCaps> {
        Arc::new(ChannelCaps::new(
            PathBuf::from("/tmp/unused-po-mcp.sock"),
            None,
        ))
    }

    fn on() -> Arc<ChannelCaps> {
        Arc::new(ChannelCaps::new(
            PathBuf::from("/tmp/unused-po-mcp.sock"),
            Some(SECRET.to_string()),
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
    fn session_token(session: &str, profile: Option<&str>) -> String {
        let binding = AgentSessionBinding {
            session_id: session.to_string(),
            ceiling: Some("default".to_string()),
            tool_profile: profile.map(str::to_string),
            third_party: false,
        };
        let (token, jti) =
            generate_session_token(&account(), Some(&binding), SECRET, 3600).unwrap();
        agent_tokens::register(&jti, Some(session));
        token
    }

    #[test]
    fn transport_defaults_to_http_and_native_is_explicit_without_a_channel() {
        assert!(!McpTransport::default().is_native());
        let unbound = McpTransport::Native(None);
        assert!(unbound.is_native(), "native does not depend on the bind");
        assert!(unbound.channel().is_none());
        assert!(McpTransport::Native(Some(off())).channel().is_some());
        assert!(McpTransport::Http.channel().is_none());
    }

    #[test]
    fn auth_off_accepts_only_a_minted_live_token_as_its_session() {
        let caps = off();
        let token = caps
            .mint_offline("caps-off-a", ToolProfile::ReadOnly)
            .unwrap();
        let identity = caps.authenticate(&token, None).expect("minted token");
        assert_eq!(identity.session_id, "caps-off-a");
        assert_eq!(identity.profile, ToolProfile::ReadOnly);
        assert_eq!(identity.subject, None);
        assert_eq!(caps.authenticate("not-minted-here", None), None);
        assert_eq!(caps.authenticate("", None), None);
    }

    #[test]
    fn auth_off_refuses_a_vault_token_there_is_none_to_present() {
        let caps = off();
        let token = caps.mint_offline("caps-off-v", ToolProfile::Full).unwrap();
        assert_eq!(caps.authenticate(&token, Some("any")), None);
    }

    #[test]
    fn auth_off_token_is_revoked_with_its_session() {
        let caps = off();
        let token = caps
            .mint_offline("caps-off-b", ToolProfile::Restricted)
            .unwrap();
        assert!(caps.authenticate(&token, None).is_some());
        agent_tokens::revoke_session("caps-off-b");
        assert_eq!(caps.authenticate(&token, None), None);
        // Minting again prunes the dead one: the map does not grow with closed sessions.
        let _ = caps.mint_offline("caps-off-b2", ToolProfile::Full);
        assert_eq!(caps.minted.lock().unwrap().len(), 1);
    }

    #[test]
    fn auth_off_tokens_are_distinct_per_mint() {
        let caps = off();
        let a = caps.mint_offline("caps-off-c", ToolProfile::Full).unwrap();
        let b = caps.mint_offline("caps-off-c", ToolProfile::Full).unwrap();
        assert_ne!(a, b);
        assert_eq!(a.len(), 64);
    }

    #[test]
    fn auth_on_never_mints_an_offline_token() {
        assert_eq!(on().mint_offline("caps-on-m", ToolProfile::Full), None);
    }

    #[test]
    fn auth_on_returns_the_canonical_identity_of_a_live_session_token() {
        let caps = on();
        let token = session_token("caps-on-a", Some("read_only"));
        let identity = caps.authenticate(&token, None).expect("signed live token");
        assert_eq!(identity.session_id, "caps-on-a");
        assert_eq!(identity.profile, ToolProfile::ReadOnly);
        assert_eq!(identity.subject.as_deref(), Some("user-1"));
        assert_eq!(identity.email.as_deref(), Some("user@example.test"));
        // The current ABI gets the same profile.
        assert_eq!((caps.validator())(&token), Some(ToolProfile::ReadOnly));
    }

    #[test]
    fn auth_on_a_token_without_profile_is_full_and_a_revoked_one_is_refused() {
        let caps = on();
        let token = session_token("caps-on-b", None);
        assert_eq!(
            caps.authenticate(&token, None).unwrap().profile,
            ToolProfile::Full
        );
        agent_tokens::revoke_session("caps-on-b");
        assert_eq!(caps.authenticate(&token, None), None);
    }

    #[test]
    fn auth_on_checks_the_vault_token_is_bound_to_the_same_session() {
        let caps = on();
        let token = session_token("caps-on-c", None);
        let same = generate_vault_token(&account(), "caps-on-c", SECRET, 3600).unwrap();
        let other = generate_vault_token(&account(), "someone-else", SECRET, 3600).unwrap();
        let forged = generate_vault_token(&account(), "caps-on-c", "another-secret", 3600).unwrap();
        assert!(caps.authenticate(&token, Some(&same)).is_some());
        assert_eq!(caps.authenticate(&token, Some(&other)), None);
        assert_eq!(caps.authenticate(&token, Some(&forged)), None);
        // A session token is not a vault token.
        assert_eq!(caps.authenticate(&token, Some(&token)), None);
    }

    #[test]
    fn auth_on_refuses_garbage_and_an_offline_token() {
        let caps = on();
        assert_eq!(caps.authenticate("garbage", None), None);
        let offline = off().mint_offline("caps-on-d", ToolProfile::Full).unwrap();
        assert_eq!(caps.authenticate(&offline, None), None);
    }
}
