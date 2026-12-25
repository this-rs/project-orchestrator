//! What a sign-in leaves with the client: a token that says who calls ([`super::jwt`]), and the cookie that renews it
//! ([`super::refresh`]). The base keeps the cookie, hashed, until it is used, revoked or too old.
//!
//! The account of `auth.root_account` signs in without being in the base: its id is drawn from its address.

use axum::http::{header, HeaderMap, HeaderValue};
use chrono::{Duration, Utc};
use uuid::Uuid;

use super::jwt::{self, Claims};
use super::refresh;
use crate::api::handlers::{AppError, OrchestratorState};
use crate::neo4j::models::UserNode;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::neo4j::GraphStore;
use crate::{AuthConfig, RootAccountConfig};

/// Who signed in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Person {
    pub id: Uuid,
    pub email: String,
    pub name: String,
}

impl From<&RootAccountConfig> for Person {
    fn from(root: &RootAccountConfig) -> Self {
        Self {
            id: Uuid::new_v5(&Uuid::NAMESPACE_URL, root.email.as_bytes()),
            email: root.email.clone(),
            name: root.name.clone(),
        }
    }
}

impl From<&UserNode> for Person {
    fn from(user: &UserNode) -> Self {
        Self {
            id: user.id,
            email: user.email.clone(),
            name: user.name.clone(),
        }
    }
}

impl Person {
    /// What their token says. It is short-lived: the cookie renews it.
    pub fn claims(&self, auth: &AuthConfig) -> Claims {
        let now = Utc::now().timestamp();
        Claims {
            iat: now,
            exp: now + auth.access_token_expiry_secs as i64,
            ..Claims::person(&self.id.to_string(), &self.email, &self.name)
        }
    }

    pub fn token(&self, auth: &AuthConfig) -> anyhow::Result<String> {
        let (secret, lasts) = (&auth.jwt_secret, auth.access_token_expiry_secs);
        jwt::encode_jwt(self.id, &self.email, &self.name, secret, lasts)
    }
}

/// The settings of the sign-in. Refused on a server that asks nobody to sign in.
pub fn settings(state: &OrchestratorState) -> Result<&AuthConfig, AppError> {
    let why = "Authentication not configured";
    let auth = state.auth_config.as_ref();
    auth.ok_or_else(|| AppError::Forbidden(why.to_string()))
}

/// The server lets in the addresses that its settings name, or everybody when they name none.
pub fn allowed(auth: &AuthConfig, email: &str) -> Result<(), AppError> {
    match auth.is_email_allowed(email) {
        true => Ok(()),
        false => Err(AppError::Forbidden(
            "Email not allowed by server policy".to_string(),
        )),
    }
}

/// A new cookie for them, kept in the base.
pub async fn cookie_of(
    state: &OrchestratorState,
    auth: &AuthConfig,
    who: Uuid,
) -> anyhow::Result<HeaderValue> {
    let (raw, lasts) = (refresh::generate_token(), auth.refresh_token_expiry_secs);
    let until = Utc::now() + Duration::seconds(lasts as i64);
    let store = state.orchestrator.neo4j();
    store
        .create_refresh_token(who, &refresh::hash_token(&raw), until)
        .await?;
    let secure = refresh::should_set_secure(state.public_url.as_deref());
    Ok(refresh::build_refresh_cookie(&raw, lasts, secure))
}

/// The cookie that comes with a request, as the base knows it.
pub fn cookie_in(headers: &HeaderMap) -> Option<String> {
    let sent = headers.get(header::COOKIE)?.to_str().ok()?;
    let raw = refresh::extract_refresh_token_from_cookie(sent)?;
    Some(refresh::hash_token(&raw))
}

/// Who holds the cookie of this request, `None` when there is none. The cookie is good again afterwards.
pub async fn holder(
    store: &dyn GraphStore,
    auth: &AuthConfig,
    headers: &HeaderMap,
) -> Result<Option<Person>, AppError> {
    let Some(cookie) = cookie_in(headers) else {
        return Ok(None);
    };
    let known = store.validate_refresh_token(&cookie).await?;
    let id = known.ok_or_else(dead)?.user_id;
    let user = store.get_user_by_id(id).await?;
    account(auth, id, user.as_ref()).map(Some)
}

/// Who holds it, for the last time: a renewal gives another. Two at once cannot both use it, and a base that has few
/// connections left is waited for once.
pub async fn last_holder(
    store: &dyn GraphStore,
    auth: &AuthConfig,
    cookie: &str,
) -> Result<Person, AppError> {
    let known = store.consume_refresh_token(cookie).await?;
    let (cookie, user) = known.ok_or_else(dead)?;
    account(auth, cookie.user_id, user.as_ref())
}

fn dead() -> AppError {
    AppError::Unauthorized("Invalid or expired refresh token".to_string())
}

/// The account of an id: in the base, or in the settings. One that the settings no longer let in holds nothing.
fn account(auth: &AuthConfig, id: Uuid, user: Option<&UserNode>) -> Result<Person, AppError> {
    let root = || auth.root_account.as_ref().map(Person::from);
    let who = user.map(Person::from).or_else(root);
    let who = who.filter(|who| who.id == id);
    let who = who.ok_or_else(|| AppError::Unauthorized("User not found".to_string()))?;
    allowed(auth, &who.email)?;
    Ok(who)
}
