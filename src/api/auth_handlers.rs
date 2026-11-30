//! Authentication route handlers — Google OAuth, password login, JWT token, user info.
//!
//! Endpoints:
//! - `POST /auth/login`           — Email/password login (root account + Neo4j users)
//! - `GET  /auth/google`          — Returns the Google OAuth authorization URL
//! - `POST /auth/google/callback` — Exchanges auth code for JWT + user info
//! - `GET  /auth/me`              — Returns the authenticated user (protected)
//! - `POST /auth/refresh`         — Issues a new access JWT from a valid refresh cookie
//! - `POST /auth/logout`          — Revokes the refresh token and clears the cookie
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::extractor::AuthUser;
use crate::auth::google::GoogleOAuthClient;
use crate::auth::jwt::encode_jwt;
use crate::auth::refresh;
use crate::neo4j::models::UserNode;
use crate::AuthConfig;
use axum::{
    extract::{Query as AxumQuery, State},
    http::header::SET_COOKIE,
    response::{IntoResponse, Response},
    Json,
};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

// ============================================================================
// Request / Response types
// ============================================================================

/// Request body for POST /auth/login
#[derive(Debug, Deserialize)]
pub struct LoginRequest {
    pub email: String,
    pub password: String,
}

/// Request body for POST /auth/register
#[derive(Debug, Deserialize)]
pub struct RegisterRequest {
    pub email: String,
    pub password: String,
    pub name: String,
}

/// Response for GET /auth/google
#[derive(Serialize)]
pub struct AuthUrlResponse {
    pub auth_url: String,
}

/// Query parameters for GET /auth/google and GET /auth/oidc
///
/// The `origin` param allows the frontend to send its current `window.location.origin`
/// so the backend can build the correct `redirect_uri` for dual-access setups
/// (desktop via localhost + web via public domain).
#[derive(Debug, Deserialize)]
pub struct OAuthLoginQuery {
    pub origin: Option<String>,
}

/// Request body for POST /auth/google/callback
#[derive(Deserialize)]
pub struct GoogleCallbackRequest {
    pub code: String,
    /// The origin used when initiating the OAuth flow (must match for token exchange).
    pub origin: Option<String>,
}

/// Request body for POST /auth/oidc/callback
#[derive(Deserialize)]
pub struct OidcCallbackRequest {
    pub code: String,
    /// The origin used when initiating the OAuth flow (must match for token exchange).
    pub origin: Option<String>,
}

/// Response for POST /auth/google/callback
#[derive(Serialize)]
pub struct AuthTokenResponse {
    pub token: String,
    pub user: UserResponse,
}

/// Response for POST /auth/refresh
#[derive(Serialize)]
pub struct RefreshTokenResponse {
    pub token: String,
}

/// A single auth provider available for login
#[derive(Debug, Serialize)]
pub struct AuthProviderInfo {
    pub id: String,
    pub name: String,
    #[serde(rename = "type")]
    pub provider_type: String,
    /// OIDC only: the registered redirect is a native custom scheme, so the desktop can
    /// sign in through the system browser without any HTTP listener.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub native: Option<bool>,
    /// OIDC only, when `native`: the custom scheme the return arrives on. The desktop
    /// announces the schemes it receives (`oidc_return_schemes`); a client takes the
    /// native path only when its scheme is one of them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub native_scheme: Option<String>,
    /// OIDC only: the registered redirect is `http(s)`/loopback, so sign-in needs the
    /// explicit HTTP path (reconfigure the provider, or turn HTTP on). Never started
    /// silently.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub needs_http: Option<bool>,
}

/// Response for GET /auth/providers — discovery endpoint
#[derive(Debug, Serialize)]
pub struct AuthProvidersResponse {
    pub auth_required: bool,
    pub providers: Vec<AuthProviderInfo>,
    pub allow_registration: bool,
    /// Whether this server names the account that decides for everyone
    /// (`auth.root_email`, else `auth.root_account`). `false` means nobody can write a
    /// server-wide setting — the screens say so instead of sending someone to ask an
    /// administrator that does not exist. Names no email: this route is public.
    pub has_deciding_account: bool,
}

/// Public user info (safe to send to client)
#[derive(Debug, Serialize)]
pub struct UserResponse {
    pub id: Uuid,
    pub email: String,
    pub name: String,
    pub picture_url: Option<String>,
    /// True when this user is the root account (configured in config.yaml).
    /// Used by the frontend to gate access to the setup wizard reconfiguration.
    pub is_root: bool,
}

impl From<UserNode> for UserResponse {
    fn from(u: UserNode) -> Self {
        Self {
            id: u.id,
            email: u.email,
            name: u.name,
            picture_url: u.picture_url,
            is_root: false, // Neo4j users are never root
        }
    }
}

// ============================================================================
// Refresh token helpers
// ============================================================================

/// Generate a refresh token, store its hash in the database, and return a
/// `Set-Cookie` header alongside the usual JSON response.
///
/// This is called by every login-like handler (password_login, register,
/// google_callback, oidc_callback) to emit the HttpOnly cookie.
async fn create_refresh_token_and_cookie(
    state: &OrchestratorState,
    auth_config: &AuthConfig,
    user_id: Uuid,
) -> Result<axum::http::HeaderValue, AppError> {
    let raw_token = refresh::generate_token();
    let token_hash = refresh::hash_token(&raw_token);
    let expires_at =
        Utc::now() + chrono::Duration::seconds(auth_config.refresh_token_expiry_secs as i64);

    state
        .orchestrator
        .neo4j()
        .create_refresh_token(user_id, &token_hash, expires_at)
        .await?;

    let is_secure = refresh::should_set_secure(state.public_url.as_deref());
    Ok(refresh::build_refresh_cookie(
        &raw_token,
        auth_config.refresh_token_expiry_secs,
        is_secure,
    ))
}

/// Build an HTTP response with the access token JSON body + Set-Cookie header
/// for the refresh token.
fn auth_response_with_cookie(
    json_body: AuthTokenResponse,
    cookie: axum::http::HeaderValue,
) -> Response {
    ([(SET_COOKIE, cookie)], Json(json_body)).into_response()
}

// ============================================================================
// Handlers
// ============================================================================

/// GET /auth/providers — Discovery endpoint for available auth methods.
///
/// Returns which authentication providers are configured so the frontend
/// can adapt its login UI dynamically. This endpoint is always public.
pub async fn get_auth_providers(
    State(state): State<OrchestratorState>,
) -> Json<AuthProvidersResponse> {
    let auth_config = match state.auth_config.as_ref() {
        None => {
            return Json(AuthProvidersResponse {
                auth_required: false,
                providers: vec![],
                allow_registration: false,
                // Without authentication there is one person and no third party: that
                // person decides for everyone, so nothing is out of reach.
                has_deciding_account: true,
            });
        }
        Some(config) => config,
    };

    let mut providers = vec![];

    // Password auth (root account configured)
    if auth_config.has_password_auth() {
        providers.push(AuthProviderInfo {
            id: "password".to_string(),
            name: "Email & Password".to_string(),
            provider_type: "password".to_string(),
            native: None,
            native_scheme: None,
            needs_http: None,
        });
    }

    // OIDC auth (explicit or legacy Google)
    if let Some(oidc) = auth_config.effective_oidc() {
        let parsed = crate::auth::native_login::NativeRedirect::parse(
            crate::auth::native_login::native_redirect_of(&oidc),
        );
        let native = parsed.is_ok();
        let native_scheme = parsed.ok().map(|r| r.scheme());
        providers.push(AuthProviderInfo {
            id: "oidc".to_string(),
            name: oidc.provider_name.clone(),
            provider_type: "oidc".to_string(),
            native: Some(native),
            native_scheme,
            needs_http: Some(!native),
        });
    }

    Json(AuthProvidersResponse {
        auth_required: true,
        providers,
        allow_registration: auth_config.allow_registration,
        has_deciding_account: auth_config.deciding_email().is_some(),
    })
}

/// POST /auth/login — Email/password authentication.
///
/// Flow:
/// 1. Check that auth is configured and password auth is available
/// 2. Try root account first (in-memory, no DB hit)
/// 3. If not root, look up user in Neo4j by email + provider "password"
/// 4. Verify password with bcrypt
/// 5. Return JWT access token in body + refresh token in HttpOnly cookie
///
/// Security: error messages never reveal whether the email exists or not.
pub async fn password_login(
    State(state): State<OrchestratorState>,
    Json(req): Json<LoginRequest>,
) -> Result<Response, AppError> {
    let auth_config = state
        .auth_config
        .as_ref()
        .ok_or_else(|| AppError::Forbidden("Authentication not configured".to_string()))?;

    // Ensure password auth is available
    if !auth_config.has_password_auth() {
        return Err(AppError::Forbidden(
            "Password authentication is not configured".to_string(),
        ));
    }

    // Generic error to prevent user enumeration
    let invalid_credentials = || AppError::Unauthorized("Invalid email or password".to_string());

    // 1. Check root account first (in-memory, no DB)
    if let Some(ref root) = auth_config.root_account {
        if req.email == root.email {
            let password_ok = bcrypt::verify(&req.password, &root.password_hash).unwrap_or(false);
            if password_ok {
                // Root user gets a deterministic UUID based on email
                let root_user_id = Uuid::new_v5(&Uuid::NAMESPACE_URL, root.email.as_bytes());
                let token = encode_jwt(
                    root_user_id,
                    &root.email,
                    &root.name,
                    &auth_config.jwt_secret,
                    auth_config.access_token_expiry_secs,
                )
                .map_err(AppError::Internal)?;

                // 5. Generate refresh token + Set-Cookie
                let cookie =
                    create_refresh_token_and_cookie(&state, auth_config, root_user_id).await?;

                return Ok(auth_response_with_cookie(
                    AuthTokenResponse {
                        token,
                        user: UserResponse {
                            id: root_user_id,
                            email: root.email.clone(),
                            name: root.name.clone(),
                            picture_url: None,
                            is_root: true,
                        },
                    },
                    cookie,
                ));
            } else {
                return Err(invalid_credentials());
            }
        }
    }

    // 2. The address `auth.root_email` names never authenticates with a password: that
    // account decides for every user by its EMAIL, so a password account bearing that
    // address would inherit the decision (see the same guard in `register`). The
    // configured `root_account` is a password account and returned above, untouched.
    if auth_config.is_named_by_root_email(&req.email) {
        return Err(invalid_credentials());
    }

    // 3. Look up user in Neo4j by email + provider "password"
    let user = state
        .orchestrator
        .neo4j()
        .get_user_by_email_and_provider(&req.email, "password")
        .await?
        .ok_or_else(invalid_credentials)?;

    // 3. Verify bcrypt password
    let password_hash = user
        .password_hash
        .as_deref()
        .ok_or_else(invalid_credentials)?;

    let password_ok = bcrypt::verify(&req.password, password_hash).unwrap_or(false);
    if !password_ok {
        return Err(invalid_credentials());
    }

    // 4. Generate JWT
    let token = encode_jwt(
        user.id,
        &user.email,
        &user.name,
        &auth_config.jwt_secret,
        auth_config.access_token_expiry_secs,
    )
    .map_err(AppError::Internal)?;

    // 5. Generate refresh token + Set-Cookie
    let cookie = create_refresh_token_and_cookie(&state, auth_config, user.id).await?;

    Ok(auth_response_with_cookie(
        AuthTokenResponse {
            token,
            user: UserResponse::from(user),
        },
        cookie,
    ))
}

/// POST /auth/register — Create a new password-authenticated account.
///
/// Only available when `allow_registration` is true in auth config.
/// Creates a user in Neo4j with bcrypt-hashed password and returns
/// JWT + user info (auto-login after registration).
pub async fn register(
    State(state): State<OrchestratorState>,
    Json(req): Json<RegisterRequest>,
) -> Result<Response, AppError> {
    let auth_config = state
        .auth_config
        .as_ref()
        .ok_or_else(|| AppError::Forbidden("Authentication not configured".to_string()))?;

    // 1. Check registration is enabled
    if !auth_config.allow_registration {
        return Err(AppError::Forbidden("Registration is disabled".to_string()));
    }

    // 2. Validate input fields
    validate_registration(&req, auth_config)?;

    // 2b. Never the address of the account that decides for everyone. That account is
    // recognised on its EMAIL (`is_deciding_account`: an OIDC account carries a random
    // identifier), and step 3 only refuses a duplicate of a PASSWORD account — so without
    // this guard, registering the address named by `auth.root_email` (an OIDC account, hence
    // invisible to step 3) would hand every server-wide setting to whoever registered it.
    if auth_config.is_deciding_account(Uuid::nil(), &req.email) {
        return Err(AppError::Conflict(
            "This address belongs to the account that decides for everyone on this server: \
             it signs in with the method configured here, not by registering"
                .to_string(),
        ));
    }

    // 3. Check email uniqueness for password provider
    let existing = state
        .orchestrator
        .neo4j()
        .get_user_by_email_and_provider(&req.email, "password")
        .await?;
    if existing.is_some() {
        return Err(AppError::Conflict(
            "An account with this email already exists".to_string(),
        ));
    }

    // 4. Hash password with bcrypt
    let password_hash = bcrypt::hash(&req.password, 12)
        .map_err(|e| AppError::Internal(anyhow::anyhow!("Failed to hash password: {}", e)))?;

    // 5. Create user in Neo4j
    let user = state
        .orchestrator
        .neo4j()
        .create_password_user(&req.email, &req.name, &password_hash)
        .await?;

    // 6. Generate JWT (auto-login)
    let token = encode_jwt(
        user.id,
        &user.email,
        &user.name,
        &auth_config.jwt_secret,
        auth_config.access_token_expiry_secs,
    )
    .map_err(AppError::Internal)?;

    // 7. Generate refresh token + Set-Cookie
    let cookie = create_refresh_token_and_cookie(&state, auth_config, user.id).await?;

    Ok(auth_response_with_cookie(
        AuthTokenResponse {
            token,
            user: UserResponse::from(user),
        },
        cookie,
    ))
}

/// Validate registration request fields.
fn validate_registration(
    req: &RegisterRequest,
    auth_config: &crate::AuthConfig,
) -> Result<(), AppError> {
    // Name must not be empty
    let name = req.name.trim();
    if name.is_empty() {
        return Err(AppError::BadRequest("Name is required".to_string()));
    }

    // Email basic validation (contains @ and a dot after @)
    let email = req.email.trim().to_lowercase();
    if !email.contains('@') || !email.split('@').nth(1).is_some_and(|d| d.contains('.')) {
        return Err(AppError::BadRequest("Invalid email format".to_string()));
    }

    // Password minimum length
    if req.password.len() < 8 {
        return Err(AppError::BadRequest(
            "Password must be at least 8 characters".to_string(),
        ));
    }

    // Check email restrictions (domain + individual whitelist)
    if !auth_config.is_email_allowed(&email) {
        return Err(AppError::Forbidden(
            "Email not allowed by server policy".to_string(),
        ));
    }

    Ok(())
}

/// GET /auth/google — Returns the Google OAuth authorization URL.
///
/// Accepts an optional `?origin=` query parameter. When provided, the origin is
/// validated against the allowed origins whitelist and used to build a dynamic
/// `redirect_uri` (e.g. `https://ffs.dev/auth/callback` for web access).
/// When omitted, falls back to the static `redirect_uri` from config.
pub async fn google_login(
    State(state): State<OrchestratorState>,
    AxumQuery(query): AxumQuery<OAuthLoginQuery>,
) -> Result<Json<AuthUrlResponse>, AppError> {
    let auth_config = state
        .auth_config
        .as_ref()
        .ok_or_else(|| AppError::Forbidden("Authentication not configured".to_string()))?;

    let client = GoogleOAuthClient::new(auth_config);

    let auth_url = match state.validate_origin(query.origin.as_deref())? {
        Some(origin) => {
            let redirect_uri = format!("{}/auth/callback", origin);
            client.auth_url_with_redirect(&redirect_uri)
        }
        None => client.auth_url(),
    };

    Ok(Json(AuthUrlResponse { auth_url }))
}

/// POST /auth/google/callback — Exchange authorization code for JWT + user.
///
/// 1. Exchanges the Google auth code for user info (using dynamic redirect_uri if origin provided)
/// 2. Upserts the user in Neo4j (creates on first login, updates on subsequent)
/// 3. Returns a JWT token + user info
pub async fn google_callback(
    State(state): State<OrchestratorState>,
    Json(req): Json<GoogleCallbackRequest>,
) -> Result<Response, AppError> {
    let auth_config = state
        .auth_config
        .as_ref()
        .ok_or_else(|| AppError::Forbidden("Authentication not configured".to_string()))?;

    // 1. Exchange code for Google user info (redirect_uri must match the one used in auth URL)
    let client = GoogleOAuthClient::new(auth_config);
    let google_user = match state.validate_origin(req.origin.as_deref())? {
        Some(origin) => {
            let redirect_uri = format!("{}/auth/callback", origin);
            client
                .exchange_code_with_redirect(&req.code, &redirect_uri)
                .await
        }
        None => client.exchange_code(&req.code).await,
    }
    .map_err(|e| {
        tracing::warn!(error = %e, "OAuth code exchange failed");
        AppError::BadRequest("OAuth code exchange failed".to_string())
    })?;

    // 2. Check email restrictions (domain + individual whitelist)
    if !auth_config.is_email_allowed(&google_user.email) {
        return Err(AppError::Forbidden(
            "Email not allowed by server policy".to_string(),
        ));
    }

    // 3. Upsert user in Neo4j
    let now = Utc::now();
    let user_node = UserNode {
        id: Uuid::new_v4(), // Will be overridden by MERGE if existing
        email: google_user.email.clone(),
        name: google_user.name.clone(),
        picture_url: google_user.picture.clone(),
        auth_provider: crate::neo4j::models::AuthProvider::Oidc,
        external_id: Some(google_user.google_id.clone()),
        password_hash: None,
        created_at: now,
        last_login_at: now,
    };

    let user = state.orchestrator.neo4j().upsert_user(&user_node).await?;

    // 4. Generate JWT
    let token = encode_jwt(
        user.id,
        &user.email,
        &user.name,
        &auth_config.jwt_secret,
        auth_config.access_token_expiry_secs,
    )
    .map_err(AppError::Internal)?;

    // 5. Generate refresh token + Set-Cookie
    let cookie = create_refresh_token_and_cookie(&state, auth_config, user.id).await?;

    Ok(auth_response_with_cookie(
        AuthTokenResponse {
            token,
            user: UserResponse::from(user),
        },
        cookie,
    ))
}

/// GET /auth/oidc — Returns the OIDC authorization URL.
///
/// Uses the generic OIDC client built from `effective_oidc()` config
/// or legacy Google fields. The frontend redirects the user to this URL.
///
/// Accepts an optional `?origin=` query parameter for dynamic redirect_uri
/// construction (see `google_login` for details).
pub async fn oidc_login(
    State(state): State<OrchestratorState>,
    AxumQuery(query): AxumQuery<OAuthLoginQuery>,
) -> Result<Json<AuthUrlResponse>, AppError> {
    let client = state
        .oidc_client
        .as_ref()
        .ok_or_else(|| AppError::Forbidden("OIDC authentication is not configured".to_string()))?;

    let auth_url = match state.validate_origin(query.origin.as_deref())? {
        Some(origin) => {
            let redirect_uri = format!("{}/auth/callback", origin);
            client.auth_url_with_redirect(&redirect_uri)
        }
        None => client.auth_url(),
    };

    Ok(Json(AuthUrlResponse { auth_url }))
}

/// POST /auth/oidc/callback — Exchange OIDC authorization code for JWT + user.
///
/// 1. Exchanges the auth code via the generic OIDC client (using dynamic redirect_uri if origin provided)
/// 2. Upserts the user in Neo4j with auth_provider="oidc" + external_id=sub
/// 3. Returns a JWT token + user info
pub async fn oidc_callback(
    State(state): State<OrchestratorState>,
    Json(req): Json<OidcCallbackRequest>,
) -> Result<Response, AppError> {
    let auth_config = state
        .auth_config
        .as_ref()
        .ok_or_else(|| AppError::Forbidden("Authentication not configured".to_string()))?;

    // 1. Get pre-built OIDC client from state (redirect_uri must match the one used in auth URL)
    let client = state
        .oidc_client
        .as_ref()
        .ok_or_else(|| AppError::Forbidden("OIDC authentication is not configured".to_string()))?;

    let oidc_user = match state.validate_origin(req.origin.as_deref())? {
        Some(origin) => {
            let redirect_uri = format!("{}/auth/callback", origin);
            client
                .exchange_code_with_redirect(&req.code, &redirect_uri)
                .await
        }
        None => client.exchange_code(&req.code).await,
    }
    .map_err(|e| {
        tracing::warn!(error = %e, "OIDC code exchange failed");
        AppError::BadRequest("OIDC code exchange failed".to_string())
    })?;

    finish_oidc_login(&state, auth_config, oidc_user).await
}

/// Shared tail of every OIDC sign-in (web callback and native return): email policy,
/// user upsert, access JWT and refresh cookie. One path, so the policy and the
/// session contract cannot drift between the two entry points.
async fn finish_oidc_login(
    state: &OrchestratorState,
    auth_config: &AuthConfig,
    oidc_user: crate::auth::oidc::OidcUserInfo,
) -> Result<Response, AppError> {
    // 2. Check email restrictions (domain + individual whitelist)
    if !auth_config.is_email_allowed(&oidc_user.email) {
        return Err(AppError::Forbidden(
            "Email not allowed by server policy".to_string(),
        ));
    }

    // 3. Upsert user in Neo4j
    let now = Utc::now();
    let user_node = UserNode {
        id: Uuid::new_v4(),
        email: oidc_user.email.clone(),
        name: oidc_user.name.clone(),
        picture_url: oidc_user.picture.clone(),
        auth_provider: crate::neo4j::models::AuthProvider::Oidc,
        external_id: Some(oidc_user.external_id.clone()),
        password_hash: None,
        created_at: now,
        last_login_at: now,
    };

    let user = state.orchestrator.neo4j().upsert_user(&user_node).await?;

    // 4. Generate JWT
    let token = encode_jwt(
        user.id,
        &user.email,
        &user.name,
        &auth_config.jwt_secret,
        auth_config.access_token_expiry_secs,
    )
    .map_err(AppError::Internal)?;

    // 5. Generate refresh token + Set-Cookie
    let cookie = create_refresh_token_and_cookie(state, auth_config, user.id).await?;

    Ok(auth_response_with_cookie(
        AuthTokenResponse {
            token,
            user: UserResponse::from(user),
        },
        cookie,
    ))
}

// ----------------------------------------------------------------------------
// Native OIDC sign-in (system browser, no HTTP listener)
// ----------------------------------------------------------------------------

/// Request body for POST /auth/oidc/native/complete
#[derive(Debug, Deserialize)]
pub struct NativeCompleteRequest {
    /// The full callback URL the shell received on the registered custom scheme.
    pub url: String,
}

/// Response for POST /auth/oidc/native/begin
#[derive(Debug, Serialize)]
pub struct NativeBeginResponse {
    /// Provider URL to open in the system browser.
    pub auth_url: String,
    /// Single-use transaction handle (also carried back in the callback URL).
    pub state: String,
    pub expires_in: u64,
}

/// `{error, code}` refusal for the native routes. The code is stable for the shell.
fn native_refusal(status: axum::http::StatusCode, code: &str, message: &str) -> Response {
    (
        status,
        Json(serde_json::json!({ "error": message, "code": code })),
    )
        .into_response()
}

fn native_error_response(err: &crate::auth::native_login::NativeLoginError) -> Response {
    use crate::auth::native_login::NativeLoginError as E;
    use axum::http::StatusCode;
    let status = match err {
        E::UnknownProfile | E::RefusedRedirect(_) => StatusCode::CONFLICT,
        E::TooManyPending => StatusCode::TOO_MANY_REQUESTS,
        E::ProviderDenied(_) => StatusCode::FORBIDDEN,
        E::Exchange(_) => StatusCode::BAD_GATEWAY,
        _ => StatusCode::BAD_REQUEST,
    };
    // The provider's own text (token endpoint body, error parameter) is never echoed:
    // the stable code says what happened, like the web callback's generic message.
    let message = match err {
        E::Exchange(_) => "code exchange failed".to_string(),
        E::ProviderDenied(_) => "provider refused the sign-in".to_string(),
        other => other.to_string(),
    };
    native_refusal(status, err.code(), &message)
}

/// The native routes exist only on the in-process transport: the marker is set by the
/// engine's own dispatch, never read from a header or any other client-supplied field.
/// Returns the refusal to send, or `None` when the request came through that transport.
fn native_transport_refusal(parts: &axum::http::request::Parts) -> Option<Response> {
    if crate::auth::native_login::NativeTransport::is_present(&parts.extensions) {
        None
    } else {
        Some(native_refusal(
            axum::http::StatusCode::FORBIDDEN,
            "native_transport_only",
            "native sign-in is only available on the in-process transport",
        ))
    }
}

/// POST /auth/oidc/native/begin — open a native sign-in transaction.
///
/// Returns the provider URL for the system browser. The PKCE verifier stays in the
/// engine. A client whose registered redirect is `http(s)` or loopback answers 409
/// `unknown_profile`: it needs the explicit HTTP path.
pub async fn native_oidc_begin(
    State(state): State<OrchestratorState>,
    parts: axum::http::request::Parts,
) -> Response {
    if let Some(refusal) = native_transport_refusal(&parts) {
        return refusal;
    }
    let Some(client) = state.oidc_client.as_ref() else {
        return native_refusal(
            axum::http::StatusCode::FORBIDDEN,
            "oidc_not_configured",
            "OIDC authentication is not configured",
        );
    };
    match client.native_begin() {
        Ok((begun, auth_url)) => Json(NativeBeginResponse {
            auth_url,
            state: begun.state,
            expires_in: begun.expires_in.as_secs(),
        })
        .into_response(),
        Err(e) => native_error_response(&e),
    }
}

/// POST /auth/oidc/native/complete — finish a native sign-in from the callback URL.
///
/// Validates state, expiry, replay and the exact registered redirect, exchanges the
/// code with the PKCE verifier, then runs the same tail as the web callback.
pub async fn native_oidc_complete(
    State(state): State<OrchestratorState>,
    parts: axum::http::request::Parts,
    Json(req): Json<NativeCompleteRequest>,
) -> Result<Response, AppError> {
    if let Some(refusal) = native_transport_refusal(&parts) {
        return Ok(refusal);
    }
    let auth_config = state
        .auth_config
        .as_ref()
        .ok_or_else(|| AppError::Forbidden("Authentication not configured".to_string()))?;
    let Some(client) = state.oidc_client.as_ref() else {
        return Ok(native_refusal(
            axum::http::StatusCode::FORBIDDEN,
            "oidc_not_configured",
            "OIDC authentication is not configured",
        ));
    };
    match client.native_complete(&req.url).await {
        Ok(oidc_user) => finish_oidc_login(&state, auth_config, oidc_user).await,
        Err(e) => {
            tracing::warn!(code = e.code(), "native OIDC sign-in refused");
            Ok(native_error_response(&e))
        }
    }
}

/// GET /auth/me — Returns the authenticated user's info.
///
/// Requires a valid JWT token (via `require_auth` middleware + `AuthUser` extractor).
/// Falls back to JWT claims when the user isn't found in Neo4j (e.g. root account).
/// Sets `is_root: true` when this person is the account that decides for everyone:
/// `auth.root_email` matched on the email (works for any sign-in method), or the
/// configured password `root_account` (its deterministic UUID, or its email).
pub async fn get_me(
    State(state): State<OrchestratorState>,
    user: AuthUser,
) -> Result<Json<UserResponse>, AppError> {
    let is_root = state
        .auth_config
        .as_ref()
        .is_some_and(|auth| auth.is_deciding_account(user.user_id, user.email.as_str()));

    // Try to fetch full user from Neo4j (may have updated picture, etc.)
    match state
        .orchestrator
        .neo4j()
        .get_user_by_id(user.user_id)
        .await?
    {
        Some(user_node) => {
            let mut resp = UserResponse::from(user_node);
            resp.is_root = is_root;
            Ok(Json(resp))
        }
        // Root account or users not yet in Neo4j — use JWT claims directly
        None => Ok(Json(UserResponse {
            id: user.user_id,
            email: user.email,
            name: user.name,
            picture_url: None,
            is_root,
        })),
    }
}

/// POST /auth/refresh — Issue a new access JWT from a valid refresh cookie.
///
/// Reads the `refresh_token` cookie (HttpOnly, set by login/register),
/// validates it against the database (not expired, not revoked), then:
/// 1. Revokes the old refresh token (rotation — single use). Validation, revoke
///    and the user lookup happen in a single statement, so a saturated Neo4j
///    pool costs one connection wait instead of three.
/// 2. Creates a new refresh token and emits a new Set-Cookie
/// 3. Returns a fresh access JWT in the body
///
/// This does NOT require a Bearer header — the refresh cookie is sufficient.
/// This allows refreshing even after the access token has expired.
pub async fn refresh_token(
    State(state): State<OrchestratorState>,
    headers: axum::http::HeaderMap,
) -> Result<Response, AppError> {
    let auth_config = state
        .auth_config
        .as_ref()
        .ok_or_else(|| AppError::Forbidden("Authentication not configured".to_string()))?;

    // 1. Extract refresh token from Cookie header
    let cookie_header = headers
        .get(axum::http::header::COOKIE)
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| AppError::Unauthorized("No refresh token cookie".to_string()))?;

    let raw_token = refresh::extract_refresh_token_from_cookie(cookie_header)
        .ok_or_else(|| AppError::Unauthorized("No refresh_token in cookie".to_string()))?;

    // 2. Validate, revoke (rotation is single-use) and load the user in ONE
    //    round trip.
    //
    //    This used to be three: validate, revoke, then `get_user_by_id`. Every one
    //    of them has to acquire a Neo4j connection from the pool, so under pool
    //    pressure the endpoint paid the wait three times over (measured
    //    2026-10-31: 57 s on this endpoint while Neo4j itself answered in 5 ms).
    //    Merging them also closes the rotation race: two concurrent refreshes
    //    with the same cookie can no longer both see the token as still valid.
    let token_hash = refresh::hash_token(&raw_token);
    let (token_node, user) = state
        .orchestrator
        .neo4j()
        .consume_refresh_token(&token_hash)
        .await?
        .ok_or_else(|| AppError::Unauthorized("Invalid or expired refresh token".to_string()))?;

    // For root accounts (not in Neo4j), fall back to auth config
    let (user_id, email, name) = match user {
        Some(u) => (u.id, u.email, u.name),
        None => {
            // Check if this is the root account
            if let Some(ref root) = auth_config.root_account {
                let root_id = Uuid::new_v5(&Uuid::NAMESPACE_URL, root.email.as_bytes());
                if root_id == token_node.user_id {
                    (root_id, root.email.clone(), root.name.clone())
                } else {
                    return Err(AppError::Unauthorized("User not found".to_string()));
                }
            } else {
                return Err(AppError::Unauthorized("User not found".to_string()));
            }
        }
    };

    // 5. Generate new access JWT
    let access_token = encode_jwt(
        user_id,
        &email,
        &name,
        &auth_config.jwt_secret,
        auth_config.access_token_expiry_secs,
    )
    .map_err(AppError::Internal)?;

    // 6. Generate new refresh token + Set-Cookie (rotation)
    let cookie = create_refresh_token_and_cookie(&state, auth_config, user_id).await?;

    Ok((
        [(SET_COOKIE, cookie)],
        Json(RefreshTokenResponse {
            token: access_token,
        }),
    )
        .into_response())
}

/// POST /auth/logout — Revoke the refresh token and clear the cookie.
///
/// Reads the `refresh_token` cookie, revokes the token hash in the database,
/// and returns a `Set-Cookie` header that clears the cookie (Max-Age=0).
///
/// This is a public route (no Bearer required) — the user may have an expired
/// access token at logout time. The cookie itself is the credential.
///
/// If no cookie is present, the endpoint returns 200 (idempotent — already logged out).
pub async fn logout(
    State(state): State<OrchestratorState>,
    headers: axum::http::HeaderMap,
) -> Result<Response, AppError> {
    // If auth is not configured, logout is a no-op
    let _auth_config = match state.auth_config.as_ref() {
        Some(c) => c,
        None => {
            return Ok(axum::http::StatusCode::NO_CONTENT.into_response());
        }
    };

    // Extract refresh token from cookie (if present)
    let raw_token = headers
        .get(axum::http::header::COOKIE)
        .and_then(|v| v.to_str().ok())
        .and_then(refresh::extract_refresh_token_from_cookie);

    // Revoke the token in DB (if we have one)
    if let Some(token) = raw_token {
        let token_hash = refresh::hash_token(&token);
        // Best-effort revocation — don't fail if token is already revoked or not found
        let _ = state
            .orchestrator
            .neo4j()
            .revoke_refresh_token(&token_hash)
            .await;
    }

    // Clear the cookie regardless (idempotent)
    let is_secure = refresh::should_set_secure(state.public_url.as_deref());
    let clear_cookie = refresh::build_clear_cookie(is_secure);

    Ok((
        [(SET_COOKIE, clear_cookie)],
        axum::http::StatusCode::NO_CONTENT,
    )
        .into_response())
}

/// POST /auth/ws-ticket — Generate a short-lived, single-use WebSocket auth ticket.
///
/// This endpoint is a workaround for WebSocket clients that cannot send cookies
/// during the WS upgrade request (e.g. WKWebView in Tauri desktop apps, or the
/// `tauri-plugin-websocket` Rust-native client).
///
/// # Auth methods (tried in order)
/// 1. **Cookie** — `refresh_token` HttpOnly cookie (browser same-origin path)
/// 2. **Bearer** — `Authorization: Bearer <jwt>` header (Tauri cross-origin path,
///    where SameSite=Lax cookies are not sent on cross-origin `fetch()` from
///    `https://tauri.localhost` → `http://localhost:{port}`)
///
/// The client obtains a one-time ticket (UUID, 30s TTL) and passes it as
/// `?ticket=xxx` when opening the WebSocket. The ticket is consumed on validation.
///
/// In no-auth mode, returns a ticket with anonymous Claims.
pub async fn ws_ticket(
    State(state): State<OrchestratorState>,
    headers: axum::http::HeaderMap,
) -> Result<impl IntoResponse, AppError> {
    use crate::auth::jwt::Claims;

    let has_cookie = headers.get(axum::http::header::COOKIE).is_some();
    let has_bearer = headers.get(axum::http::header::AUTHORIZATION).is_some();
    tracing::info!(
        has_cookie = has_cookie,
        has_bearer = has_bearer,
        "POST /auth/ws-ticket called"
    );

    // No-auth mode → ticket with anonymous claims
    let auth_config = match state.auth_config.as_ref() {
        Some(c) => c,
        None => {
            let ticket = state
                .ws_ticket_store
                .create_ticket(Claims::anonymous())
                .await;
            return Ok(Json(serde_json::json!({ "ticket": ticket })));
        }
    };

    // --- Strategy 1: Try cookie (primary — works in same-origin browsers) ---
    let cookie_claims = try_ws_ticket_via_cookie(&headers, auth_config, &state).await;
    if let Some(claims) = cookie_claims {
        let ticket = state.ws_ticket_store.create_ticket(claims).await;
        return Ok(Json(serde_json::json!({ "ticket": ticket })));
    }

    // --- Strategy 2: Try Bearer JWT (fallback — Tauri cross-origin) ---
    let bearer_claims = try_ws_ticket_via_bearer(&headers, auth_config);
    if let Some(claims) = bearer_claims {
        // Same policy as `require_auth`: allowlist, MCP revocation, and vault
        // tokens (never valid outside the vault read path) are refused here too.
        crate::auth::middleware::enforce_token_policy(
            &state,
            auth_config,
            &claims,
            crate::auth::middleware::WS_TICKET_PATH,
        )
        .await?;
        tracing::info!(email = %claims.email, "WS ticket issued via Bearer token");
        let ticket = state.ws_ticket_store.create_ticket(claims).await;
        return Ok(Json(serde_json::json!({ "ticket": ticket })));
    }

    // Neither cookie nor bearer
    Err(AppError::Unauthorized(
        "No refresh_token cookie or Authorization Bearer — cannot issue WS ticket".to_string(),
    ))
}

/// Try to issue a WS ticket using the refresh_token cookie.
/// Returns Some(Claims) on success, None if no cookie or invalid.
async fn try_ws_ticket_via_cookie(
    headers: &axum::http::HeaderMap,
    auth_config: &crate::AuthConfig,
    state: &OrchestratorState,
) -> Option<crate::auth::jwt::Claims> {
    let raw_token = headers
        .get(axum::http::header::COOKIE)
        .and_then(|v| v.to_str().ok())
        .and_then(refresh::extract_refresh_token_from_cookie)?;

    let token_hash = refresh::hash_token(&raw_token);
    let token_node = state
        .orchestrator
        .neo4j()
        .validate_refresh_token(&token_hash)
        .await
        .ok()??;

    let (user_id, email, name) = match state
        .orchestrator
        .neo4j()
        .get_user_by_id(token_node.user_id)
        .await
        .ok()?
    {
        Some(user) => (user.id, user.email, user.name),
        None => {
            // Root account fallback
            let root = auth_config.root_account.as_ref()?;
            let root_id = Uuid::new_v5(&Uuid::NAMESPACE_URL, root.email.as_bytes());
            if root_id == token_node.user_id {
                (root_id, root.email.clone(), root.name.clone())
            } else {
                return None;
            }
        }
    };

    // Same allowlist as the HTTP middleware: a revoked-by-policy user must not
    // obtain a ticket with a still-valid refresh cookie.
    if !auth_config.is_email_allowed(&email) {
        return None;
    }

    let now = chrono::Utc::now().timestamp();
    Some(crate::auth::jwt::Claims {
        sub: user_id.to_string(),
        email,
        name,
        iat: now,
        exp: now + auth_config.access_token_expiry_secs as i64,
        token_type: None,
        scope: None,
        jti: None,
    })
}

/// Try to issue a WS ticket using a Bearer JWT from the Authorization header.
/// Returns Some(Claims) on success, None if no header or invalid JWT.
fn try_ws_ticket_via_bearer(
    headers: &axum::http::HeaderMap,
    auth_config: &crate::AuthConfig,
) -> Option<crate::auth::jwt::Claims> {
    let auth_header = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())?;

    let token = auth_header.strip_prefix("Bearer ")?;

    crate::auth::jwt::decode_jwt(token, &auth_config.jwt_secret).ok()
}

// ============================================================================
// MCP tokens (long-lived, revocable, scoped — remote MCP transport auth)
// ============================================================================

/// Default lifetime for issued MCP tokens (90 days).
const MCP_TOKEN_DEFAULT_EXPIRY_DAYS: u32 = 90;
/// Hard ceiling on requested MCP token lifetime (1 year).
const MCP_TOKEN_MAX_EXPIRY_DAYS: u32 = 365;
/// Default scope granted when none is requested.
const MCP_TOKEN_DEFAULT_SCOPE: &str = "mcp:read mcp:write";

#[derive(Debug, Deserialize)]
pub struct CreateMcpTokenRequest {
    /// Human label for inventory ("claude-code laptop", "claude.ai", ...)
    pub label: String,
    /// Requested lifetime in days (default 90, capped at 365).
    #[serde(default)]
    pub expiry_days: Option<u32>,
    /// Requested scope (default "mcp:read mcp:write").
    #[serde(default)]
    pub scope: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct CreateMcpTokenResponse {
    /// The bearer token — returned ONCE, never stored server-side.
    pub token: String,
    pub jti: String,
    pub label: String,
    pub scope: String,
    pub expires_at: chrono::DateTime<Utc>,
}

/// POST /auth/mcp-tokens — issue a long-lived scoped MCP token.
///
/// Requires a regular authenticated session. The raw token is returned once;
/// only its `jti` is persisted (for revocation + inventory).
pub async fn create_mcp_token(
    State(state): State<OrchestratorState>,
    user: AuthUser,
    axum::Extension(claims): axum::Extension<crate::auth::jwt::Claims>,
    Json(req): Json<CreateMcpTokenRequest>,
) -> Result<Json<CreateMcpTokenResponse>, AppError> {
    let auth_config = state
        .auth_config
        .as_ref()
        .ok_or_else(|| AppError::Forbidden("Authentication not configured".to_string()))?;

    // A long-lived token widens access: only a person may mint one, not an
    // agent session, vault or MCP token.
    if !claims.is_human() {
        return Err(AppError::Forbidden(
            "MCP tokens can only be issued from a user session".to_string(),
        ));
    }

    if req.label.trim().is_empty() {
        return Err(AppError::BadRequest("label is required".to_string()));
    }
    let days = req
        .expiry_days
        .unwrap_or(MCP_TOKEN_DEFAULT_EXPIRY_DAYS)
        .clamp(1, MCP_TOKEN_MAX_EXPIRY_DAYS);
    let scope = req
        .scope
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(MCP_TOKEN_DEFAULT_SCOPE)
        .to_string();
    let expiry_secs = u64::from(days) * 86_400;

    let (token, jti) = crate::auth::jwt::encode_mcp_token(
        user.user_id,
        &user.email,
        &user.name,
        &scope,
        &auth_config.jwt_secret,
        expiry_secs,
    )
    .map_err(AppError::Internal)?;

    let expires_at = Utc::now() + chrono::Duration::seconds(expiry_secs as i64);
    state
        .orchestrator
        .neo4j()
        .create_mcp_token(user.user_id, &jti, req.label.trim(), &scope, expires_at)
        .await?;

    tracing::info!(user = %user.email, jti = %jti, label = %req.label, "MCP token issued");
    Ok(Json(CreateMcpTokenResponse {
        token,
        jti,
        label: req.label.trim().to_string(),
        scope,
        expires_at,
    }))
}

/// GET /auth/mcp-tokens — inventory of the caller's MCP tokens (no secrets).
pub async fn list_mcp_tokens(
    State(state): State<OrchestratorState>,
    user: AuthUser,
) -> Result<Json<Vec<crate::neo4j::models::McpTokenNode>>, AppError> {
    let tokens = state
        .orchestrator
        .neo4j()
        .list_mcp_tokens(user.user_id)
        .await?;
    Ok(Json(tokens))
}

#[derive(Debug, Serialize)]
pub struct PurgeMcpTokensResponse {
    /// How many dead token records were removed.
    pub purged: u64,
}

/// DELETE /auth/mcp-tokens — permanently remove the caller's dead MCP token
/// records: those already revoked, and those past their expiry.
///
/// Revocation (`DELETE /auth/mcp-tokens/{jti}`) is what stops a token from
/// working; it deliberately KEEPS the record, so the inventory still shows
/// that the token existed and was revoked. This endpoint is the janitor for
/// that inventory, and it is strictly narrower than it looks:
///
/// - it never removes a token that still works — an active record is left
///   alone, so this cannot be used to disable anything;
/// - it is scoped to the caller's own `user_id`, so one user cannot purge
///   another's records;
/// - removing a dead record cannot bring the token back: the middleware's
///   `is_mcp_token_active` answers `false` for an unknown `jti`.
pub async fn purge_mcp_tokens(
    State(state): State<OrchestratorState>,
    user: AuthUser,
) -> Result<Json<PurgeMcpTokensResponse>, AppError> {
    let purged = state
        .orchestrator
        .neo4j()
        .purge_mcp_tokens(user.user_id)
        .await?;

    tracing::info!(user = %user.email, purged, "MCP token records purged");
    Ok(Json(PurgeMcpTokensResponse { purged }))
}

/// DELETE /auth/mcp-tokens/{jti} — revoke one of the caller's MCP tokens.
pub async fn revoke_mcp_token(
    State(state): State<OrchestratorState>,
    user: AuthUser,
    axum::extract::Path(jti): axum::extract::Path<String>,
) -> Result<axum::http::StatusCode, AppError> {
    let revoked = state
        .orchestrator
        .neo4j()
        .revoke_mcp_token(user.user_id, &jti)
        .await?;
    if revoked {
        tracing::info!(user = %user.email, jti = %jti, "MCP token revoked");
        Ok(axum::http::StatusCode::NO_CONTENT)
    } else {
        Err(AppError::NotFound("No such MCP token".to_string()))
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::jwt::encode_jwt;
    use crate::auth::middleware::require_auth;
    use crate::events::EventBus;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use crate::orchestrator::{FileWatcher, Orchestrator};
    use crate::test_helpers::mock_app_state;
    use crate::AuthConfig;
    use axum::body::Body;
    use axum::http::{Request as HttpRequest, StatusCode};
    use axum::middleware::from_fn_with_state;
    use axum::routing::{get, post};
    use axum::Router;
    use std::sync::Arc;
    use tokio::sync::RwLock;
    use tower::ServiceExt; // oneshot

    const TEST_SECRET: &str = "test-secret-key-minimum-32-chars!!";

    fn test_auth_config() -> AuthConfig {
        AuthConfig {
            jwt_secret: TEST_SECRET.to_string(),
            access_token_expiry_secs: 900,
            refresh_token_expiry_secs: 604800,
            allowed_email_domain: None,
            allowed_emails: None,
            frontend_url: None,
            additional_origins: vec![],
            allow_registration: false,
            root_account: None,
            oidc: None,
            google_client_id: Some("test-id".to_string()),
            google_client_secret: Some("test-secret".to_string()),
            google_redirect_uri: Some("http://localhost:3000/auth/callback".to_string()),
            root_email: None,
        }
    }

    async fn make_server_state(auth_config: Option<AuthConfig>) -> OrchestratorState {
        let state = mock_app_state();
        let event_bus = Arc::new(crate::events::HybridEmitter::new(Arc::new(
            EventBus::default(),
        )));
        let orchestrator = Arc::new(
            Orchestrator::with_event_bus(state, event_bus.clone())
                .await
                .unwrap(),
        );
        let watcher = FileWatcher::new(orchestrator.clone());

        Arc::new(crate::api::handlers::ServerState {
            orchestrator,
            watcher: Arc::new(RwLock::new(watcher)),
            chat_manager: None,
            event_bus,
            nats_emitter: None,
            auth_config,
            serve_frontend: false,
            frontend_path: "./dist".to_string(),
            setup_completed: true,
            server_port: 6600,
            public_url: None,
            remote_mcp: crate::RemoteMcpConfig::default(),
            ingress: Default::default(),
            ws_ticket_store: Arc::new(crate::api::ws_auth::WsTicketStore::new()),
            registry_remote_url: None,
            oidc_client: None,
            neural_router: crate::test_helpers::mock_neural_router(),
            trajectory_collector: std::sync::RwLock::new(None),
            trajectory_store: None,
            identity: None,
            reactor_counters: std::sync::OnceLock::new(),
            confidence_tracker: Arc::new(crate::graph::confidence::ConfidenceTracker::default()),
            mcp_registry: crate::mcp_federation::registry::new_shared_registry(),
            model_catalog: crate::chat::model_catalog::ModelCatalogCache::new(None),
            vault: crate::vault::VaultService::ephemeral(),
        })
    }

    /// Build a test router with auth routes (some protected, some public)
    async fn test_auth_app(auth_config: Option<AuthConfig>) -> Router {
        let state = make_server_state(auth_config).await;

        // Public auth routes (no middleware — refresh/logout read cookie, not Bearer)
        let public = Router::new()
            .route("/auth/providers", get(get_auth_providers))
            .route("/auth/login", post(password_login))
            .route("/auth/register", post(register))
            .route("/auth/refresh", post(refresh_token))
            .route("/auth/logout", post(logout))
            .route("/auth/google", get(google_login));

        // Protected auth routes (require Bearer JWT)
        let protected = Router::new()
            .route("/auth/me", get(get_me))
            .layer(from_fn_with_state(state.clone(), require_auth));

        public.merge(protected).with_state(state)
    }

    /// Build a test router with auth routes, returning the state for further setup
    async fn test_auth_app_with_state(
        auth_config: Option<AuthConfig>,
    ) -> (Router, OrchestratorState) {
        let state = make_server_state(auth_config).await;

        let public = Router::new()
            .route("/auth/providers", get(get_auth_providers))
            .route("/auth/login", post(password_login))
            .route("/auth/register", post(register))
            .route("/auth/refresh", post(refresh_token))
            .route("/auth/logout", post(logout))
            .route("/auth/google", get(google_login));

        let protected = Router::new()
            .route("/auth/me", get(get_me))
            .layer(from_fn_with_state(state.clone(), require_auth));

        let app = public.merge(protected).with_state(state.clone());
        (app, state)
    }

    #[tokio::test]
    async fn test_google_login_returns_auth_url() {
        let app = test_auth_app(Some(test_auth_config())).await;

        let req = HttpRequest::builder()
            .uri("/auth/google")
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let auth_url = json["auth_url"].as_str().unwrap();

        assert!(auth_url.starts_with("https://accounts.google.com/o/oauth2/v2/auth"));
        assert!(auth_url.contains("client_id=test-id"));
        assert!(auth_url.contains("response_type=code"));
    }

    #[tokio::test]
    async fn test_google_login_no_auth_config_returns_403() {
        let app = test_auth_app(None).await;

        let req = HttpRequest::builder()
            .uri("/auth/google")
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn test_get_me_without_token_returns_401_or_403() {
        let app = test_auth_app(Some(test_auth_config())).await;

        let req = HttpRequest::builder()
            .uri("/auth/me")
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        // Without token, the middleware should reject (401 Unauthorized)
        assert!(
            resp.status() == StatusCode::UNAUTHORIZED || resp.status() == StatusCode::FORBIDDEN,
            "Expected 401 or 403, got {}",
            resp.status()
        );
    }

    #[tokio::test]
    async fn test_get_me_with_valid_token() {
        let state = make_server_state(Some(test_auth_config())).await;

        // First, create a user in the mock store
        let user_id = Uuid::new_v4();
        let now = Utc::now();
        let user_node = UserNode {
            id: user_id,
            email: "alice@ffs.holdings".to_string(),
            name: "Alice".to_string(),
            picture_url: Some("https://example.com/photo.jpg".to_string()),
            auth_provider: crate::neo4j::models::AuthProvider::Oidc,
            external_id: Some("google-123".to_string()),
            password_hash: None,
            created_at: now,
            last_login_at: now,
        };
        state
            .orchestrator
            .neo4j()
            .upsert_user(&user_node)
            .await
            .unwrap();

        // Generate a valid token for this user
        let token = encode_jwt(user_id, "alice@ffs.holdings", "Alice", TEST_SECRET, 3600).unwrap();

        // Build app with same state
        let public = Router::new().route("/auth/google", get(google_login));
        let protected = Router::new()
            .route("/auth/me", get(get_me))
            .route("/auth/refresh", post(refresh_token))
            .layer(from_fn_with_state(state.clone(), require_auth));
        let app = public.merge(protected).with_state(state);

        let req = HttpRequest::builder()
            .uri("/auth/me")
            .header("authorization", format!("Bearer {}", token))
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["email"], "alice@ffs.holdings");
        assert_eq!(json["name"], "Alice");
        assert_eq!(json["id"], user_id.to_string());
    }

    #[tokio::test]
    async fn test_refresh_with_cookie_returns_new_token() {
        let state = make_server_state(Some(test_auth_config())).await;

        // Create user in mock store
        let user_id = Uuid::new_v4();
        let now = Utc::now();
        let user_node = UserNode {
            id: user_id,
            email: "bob@ffs.holdings".to_string(),
            name: "Bob".to_string(),
            picture_url: None,
            auth_provider: crate::neo4j::models::AuthProvider::Oidc,
            external_id: Some("google-456".to_string()),
            password_hash: None,
            created_at: now,
            last_login_at: now,
        };
        state
            .orchestrator
            .neo4j()
            .upsert_user(&user_node)
            .await
            .unwrap();

        // Create a refresh token in DB (simulating what login would do)
        let raw_token = refresh::generate_token();
        let token_hash = refresh::hash_token(&raw_token);
        let expires_at = Utc::now() + chrono::Duration::days(7);
        state
            .orchestrator
            .neo4j()
            .create_refresh_token(user_id, &token_hash, expires_at)
            .await
            .unwrap();

        // Build app (refresh is public — no Bearer needed)
        let app = Router::new()
            .route("/auth/refresh", post(refresh_token))
            .with_state(state);

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/refresh")
            .header("cookie", format!("refresh_token={}", raw_token))
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // Verify Set-Cookie header is present (new refresh token after rotation)
        let set_cookie = resp
            .headers()
            .get("set-cookie")
            .expect("Set-Cookie header must be present after refresh");
        let cookie_str = set_cookie.to_str().unwrap();
        assert!(
            cookie_str.contains("refresh_token="),
            "Cookie must contain refresh_token"
        );
        assert!(cookie_str.contains("HttpOnly"), "Cookie must be HttpOnly");
        assert!(cookie_str.contains("Path=/"), "Cookie must have Path=/");

        // Verify the body contains a new access JWT
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let new_access_token = json["token"].as_str().unwrap();
        assert!(!new_access_token.is_empty());

        // Decode to verify claims
        let claims = crate::auth::jwt::decode_jwt(new_access_token, TEST_SECRET).unwrap();
        assert_eq!(claims.sub, user_id.to_string());
        assert_eq!(claims.email, "bob@ffs.holdings");
    }

    #[tokio::test]
    async fn test_refresh_without_cookie_returns_401() {
        let app = test_auth_app(Some(test_auth_config())).await;

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/refresh")
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn test_refresh_with_invalid_cookie_returns_401() {
        let app = test_auth_app(Some(test_auth_config())).await;

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/refresh")
            .header("cookie", "refresh_token=invalid-token-value")
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn test_refresh_revoked_token_returns_401() {
        let state = make_server_state(Some(test_auth_config())).await;

        let user_id = Uuid::new_v4();
        let now = Utc::now();
        let user_node = UserNode {
            id: user_id,
            email: "carol@ffs.holdings".to_string(),
            name: "Carol".to_string(),
            picture_url: None,
            auth_provider: crate::neo4j::models::AuthProvider::Oidc,
            external_id: Some("google-789".to_string()),
            password_hash: None,
            created_at: now,
            last_login_at: now,
        };
        state
            .orchestrator
            .neo4j()
            .upsert_user(&user_node)
            .await
            .unwrap();

        // Create and immediately revoke a refresh token
        let raw_token = refresh::generate_token();
        let token_hash = refresh::hash_token(&raw_token);
        let expires_at = Utc::now() + chrono::Duration::days(7);
        state
            .orchestrator
            .neo4j()
            .create_refresh_token(user_id, &token_hash, expires_at)
            .await
            .unwrap();
        state
            .orchestrator
            .neo4j()
            .revoke_refresh_token(&token_hash)
            .await
            .unwrap();

        let app = Router::new()
            .route("/auth/refresh", post(refresh_token))
            .with_state(state);

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/refresh")
            .header("cookie", format!("refresh_token={}", raw_token))
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn test_refresh_rotation_old_token_invalidated() {
        let state = make_server_state(Some(test_auth_config())).await;

        let user_id = Uuid::new_v4();
        let now = Utc::now();
        let user_node = UserNode {
            id: user_id,
            email: "dave@ffs.holdings".to_string(),
            name: "Dave".to_string(),
            picture_url: None,
            auth_provider: crate::neo4j::models::AuthProvider::Oidc,
            external_id: Some("google-101".to_string()),
            password_hash: None,
            created_at: now,
            last_login_at: now,
        };
        state
            .orchestrator
            .neo4j()
            .upsert_user(&user_node)
            .await
            .unwrap();

        // Create a refresh token
        let raw_token = refresh::generate_token();
        let token_hash = refresh::hash_token(&raw_token);
        let expires_at = Utc::now() + chrono::Duration::days(7);
        state
            .orchestrator
            .neo4j()
            .create_refresh_token(user_id, &token_hash, expires_at)
            .await
            .unwrap();

        // First refresh — should succeed
        let app = Router::new()
            .route("/auth/refresh", post(refresh_token))
            .with_state(state.clone());

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/refresh")
            .header("cookie", format!("refresh_token={}", raw_token))
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // Second refresh with same token — should fail (already revoked by rotation)
        let app2 = Router::new()
            .route("/auth/refresh", post(refresh_token))
            .with_state(state);

        let req2 = HttpRequest::builder()
            .method("POST")
            .uri("/auth/refresh")
            .header("cookie", format!("refresh_token={}", raw_token))
            .body(Body::empty())
            .unwrap();

        let resp2 = app2.oneshot(req2).await.unwrap();
        assert_eq!(resp2.status(), StatusCode::UNAUTHORIZED);
    }

    // ================================================================
    // Logout tests
    // ================================================================

    #[tokio::test]
    async fn test_logout_revokes_token_and_clears_cookie() {
        let state = make_server_state(Some(test_auth_config())).await;

        let user_id = Uuid::new_v4();
        let now = Utc::now();
        let user_node = UserNode {
            id: user_id,
            email: "eve@ffs.holdings".to_string(),
            name: "Eve".to_string(),
            picture_url: None,
            auth_provider: crate::neo4j::models::AuthProvider::Password,
            external_id: None,
            password_hash: Some("hash".to_string()),
            created_at: now,
            last_login_at: now,
        };
        state
            .orchestrator
            .neo4j()
            .upsert_user(&user_node)
            .await
            .unwrap();

        // Create a refresh token
        let raw_token = refresh::generate_token();
        let token_hash = refresh::hash_token(&raw_token);
        let expires_at = Utc::now() + chrono::Duration::days(7);
        state
            .orchestrator
            .neo4j()
            .create_refresh_token(user_id, &token_hash, expires_at)
            .await
            .unwrap();

        let app = Router::new()
            .route("/auth/logout", post(logout))
            .route("/auth/refresh", post(refresh_token))
            .with_state(state.clone());

        // Logout
        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/logout")
            .header("cookie", format!("refresh_token={}", raw_token))
            .body(Body::empty())
            .unwrap();

        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);

        // Verify Set-Cookie clears the cookie
        let set_cookie = resp
            .headers()
            .get("set-cookie")
            .expect("Logout must return Set-Cookie header");
        let cookie_str = set_cookie.to_str().unwrap();
        assert!(
            cookie_str.contains("refresh_token=;"),
            "Cookie value must be cleared"
        );
        assert!(
            cookie_str.contains("Max-Age=0"),
            "Cookie must expire immediately"
        );
        assert!(cookie_str.contains("HttpOnly"), "Cookie must be HttpOnly");
        assert!(cookie_str.contains("Path=/"), "Cookie must have Path=/");

        // Verify the token is now revoked — refresh should fail
        let req2 = HttpRequest::builder()
            .method("POST")
            .uri("/auth/refresh")
            .header("cookie", format!("refresh_token={}", raw_token))
            .body(Body::empty())
            .unwrap();

        let resp2 = app.oneshot(req2).await.unwrap();
        assert_eq!(resp2.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn test_logout_without_cookie_is_idempotent() {
        let app = test_auth_app(Some(test_auth_config())).await;

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/logout")
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);

        // Should still clear the cookie
        let set_cookie = resp.headers().get("set-cookie");
        assert!(
            set_cookie.is_some(),
            "Should still send Set-Cookie to clear"
        );
    }

    #[tokio::test]
    async fn test_logout_with_invalid_token_still_clears_cookie() {
        let app = test_auth_app(Some(test_auth_config())).await;

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/logout")
            .header("cookie", "refresh_token=nonexistent_token")
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);

        // Should still clear the cookie (idempotent)
        let set_cookie = resp
            .headers()
            .get("set-cookie")
            .expect("Should send Set-Cookie even for invalid token");
        let cookie_str = set_cookie.to_str().unwrap();
        assert!(cookie_str.contains("Max-Age=0"));
    }

    // ================================================================
    // Password login tests
    // ================================================================

    fn auth_config_with_root() -> AuthConfig {
        let password_hash = bcrypt::hash("rootpass123", 4).unwrap(); // cost 4 for fast tests
        AuthConfig {
            jwt_secret: TEST_SECRET.to_string(),
            access_token_expiry_secs: 900,
            refresh_token_expiry_secs: 604800,
            allowed_email_domain: None,
            allowed_emails: None,
            frontend_url: None,
            additional_origins: vec![],
            allow_registration: false,
            root_account: Some(crate::RootAccountConfig {
                email: "admin@ffs.holdings".to_string(),
                name: "Admin".to_string(),
                password_hash,
            }),
            oidc: None,
            google_client_id: None,
            google_client_secret: None,
            google_redirect_uri: None,
            root_email: None,
        }
    }

    fn login_body(email: &str, password: &str) -> Body {
        Body::from(
            serde_json::json!({
                "email": email,
                "password": password
            })
            .to_string(),
        )
    }

    #[tokio::test]
    async fn test_login_root_account_success() {
        let app = test_auth_app(Some(auth_config_with_root())).await;

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/login")
            .header("content-type", "application/json")
            .body(login_body("admin@ffs.holdings", "rootpass123"))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // Verify Set-Cookie header is present with correct flags
        let set_cookie = resp
            .headers()
            .get("set-cookie")
            .expect("Login must return Set-Cookie header");
        let cookie_str = set_cookie.to_str().unwrap();
        assert!(
            cookie_str.contains("refresh_token="),
            "Cookie must contain refresh_token"
        );
        assert!(cookie_str.contains("HttpOnly"), "Cookie must be HttpOnly");
        assert!(
            cookie_str.contains("SameSite=Lax"),
            "Cookie must be SameSite=Lax"
        );
        assert!(cookie_str.contains("Path=/"), "Cookie must have Path=/");

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(json["token"].as_str().is_some());
        assert_eq!(json["user"]["email"], "admin@ffs.holdings");
        assert_eq!(json["user"]["name"], "Admin");

        // Verify the access token is valid
        let token = json["token"].as_str().unwrap();
        let claims = crate::auth::jwt::decode_jwt(token, TEST_SECRET).unwrap();
        assert_eq!(claims.email, "admin@ffs.holdings");
    }

    #[tokio::test]
    async fn test_login_root_account_wrong_password() {
        let app = test_auth_app(Some(auth_config_with_root())).await;

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/login")
            .header("content-type", "application/json")
            .body(login_body("admin@ffs.holdings", "wrongpassword"))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn test_login_neo4j_user_success() {
        let (app, state) = test_auth_app_with_state(Some(auth_config_with_root())).await;

        // Create a password user in the mock store
        let password_hash = bcrypt::hash("userpass456", 4).unwrap();
        state
            .orchestrator
            .neo4j()
            .create_password_user("alice@ffs.holdings", "Alice", &password_hash)
            .await
            .unwrap();

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/login")
            .header("content-type", "application/json")
            .body(login_body("alice@ffs.holdings", "userpass456"))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["user"]["email"], "alice@ffs.holdings");
        assert_eq!(json["user"]["name"], "Alice");
    }

    #[tokio::test]
    async fn test_login_neo4j_user_wrong_password() {
        let (app, state) = test_auth_app_with_state(Some(auth_config_with_root())).await;

        // Create a password user
        let password_hash = bcrypt::hash("correctpass", 4).unwrap();
        state
            .orchestrator
            .neo4j()
            .create_password_user("bob@ffs.holdings", "Bob", &password_hash)
            .await
            .unwrap();

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/login")
            .header("content-type", "application/json")
            .body(login_body("bob@ffs.holdings", "wrongpass"))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn test_login_unknown_email_returns_401() {
        let app = test_auth_app(Some(auth_config_with_root())).await;

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/login")
            .header("content-type", "application/json")
            .body(login_body("nobody@ffs.holdings", "anything"))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        // Should be 401 (not 404) — no user enumeration
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn test_login_no_auth_config_returns_403() {
        let app = test_auth_app(None).await;

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/login")
            .header("content-type", "application/json")
            .body(login_body("admin@ffs.holdings", "pass"))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn test_login_no_password_auth_returns_403() {
        // Config with OIDC only (no root account)
        let config = test_auth_config(); // has no root_account
        let app = test_auth_app(Some(config)).await;

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/login")
            .header("content-type", "application/json")
            .body(login_body("admin@ffs.holdings", "pass"))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    // ================================================================
    // GET /auth/providers tests
    // ================================================================

    async fn get_providers_json(app: Router) -> serde_json::Value {
        let req = HttpRequest::builder()
            .uri("/auth/providers")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        serde_json::from_slice(&body).unwrap()
    }

    #[tokio::test]
    async fn test_providers_no_auth_config() {
        let app = test_auth_app(None).await;
        let json = get_providers_json(app).await;

        assert_eq!(json["auth_required"], false);
        assert_eq!(json["providers"].as_array().unwrap().len(), 0);
        assert_eq!(json["allow_registration"], false);
    }

    #[tokio::test]
    async fn test_providers_password_only() {
        let config = auth_config_with_root();
        let app = test_auth_app(Some(config)).await;
        let json = get_providers_json(app).await;

        assert_eq!(json["auth_required"], true);
        let providers = json["providers"].as_array().unwrap();
        assert_eq!(providers.len(), 1);
        assert_eq!(providers[0]["id"], "password");
        assert_eq!(providers[0]["type"], "password");
        assert_eq!(providers[0]["name"], "Email & Password");
        assert_eq!(json["allow_registration"], false);
    }

    #[tokio::test]
    async fn test_providers_oidc_only() {
        // test_auth_config has legacy google_* fields → effective_oidc() returns Some
        let config = test_auth_config();
        let app = test_auth_app(Some(config)).await;
        let json = get_providers_json(app).await;

        assert_eq!(json["auth_required"], true);
        let providers = json["providers"].as_array().unwrap();
        assert_eq!(providers.len(), 1);
        assert_eq!(providers[0]["id"], "oidc");
        assert_eq!(providers[0]["type"], "oidc");
        // Legacy google fields → provider_name defaults to "Google"
        assert_eq!(providers[0]["name"], "Google");
    }

    #[tokio::test]
    async fn test_providers_both_password_and_oidc() {
        let mut config = auth_config_with_root();
        // Add legacy Google OIDC
        config.google_client_id = Some("test-id".to_string());
        config.google_client_secret = Some("test-secret".to_string());
        config.google_redirect_uri = Some("http://localhost/callback".to_string());

        let app = test_auth_app(Some(config)).await;
        let json = get_providers_json(app).await;

        assert_eq!(json["auth_required"], true);
        let providers = json["providers"].as_array().unwrap();
        assert_eq!(providers.len(), 2);

        let types: Vec<&str> = providers
            .iter()
            .map(|p| p["type"].as_str().unwrap())
            .collect();
        assert!(types.contains(&"password"));
        assert!(types.contains(&"oidc"));
    }

    #[tokio::test]
    async fn test_providers_allow_registration_true() {
        let mut config = auth_config_with_root();
        config.allow_registration = true;

        let app = test_auth_app(Some(config)).await;
        let json = get_providers_json(app).await;

        assert_eq!(json["allow_registration"], true);
    }

    // ================================================================
    // The deciding address is not claimable with a password (24/11/2026)
    //
    // `register` only refuses a duplicate of a PASSWORD account; the address named by
    // `auth.root_email` belongs to an OIDC account, invisible to that check — and
    // `is_deciding_account` matches on the EMAIL. Without these two guards, whoever
    // registered that address first would decide for every user of the server.
    // ================================================================

    #[tokio::test]
    async fn registration_cannot_take_the_address_of_the_deciding_account() {
        let mut config = auth_config_with_registration();
        config.root_email = Some("owner@ffs.holdings".to_string());
        let app = test_auth_app(Some(config)).await;

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/register")
            .header("content-type", "application/json")
            // Case is not a hiding place: the comparison is the one `is_deciding_account` does.
            .body(register_body(
                "Owner@FFS.holdings",
                "securepass123",
                "Owner",
            ))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CONFLICT);

        // Any other address still registers: the guard is not a registration switch.
        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/register")
            .header("content-type", "application/json")
            .body(register_body(
                "someone@ffs.holdings",
                "securepass123",
                "Someone",
            ))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn a_password_account_cannot_impersonate_the_oidc_deciding_account() {
        let mut config = auth_config_with_root();
        // The OIDC-designated account is NOT the configured password root.
        config.root_email = Some("owner@ffs.holdings".to_string());
        let (app, state) = test_auth_app_with_state(Some(config)).await;

        // An account already bearing that address (created before the guard, or by hand).
        let password_hash = bcrypt::hash("userpass456", 4).unwrap();
        state
            .orchestrator
            .neo4j()
            .create_password_user("owner@ffs.holdings", "Owner", &password_hash)
            .await
            .unwrap();

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/login")
            .header("content-type", "application/json")
            .body(login_body("owner@ffs.holdings", "userpass456"))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // The configured password root keeps signing in with its password.
        let app = test_auth_app(Some(auth_config_with_root())).await;
        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/login")
            .header("content-type", "application/json")
            .body(login_body("admin@ffs.holdings", "rootpass123"))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    // ================================================================
    // has_deciding_account (24/11/2026): the screens must be able to say
    // « nobody decides on this server » instead of « ask the administrator »
    // ================================================================

    #[tokio::test]
    async fn providers_say_no_deciding_account_when_the_server_names_none() {
        // OIDC only, no root_account and no root_email: every server-wide setting is
        // refused to everyone. This is the state that made dev.ffs.dev a dead end.
        let app = test_auth_app(Some(test_auth_config())).await;
        let json = get_providers_json(app).await;

        assert_eq!(json["has_deciding_account"], false);
    }

    #[tokio::test]
    async fn providers_say_a_deciding_account_exists_without_naming_it() {
        let mut config = test_auth_config();
        config.root_email = Some("Owner@FFS.holdings".to_string());

        let app = test_auth_app(Some(config)).await;
        let json = get_providers_json(app).await;

        assert_eq!(json["has_deciding_account"], true);
        // This route is public: it must not leak the address it names.
        let body = json.to_string().to_lowercase();
        assert!(
            !body.contains("owner@"),
            "public body leaks the account: {body}"
        );
    }

    #[tokio::test]
    async fn providers_say_everyone_decides_without_authentication() {
        // No auth at all: one person, no third party — nothing is out of reach.
        let app = test_auth_app(None).await;
        let json = get_providers_json(app).await;

        assert_eq!(json["auth_required"], false);
        assert_eq!(json["has_deciding_account"], true);
    }

    #[tokio::test]
    async fn get_me_is_root_for_the_oidc_account_named_by_root_email() {
        // The measured case: an OIDC user has a RANDOM UUID (MERGE by email), so the
        // deterministic identifier derived from an email can never recognise it. Only
        // the email comparison can, hence auth.root_email.
        let mut config = test_auth_config();
        config.root_email = Some("owner@ffs.holdings".to_string());
        let state = make_server_state(Some(config)).await;

        let owner_id = Uuid::new_v4();
        let token = encode_jwt(owner_id, "Owner@ffs.holdings", "Owner", TEST_SECRET, 3600).unwrap();
        let app = Router::new()
            .route("/auth/me", get(get_me))
            .layer(from_fn_with_state(state.clone(), require_auth))
            .with_state(state.clone());

        let req = HttpRequest::builder()
            .uri("/auth/me")
            .header("authorization", format!("Bearer {}", token))
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["is_root"], true);

        // Somebody else, on the same server, is not root.
        let other = encode_jwt(
            Uuid::new_v4(),
            "other@ffs.holdings",
            "Other",
            TEST_SECRET,
            3600,
        )
        .unwrap();
        let app = Router::new()
            .route("/auth/me", get(get_me))
            .layer(from_fn_with_state(state.clone(), require_auth))
            .with_state(state);
        let req = HttpRequest::builder()
            .uri("/auth/me")
            .header("authorization", format!("Bearer {}", other))
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["is_root"], false);
    }

    // ================================================================
    // POST /auth/register tests
    // ================================================================

    fn auth_config_with_registration() -> AuthConfig {
        let mut config = auth_config_with_root();
        config.allow_registration = true;
        config
    }

    fn register_body(email: &str, password: &str, name: &str) -> Body {
        Body::from(
            serde_json::json!({
                "email": email,
                "password": password,
                "name": name
            })
            .to_string(),
        )
    }

    #[tokio::test]
    async fn test_register_success() {
        let app = test_auth_app(Some(auth_config_with_registration())).await;

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/register")
            .header("content-type", "application/json")
            .body(register_body(
                "newuser@ffs.holdings",
                "securepass123",
                "New User",
            ))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(json["token"].as_str().is_some());
        assert_eq!(json["user"]["email"], "newuser@ffs.holdings");
        assert_eq!(json["user"]["name"], "New User");

        // Verify the token is valid
        let token = json["token"].as_str().unwrap();
        let claims = crate::auth::jwt::decode_jwt(token, TEST_SECRET).unwrap();
        assert_eq!(claims.email, "newuser@ffs.holdings");
    }

    #[tokio::test]
    async fn test_register_disabled_returns_403() {
        // allow_registration = false (default)
        let app = test_auth_app(Some(auth_config_with_root())).await;

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/register")
            .header("content-type", "application/json")
            .body(register_body(
                "newuser@ffs.holdings",
                "securepass123",
                "New User",
            ))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn test_register_duplicate_email_returns_409() {
        let (app, state) = test_auth_app_with_state(Some(auth_config_with_registration())).await;

        // Pre-create a password user
        let password_hash = bcrypt::hash("existing123", 4).unwrap();
        state
            .orchestrator
            .neo4j()
            .create_password_user("existing@ffs.holdings", "Existing", &password_hash)
            .await
            .unwrap();

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/register")
            .header("content-type", "application/json")
            .body(register_body(
                "existing@ffs.holdings",
                "newpass123",
                "Another",
            ))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn test_register_invalid_email() {
        let app = test_auth_app(Some(auth_config_with_registration())).await;

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/register")
            .header("content-type", "application/json")
            .body(register_body("not-an-email", "securepass123", "User"))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_register_password_too_short() {
        let app = test_auth_app(Some(auth_config_with_registration())).await;

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/register")
            .header("content-type", "application/json")
            .body(register_body("user@ffs.holdings", "short", "User"))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_register_empty_name() {
        let app = test_auth_app(Some(auth_config_with_registration())).await;

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/register")
            .header("content-type", "application/json")
            .body(register_body("user@ffs.holdings", "securepass123", "  "))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_register_wrong_domain() {
        let mut config = auth_config_with_registration();
        config.allowed_email_domain = Some("ffs.holdings".to_string());

        let app = test_auth_app(Some(config)).await;

        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/register")
            .header("content-type", "application/json")
            .body(register_body("user@gmail.com", "securepass123", "User"))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn test_providers_explicit_oidc_config() {
        let config = AuthConfig {
            jwt_secret: TEST_SECRET.to_string(),
            access_token_expiry_secs: 900,
            refresh_token_expiry_secs: 604800,
            allowed_email_domain: None,
            allowed_emails: None,
            frontend_url: None,
            additional_origins: vec![],
            allow_registration: false,
            root_account: None,
            oidc: Some(crate::OidcConfig {
                provider_key: None,
                provider_name: "Okta".to_string(),
                client_id: "okta-id".to_string(),
                client_secret: "okta-secret".to_string(),
                redirect_uri: "http://localhost/callback".to_string(),
                auth_endpoint: Some("https://okta.example.com/authorize".to_string()),
                token_endpoint: Some("https://okta.example.com/token".to_string()),
                userinfo_endpoint: Some("https://okta.example.com/userinfo".to_string()),
                scopes: "openid email profile".to_string(),
                discovery_url: None,
                extra_auth_params: Default::default(),
                native_redirect_uri: None,
            }),
            google_client_id: None,
            google_client_secret: None,
            google_redirect_uri: None,
            root_email: None,
        };

        let app = test_auth_app(Some(config)).await;
        let json = get_providers_json(app).await;

        let providers = json["providers"].as_array().unwrap();
        assert_eq!(providers.len(), 1);
        assert_eq!(providers[0]["name"], "Okta");
        assert_eq!(providers[0]["type"], "oidc");
    }

    // ------------------------------------------------------------------
    // Native OIDC sign-in (system browser, no HTTP listener)
    // ------------------------------------------------------------------

    const NATIVE_REDIRECT: &str = "holdings.ffs.project-orchestrator:/oidc/callback";

    fn oidc_config_for(redirect: &str) -> crate::OidcConfig {
        crate::OidcConfig {
            provider_key: None,
            provider_name: "Okta".to_string(),
            client_id: "okta-id".to_string(),
            client_secret: "okta-secret".to_string(),
            redirect_uri: redirect.to_string(),
            auth_endpoint: Some("https://okta.example.com/authorize".to_string()),
            token_endpoint: Some("https://okta.example.com/token".to_string()),
            userinfo_endpoint: Some("https://okta.example.com/userinfo".to_string()),
            scopes: "openid email profile".to_string(),
            discovery_url: None,
            extra_auth_params: Default::default(),
            native_redirect_uri: None,
        }
    }

    /// Router with the providers and native routes, an OIDC client registered on `redirect`.
    async fn native_app(redirect: &str) -> Router {
        let mut config = auth_config_with_root();
        config.oidc = Some(oidc_config_for(redirect));
        let mut state = make_server_state(Some(config)).await;
        std::sync::Arc::get_mut(&mut state)
            .expect("make_server_state returns a fresh, unshared state")
            .oidc_client = Some(std::sync::Arc::new(
            crate::auth::oidc::OidcClient::from_config(&oidc_config_for(redirect)).unwrap(),
        ));
        Router::new()
            .route("/auth/providers", get(get_auth_providers))
            .route("/auth/oidc/native/begin", post(native_oidc_begin))
            .route("/auth/oidc/native/complete", post(native_oidc_complete))
            .with_state(state)
    }

    fn native_post(uri: &str, body: &str, in_process: bool) -> HttpRequest<Body> {
        let mut req = HttpRequest::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        if in_process {
            crate::auth::native_login::NativeTransport::mark(req.extensions_mut());
        }
        req
    }

    async fn status_and_json(resp: axum::response::Response) -> (StatusCode, serde_json::Value) {
        let status = resp.status();
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        (status, serde_json::from_slice(&body).unwrap_or_default())
    }

    #[tokio::test]
    async fn native_routes_refuse_a_request_that_did_not_enter_in_process() {
        let app = native_app(NATIVE_REDIRECT).await;
        for uri in ["/auth/oidc/native/begin", "/auth/oidc/native/complete"] {
            let (status, json) = status_and_json(
                app.clone()
                    .oneshot(native_post(uri, r#"{"url":"x:/y?state=z"}"#, false))
                    .await
                    .unwrap(),
            )
            .await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{uri}");
            assert_eq!(json["code"], "native_transport_only", "{uri}");
        }
    }

    #[tokio::test]
    async fn native_routes_do_not_trust_a_header_claiming_the_native_transport() {
        let app = native_app(NATIVE_REDIRECT).await;
        let mut req = native_post("/auth/oidc/native/begin", "{}", false);
        for name in ["x-po-native", "x-native-transport", "x-po-ipc", "origin"] {
            req.headers_mut().insert(name, "true".parse().unwrap());
        }
        let (status, json) = status_and_json(app.oneshot(req).await.unwrap()).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(json["code"], "native_transport_only");
    }

    #[tokio::test]
    async fn native_begin_returns_a_pkce_url_on_the_registered_scheme() {
        let app = native_app(NATIVE_REDIRECT).await;
        let (status, json) = status_and_json(
            app.oneshot(native_post("/auth/oidc/native/begin", "{}", true))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let url = json["auth_url"].as_str().unwrap();
        let state = json["state"].as_str().unwrap();
        assert!(url.starts_with("https://okta.example.com/authorize?"));
        assert!(url.contains("code_challenge_method=S256"));
        assert!(url.contains("code_challenge="));
        assert!(url.contains(&format!("state={state}")));
        assert!(url.contains(&format!(
            "redirect_uri={}",
            urlencoding::encode(NATIVE_REDIRECT)
        )));
        assert!(
            !url.contains("code_verifier"),
            "the verifier never leaves the engine"
        );
        assert_eq!(json["expires_in"], 300);
    }

    #[tokio::test]
    async fn native_begin_for_a_loopback_registered_client_needs_the_http_path() {
        // A Desktop-type client registered on a loopback redirect cannot return to a
        // custom scheme: it is refused here and stays on the explicit HTTP path.
        let app = native_app("http://127.0.0.1:8080/auth/oidc/callback").await;
        let (status, json) = status_and_json(
            app.oneshot(native_post("/auth/oidc/native/begin", "{}", true))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(json["code"], "unknown_profile");
    }

    #[tokio::test]
    async fn native_complete_refuses_a_forged_wrong_redirect_and_replayed_callback() {
        let app = native_app(NATIVE_REDIRECT).await;

        // Forged state: no transaction.
        let (status, json) = status_and_json(
            app.clone()
                .oneshot(native_post(
                    "/auth/oidc/native/complete",
                    &format!(r#"{{"url":"{NATIVE_REDIRECT}?state=forged&code=abc"}}"#),
                    true,
                ))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(json["code"], "unknown_transaction");

        // A real transaction, returned on another path: refused, and spent.
        let (_, begun) = status_and_json(
            app.clone()
                .oneshot(native_post("/auth/oidc/native/begin", "{}", true))
                .await
                .unwrap(),
        )
        .await;
        let state = begun["state"].as_str().unwrap();
        let wrong = format!(
            r#"{{"url":"holdings.ffs.project-orchestrator:/elsewhere?state={state}&code=abc"}}"#
        );
        let (status, json) = status_and_json(
            app.clone()
                .oneshot(native_post("/auth/oidc/native/complete", &wrong, true))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(json["code"], "redirect_mismatch");

        let right = format!(r#"{{"url":"{NATIVE_REDIRECT}?state={state}&code=abc"}}"#);
        let (status, json) = status_and_json(
            app.oneshot(native_post("/auth/oidc/native/complete", &right, true))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(json["code"], "replayed");
    }

    #[tokio::test]
    async fn providers_report_native_or_needs_http_for_the_oidc_entry_only() {
        let native = get_providers_json(native_app(NATIVE_REDIRECT).await).await;
        let oidc = native["providers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == "oidc")
            .unwrap();
        assert_eq!(oidc["native"], true);
        assert_eq!(oidc["needs_http"], false);
        // The scheme the desktop must receive, so a client can check it is announced.
        assert_eq!(oidc["native_scheme"], "holdings.ffs.project-orchestrator");

        let legacy =
            get_providers_json(native_app("http://localhost:3000/auth/callback").await).await;
        let providers = legacy["providers"].as_array().unwrap();
        let oidc = providers.iter().find(|p| p["id"] == "oidc").unwrap();
        assert_eq!(oidc["native"], false);
        assert_eq!(oidc["needs_http"], true);
        // The password entry carries neither field: existing consumers are unchanged.
        let password = providers.iter().find(|p| p["id"] == "password").unwrap();
        assert!(password.get("native").is_none());
        assert!(password.get("needs_http").is_none());
    }

    /// Router for a deployment that keeps its web callback AND registers a dedicated
    /// native redirect on the same provider client.
    async fn dedicated_native_app(web: &str, native: &str) -> Router {
        let mut oidc = oidc_config_for(web);
        oidc.native_redirect_uri = Some(native.to_string());
        let mut config = auth_config_with_root();
        config.oidc = Some(oidc.clone());
        let mut state = make_server_state(Some(config)).await;
        std::sync::Arc::get_mut(&mut state)
            .expect("make_server_state returns a fresh, unshared state")
            .oidc_client = Some(std::sync::Arc::new(
            crate::auth::oidc::OidcClient::from_config(&oidc).unwrap(),
        ));
        Router::new()
            .route("/auth/providers", get(get_auth_providers))
            .route("/auth/oidc", get(oidc_login))
            .route("/auth/oidc/native/begin", post(native_oidc_begin))
            .with_state(state)
    }

    #[tokio::test]
    async fn a_dedicated_native_redirect_leaves_the_web_login_of_the_same_deployment_intact() {
        let app = dedicated_native_app("https://ffs.dev/auth/callback", NATIVE_REDIRECT).await;

        // Providers: the desktop can sign in natively, no HTTP path needed.
        let providers = get_providers_json(app.clone()).await;
        let oidc = providers["providers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == "oidc")
            .unwrap();
        assert_eq!(oidc["native"], true);
        assert_eq!(oidc["needs_http"], false);

        // Web login (GET /auth/oidc) still returns the web redirect and no PKCE.
        let (status, web) = status_and_json(
            app.clone()
                .oneshot(
                    HttpRequest::builder()
                        .uri("/auth/oidc")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let web_url = web["auth_url"].as_str().unwrap();
        assert!(web_url.contains(&format!(
            "redirect_uri={}",
            urlencoding::encode("https://ffs.dev/auth/callback")
        )));
        assert!(!web_url.contains("code_challenge"));

        // Native begin returns on the dedicated scheme.
        let (status, native) = status_and_json(
            app.oneshot(native_post("/auth/oidc/native/begin", "{}", true))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(native["auth_url"].as_str().unwrap().contains(&format!(
            "redirect_uri={}",
            urlencoding::encode(NATIVE_REDIRECT)
        )));
    }

    async fn oidc_callback_test_app(config: AuthConfig) -> (Router, OrchestratorState) {
        let client = if config.oidc.is_some() {
            Some(Arc::new(
                crate::auth::oidc::OidcClient::from_auth_config(&config)
                    .await
                    .unwrap(),
            ))
        } else {
            None
        };
        let mut state = make_server_state(Some(config)).await;
        Arc::get_mut(&mut state).unwrap().oidc_client = client;
        let app = Router::new()
            .route("/auth/oidc/callback", post(oidc_callback))
            .route("/auth/oidc/native/begin", post(native_oidc_begin))
            .route("/auth/oidc/native/complete", post(native_oidc_complete))
            .with_state(state.clone());
        (app, state)
    }

    async fn begin_oidc_for_test(app: &Router) -> serde_json::Value {
        let response = app
            .clone()
            .oneshot(native_post("/auth/oidc/native/begin", "{}", true))
            .await
            .unwrap();
        let (status, body) = status_and_json(response).await;
        assert_eq!(status, StatusCode::OK);
        body
    }

    async fn complete_oidc_for_test(app: &Router, state: &str, callback_query: &str) -> Response {
        let url = format!("{NATIVE_REDIRECT}?state={state}&{callback_query}");
        let body = serde_json::json!({ "url": url }).to_string();
        app.clone()
            .oneshot(native_post("/auth/oidc/native/complete", &body, true))
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn discovered_oidc_provider_shares_identity_and_refresh_contract_between_native_and_web()
    {
        use wiremock::matchers::{header, method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let provider = MockServer::start().await;
        let base = provider.uri();
        Mock::given(method("GET"))
            .and(path("/.well-known/openid-configuration"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "authorization_endpoint": format!("{base}/authorize"),
                "token_endpoint": format!("{base}/token"),
                "userinfo_endpoint": format!("{base}/userinfo"),
            })))
            .expect(1)
            .mount(&provider)
            .await;
        Mock::given(method("POST"))
            .and(path("/token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "fixture-access",
                "token_type": "Bearer",
            })))
            .expect(3)
            .mount(&provider)
            .await;
        Mock::given(method("GET"))
            .and(path("/userinfo"))
            .and(header("authorization", "Bearer fixture-access"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "sub": "fixture-subject",
                "email": "native@example.test",
                "name": "Fixture Account",
            })))
            .expect(3)
            .mount(&provider)
            .await;

        let web_origin = "https://alternate.example.test";
        let web_redirect = "https://po.example.test/auth/callback";
        let mut oidc = oidc_config_for(web_redirect);
        oidc.native_redirect_uri = Some(NATIVE_REDIRECT.to_string());
        oidc.discovery_url = Some(format!("{base}/.well-known/openid-configuration"));
        oidc.auth_endpoint = None;
        oidc.token_endpoint = None;
        oidc.userinfo_endpoint = None;
        let mut config = test_auth_config();
        config.allowed_email_domain = Some("example.test".to_string());
        config.additional_origins = vec![web_origin.to_string()];
        config.oidc = Some(oidc);
        let (app, state) = oidc_callback_test_app(config).await;

        let begun = begin_oidc_for_test(&app).await;
        let authorize = url::Url::parse(begun["auth_url"].as_str().unwrap()).unwrap();
        let params: std::collections::HashMap<_, _> = authorize.query_pairs().collect();
        assert_eq!(authorize.path(), "/authorize");
        assert_eq!(params["redirect_uri"], NATIVE_REDIRECT);
        let challenge = &params["code_challenge"];
        let native =
            complete_oidc_for_test(&app, begun["state"].as_str().unwrap(), "code=native").await;
        let mut responses = vec![native];
        for (code, origin) in [("web-static", None), ("web-dynamic", Some(web_origin))] {
            let body = serde_json::json!({ "code": code, "origin": origin }).to_string();
            responses.push(
                app.clone()
                    .oneshot(native_post("/auth/oidc/callback", &body, false))
                    .await
                    .unwrap(),
            );
        }

        let user = state
            .orchestrator
            .neo4j()
            .get_user_by_provider_id("oidc", "fixture-subject")
            .await
            .unwrap()
            .unwrap();
        let mut refresh_tokens = std::collections::HashSet::new();
        for response in responses {
            let cookie = response.headers()[SET_COOKIE].to_str().unwrap().to_string();
            assert!(cookie.contains("HttpOnly"));
            assert!(cookie.contains("SameSite=Lax"));
            let raw_token = cookie
                .strip_prefix("refresh_token=")
                .unwrap()
                .split(';')
                .next()
                .unwrap();
            let stored = state
                .orchestrator
                .neo4j()
                .validate_refresh_token(&refresh::hash_token(raw_token))
                .await
                .unwrap()
                .unwrap();
            assert_eq!(stored.user_id, user.id);
            assert!(refresh_tokens.insert(raw_token.to_string()));
            let (status, body) = status_and_json(response).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(body["user"]["id"], user.id.to_string());
            assert_eq!(body["user"]["email"], "native@example.test");
            assert_eq!(body["user"]["name"], "Fixture Account");
            let claims =
                crate::auth::jwt::decode_jwt(body["token"].as_str().unwrap(), TEST_SECRET).unwrap();
            assert_eq!(claims.sub, user.id.to_string());
            assert_eq!(claims.email, user.email);
        }

        let requests = provider.received_requests().await.unwrap();
        let forms: Vec<std::collections::HashMap<_, _>> = requests
            .iter()
            .filter(|req| req.url.path() == "/token")
            .map(|req| url::form_urlencoded::parse(&req.body).collect())
            .collect();
        assert_eq!(forms.len(), 3);
        for (form, code, redirect) in [
            (&forms[0], "native", NATIVE_REDIRECT),
            (&forms[1], "web-static", web_redirect),
            (
                &forms[2],
                "web-dynamic",
                "https://alternate.example.test/auth/callback",
            ),
        ] {
            assert_eq!(form["code"], code);
            assert_eq!(form["redirect_uri"], redirect);
            assert_eq!(form["grant_type"], "authorization_code");
            assert_eq!(form["client_id"], "okta-id");
        }
        assert_eq!(
            crate::auth::native_login::s256_challenge(&forms[0]["code_verifier"]),
            challenge.as_ref()
        );
        assert!(!forms[1].contains_key("code_verifier"));
        assert!(!forms[2].contains_key("code_verifier"));
    }

    #[tokio::test]
    async fn oidc_native_provider_errors_are_redacted_and_issue_no_session() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let provider = MockServer::start().await;
        const PROVIDER_DETAIL: &str = "private-fixture-detail";
        Mock::given(method("POST"))
            .and(path("/token"))
            .respond_with(ResponseTemplate::new(503).set_body_string(PROVIDER_DETAIL))
            .expect(1)
            .mount(&provider)
            .await;
        let mut oidc = oidc_config_for(NATIVE_REDIRECT);
        oidc.token_endpoint = Some(format!("{}/token", provider.uri()));
        let mut config = test_auth_config();
        config.oidc = Some(oidc);
        let (app, _) = oidc_callback_test_app(config).await;

        for (query, expected_status, expected_code) in [
            (
                "error=private-fixture-detail",
                StatusCode::FORBIDDEN,
                "provider_denied",
            ),
            (
                "code=fixture-code",
                StatusCode::BAD_GATEWAY,
                "exchange_failed",
            ),
        ] {
            let begun = begin_oidc_for_test(&app).await;
            let response =
                complete_oidc_for_test(&app, begun["state"].as_str().unwrap(), query).await;
            assert!(!response.headers().contains_key(SET_COOKIE));
            let (status, body) = status_and_json(response).await;
            assert_eq!(status, expected_status);
            assert_eq!(body["code"], expected_code);
            assert!(!body.to_string().contains(PROVIDER_DETAIL));
        }
    }

    #[tokio::test]
    async fn native_oidc_routes_refuse_a_missing_provider() {
        let (app, _) = oidc_callback_test_app(test_auth_config()).await;
        for uri in ["/auth/oidc/native/begin", "/auth/oidc/native/complete"] {
            let response = app
                .clone()
                .oneshot(native_post(
                    uri,
                    r#"{"url":"com.example.po:/oidc/callback"}"#,
                    true,
                ))
                .await
                .unwrap();
            let (status, body) = status_and_json(response).await;
            assert_eq!(status, StatusCode::FORBIDDEN);
            assert_eq!(body["code"], "oidc_not_configured");
        }
    }

    #[tokio::test]
    async fn native_oidc_begin_caps_pending_transactions() {
        let app = native_app(NATIVE_REDIRECT).await;
        for _ in 0..crate::auth::native_login::MAX_PENDING {
            begin_oidc_for_test(&app).await;
        }

        let response = app
            .oneshot(native_post("/auth/oidc/native/begin", "{}", true))
            .await
            .unwrap();
        let (status, body) = status_and_json(response).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(body["code"], "too_many_pending");
    }

    // ------------------------------------------------------------------
    // ws-ticket / mcp-token hardening
    // ------------------------------------------------------------------

    use crate::auth::jwt::Claims;

    fn router_with(state: OrchestratorState) -> Router {
        Router::new()
            .route("/auth/ws-ticket", post(ws_ticket))
            .route(
                "/auth/mcp-tokens",
                post(create_mcp_token).layer(from_fn_with_state(state.clone(), require_auth)),
            )
            .with_state(state)
    }

    async fn post_status(app: Router, uri: &str, auth: Option<String>, body: &str) -> StatusCode {
        let mut b = HttpRequest::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json");
        if let Some(a) = auth {
            b = b.header("authorization", format!("Bearer {a}"));
        }
        app.oneshot(b.body(Body::from(body.to_string())).unwrap())
            .await
            .unwrap()
            .status()
    }

    fn sample_claims() -> Claims {
        let now = chrono::Utc::now().timestamp();
        Claims {
            sub: Uuid::new_v4().to_string(),
            email: "alice@ffs.holdings".to_string(),
            name: "Alice".to_string(),
            iat: now,
            exp: now + 600,
            token_type: None,
            scope: None,
            jti: None,
        }
    }

    #[tokio::test]
    async fn test_ws_ticket_bearer_refuses_revoked_mcp_token() {
        let cfg = test_auth_config();
        let state = make_server_state(Some(cfg.clone())).await;
        let user = Uuid::new_v4();
        let (token, _jti) = crate::auth::jwt::encode_mcp_token(
            user,
            "alice@ffs.holdings",
            "Alice",
            "mcp:read",
            &cfg.jwt_secret,
            3600,
        )
        .unwrap();
        // jti never stored -> unknown/revoked
        let status = post_status(router_with(state), "/auth/ws-ticket", Some(token), "").await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn test_ws_ticket_bearer_refuses_vault_token() {
        let cfg = test_auth_config();
        let state = make_server_state(Some(cfg.clone())).await;
        let token =
            crate::auth::jwt::generate_vault_token(&sample_claims(), "sess1", &cfg.jwt_secret, 600)
                .unwrap();
        let status = post_status(router_with(state), "/auth/ws-ticket", Some(token), "").await;
        assert_eq!(status, StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn test_ws_ticket_bearer_refuses_email_outside_allowlist() {
        let mut cfg = test_auth_config();
        cfg.allowed_email_domain = Some("other.example".to_string());
        let state = make_server_state(Some(cfg.clone())).await;
        let token = encode_jwt(
            Uuid::new_v4(),
            "alice@ffs.holdings",
            "Alice",
            &cfg.jwt_secret,
            600,
        )
        .unwrap();
        let status = post_status(router_with(state), "/auth/ws-ticket", Some(token), "").await;
        assert_eq!(status, StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn test_ws_ticket_cookie_refuses_email_outside_allowlist() {
        let mut cfg = test_auth_config();
        cfg.allowed_email_domain = Some("other.example".to_string());
        let state = make_server_state(Some(cfg)).await;
        let neo4j = state.orchestrator.neo4j();
        let user = neo4j
            .create_password_user("alice@ffs.holdings", "Alice", "hash")
            .await
            .unwrap();
        let raw = refresh::generate_token();
        neo4j
            .create_refresh_token(
                user.id,
                &refresh::hash_token(&raw),
                chrono::Utc::now() + chrono::Duration::hours(1),
            )
            .await
            .unwrap();
        let req = HttpRequest::builder()
            .method("POST")
            .uri("/auth/ws-ticket")
            .header("cookie", format!("refresh_token={raw}"))
            .body(Body::empty())
            .unwrap();
        let status = router_with(state).oneshot(req).await.unwrap().status();
        assert!(
            status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN,
            "got {status}"
        );
    }

    #[tokio::test]
    async fn test_create_mcp_token_refuses_agent_session_token() {
        let cfg = test_auth_config();
        let state = make_server_state(Some(cfg.clone())).await;
        let (token, jti) =
            crate::auth::jwt::generate_session_token(&sample_claims(), None, &cfg.jwt_secret, 600)
                .unwrap();
        crate::auth::agent_tokens::register(&jti, None);
        let status = post_status(
            router_with(state),
            "/auth/mcp-tokens",
            Some(token),
            r#"{"label":"x"}"#,
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn test_create_mcp_token_accepts_human_session() {
        let cfg = test_auth_config();
        let state = make_server_state(Some(cfg.clone())).await;
        let token = encode_jwt(
            Uuid::new_v4(),
            "alice@ffs.holdings",
            "Alice",
            &cfg.jwt_secret,
            600,
        )
        .unwrap();
        let status = post_status(
            router_with(state),
            "/auth/mcp-tokens",
            Some(token),
            r#"{"label":"x"}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }

    // ========================================================================
    // MCP tokens — purge (DELETE /auth/mcp-tokens)
    //
    // These are the first tests of the MCP-token endpoints at all. They run
    // against the in-memory store. NOTE: the Cypher in `neo4j/user.rs` is a
    // SECOND implementation of the same predicate and is NOT covered here (it
    // needs a live Neo4j). The two predicates are kept textually parallel on
    // purpose — "owned by this user AND (revoked OR expired)" — so a reader
    // can diff them by eye. A drift between them would not be caught by these
    // tests, which is a real gap, not an oversight.
    // ========================================================================

    /// Router exposing the four MCP-token routes behind `require_auth`.
    async fn test_mcp_tokens_app(auth_config: Option<AuthConfig>) -> (Router, OrchestratorState) {
        let state = make_server_state(auth_config).await;
        let app = Router::new()
            .route(
                "/auth/mcp-tokens",
                get(list_mcp_tokens)
                    .post(create_mcp_token)
                    .delete(purge_mcp_tokens),
            )
            .route(
                "/auth/mcp-tokens/{jti}",
                axum::routing::delete(revoke_mcp_token),
            )
            .layer(from_fn_with_state(state.clone(), require_auth))
            .with_state(state.clone());
        (app, state)
    }

    fn session_for(user_id: uuid::Uuid) -> String {
        encode_jwt(user_id, "alice@example.com", "Alice", TEST_SECRET, 900).unwrap()
    }

    /// A purge removes the revoked record and leaves the working one alone.
    /// This is the property that makes the endpoint safe to expose: it is a
    /// janitor, never a kill switch.
    #[tokio::test]
    async fn a_purge_removes_revoked_records_and_keeps_active_ones() {
        let (app, state) = test_mcp_tokens_app(Some(test_auth_config())).await;
        let user = uuid::Uuid::new_v4();
        let token = session_for(user);
        let store = state.orchestrator.neo4j();
        let later = Utc::now() + chrono::Duration::days(30);

        store
            .create_mcp_token(user, "jti-dead", "revoked one", "mcp:read", later)
            .await
            .unwrap();
        store
            .create_mcp_token(user, "jti-live", "working one", "mcp:read", later)
            .await
            .unwrap();
        assert!(store.revoke_mcp_token(user, "jti-dead").await.unwrap());

        let resp = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method("DELETE")
                    .uri("/auth/mcp-tokens")
                    .header("authorization", format!("Bearer {token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["purged"], 1, "exactly the revoked record goes");

        let left = store.list_mcp_tokens(user).await.unwrap();
        assert_eq!(left.len(), 1);
        assert_eq!(left[0].jti, "jti-live", "the working token must survive");
        assert!(
            store.is_mcp_token_active("jti-live").await.unwrap(),
            "purging must not disable a token that still works"
        );
    }

    /// THE safety property. Revocation stops a token; a purge erases its
    /// record. If `is_mcp_token_active` answered `true` for an unknown `jti`,
    /// purging would RESURRECT every revoked token — the endpoint would be a
    /// privilege-escalation primitive. It answers `false`, and this test is
    /// what keeps that true.
    #[tokio::test]
    async fn a_purged_record_leaves_its_token_rejected_not_resurrected() {
        let (_app, state) = test_mcp_tokens_app(Some(test_auth_config())).await;
        let user = uuid::Uuid::new_v4();
        let store = state.orchestrator.neo4j();

        store
            .create_mcp_token(
                user,
                "jti-gone",
                "revoked then purged",
                "mcp:read",
                Utc::now() + chrono::Duration::days(30),
            )
            .await
            .unwrap();
        store.revoke_mcp_token(user, "jti-gone").await.unwrap();
        assert!(!store.is_mcp_token_active("jti-gone").await.unwrap());

        assert_eq!(store.purge_mcp_tokens(user).await.unwrap(), 1);
        assert!(
            store.list_mcp_tokens(user).await.unwrap().is_empty(),
            "the record is really gone"
        );
        assert!(
            !store.is_mcp_token_active("jti-gone").await.unwrap(),
            "an unknown jti must stay rejected — this is the fail-closed arm"
        );
    }

    /// An expired-but-never-revoked record is dead weight too, and goes.
    #[tokio::test]
    async fn a_purge_also_removes_expired_records_that_were_never_revoked() {
        let (_app, state) = test_mcp_tokens_app(Some(test_auth_config())).await;
        let user = uuid::Uuid::new_v4();
        let store = state.orchestrator.neo4j();

        store
            .create_mcp_token(
                user,
                "jti-expired",
                "lapsed",
                "mcp:read",
                Utc::now() - chrono::Duration::days(1),
            )
            .await
            .unwrap();
        assert!(!store.is_mcp_token_active("jti-expired").await.unwrap());

        assert_eq!(store.purge_mcp_tokens(user).await.unwrap(), 1);
        assert!(store.list_mcp_tokens(user).await.unwrap().is_empty());
    }

    /// One user cannot purge another user's records, even dead ones.
    #[tokio::test]
    async fn a_purge_never_touches_another_users_records() {
        let (app, state) = test_mcp_tokens_app(Some(test_auth_config())).await;
        let mine = uuid::Uuid::new_v4();
        let theirs = uuid::Uuid::new_v4();
        let store = state.orchestrator.neo4j();
        let later = Utc::now() + chrono::Duration::days(30);

        store
            .create_mcp_token(theirs, "jti-theirs", "not mine", "mcp:read", later)
            .await
            .unwrap();
        store.revoke_mcp_token(theirs, "jti-theirs").await.unwrap();

        let resp = app
            .oneshot(
                HttpRequest::builder()
                    .method("DELETE")
                    .uri("/auth/mcp-tokens")
                    .header("authorization", format!("Bearer {}", session_for(mine)))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["purged"], 0, "nothing of mine to purge");
        assert_eq!(
            store.list_mcp_tokens(theirs).await.unwrap().len(),
            1,
            "the other user's record is untouched"
        );
    }

    /// Purging an empty inventory is a no-op, not an error.
    #[tokio::test]
    async fn a_purge_with_nothing_to_do_returns_zero() {
        let (_app, state) = test_mcp_tokens_app(Some(test_auth_config())).await;
        let user = uuid::Uuid::new_v4();
        assert_eq!(
            state
                .orchestrator
                .neo4j()
                .purge_mcp_tokens(user)
                .await
                .unwrap(),
            0
        );
    }

    /// The route is behind `require_auth`: no token, no purge.
    #[tokio::test]
    async fn a_purge_without_a_token_is_rejected() {
        let (app, _state) = test_mcp_tokens_app(Some(test_auth_config())).await;
        let resp = app
            .oneshot(
                HttpRequest::builder()
                    .method("DELETE")
                    .uri("/auth/mcp-tokens")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    /// Revoking ONE token must keep its record — otherwise the inventory
    /// would silently lose the audit trail and `purge` would have no reason
    /// to exist. Pins the division of labour between the two endpoints.
    #[tokio::test]
    async fn revoking_one_token_keeps_its_record_for_the_inventory() {
        let (app, state) = test_mcp_tokens_app(Some(test_auth_config())).await;
        let user = uuid::Uuid::new_v4();
        let store = state.orchestrator.neo4j();

        store
            .create_mcp_token(
                user,
                "jti-audit",
                "kept for audit",
                "mcp:read",
                Utc::now() + chrono::Duration::days(30),
            )
            .await
            .unwrap();

        let resp = app
            .oneshot(
                HttpRequest::builder()
                    .method("DELETE")
                    .uri("/auth/mcp-tokens/jti-audit")
                    .header("authorization", format!("Bearer {}", session_for(user)))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);

        let inventory = store.list_mcp_tokens(user).await.unwrap();
        assert_eq!(inventory.len(), 1, "revoke keeps the record");
        assert!(inventory[0].revoked, "and marks it revoked");
    }
}
