//! Signing in and out. What stands for whoever signed in is a short token, and the cookie that renews it
//! ([`crate::auth::session`]).
//!
//! - `GET   /auth/providers`: how one signs in here
//! - `POST  /auth/login`, `/auth/register`: with an address and a password
//! - `GET   /auth/oidc`, `POST /auth/oidc/callback`: with an account elsewhere. `/auth/google` and its `callback` are the
//!   names that they had first
//! - `POST  /auth/oidc/native/begin`, `/complete`: the same, from the desktop application
//! - `POST  /auth/refresh`, `/auth/logout`, `/auth/ws-ticket`
//!
//! Nobody has signed in yet, so that nothing here asks who calls. What is refused does not say who has an account.

use std::sync::LazyLock;

use axum::extract::{Query, State};
use axum::http::header::{AUTHORIZATION, SET_COOKIE};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use chrono::Utc;
use po_contract::accounts::{Credentials, Renewed, SignInWay, SignInWays, SignedIn, SocketTicket};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::Semaphore;
use uuid::Uuid;

use super::accounts::account;
use super::code::{Answer, Server};
use super::{Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::{decode_jwt, Claims};
use crate::auth::middleware::{enforce_token_policy, WS_TICKET_PATH};
use crate::auth::native_login::{NativeLoginError, NativeRedirect, NativeTransport};
use crate::auth::oidc::{OidcClient, OidcUserInfo, Refused};
use crate::auth::session::{self, Person};
use crate::auth::{native_login, refresh};
use crate::neo4j::models::{AuthProvider, UserNode};
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::AuthConfig;

pub(super) fn open_domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "sign_in",
        entities: bounded_public_routes(state),
    }
}

fn bounded_public_routes(state: &OrchestratorState) -> Vec<Entity> {
    let ways = Router::new()
        .route("/auth/providers", get(ways))
        .route("/auth/login", post(log_in))
        .route("/auth/register", post(register))
        .route("/auth/oidc", get(elsewhere))
        .route("/auth/oidc/callback", post(come_back))
        .route("/auth/google", get(elsewhere))
        .route("/auth/google/callback", post(come_back))
        .route("/auth/oidc/native/begin", post(native_begin))
        .route("/auth/oidc/native/complete", post(native_complete))
        .with_state(state.clone());
    let session = Router::new()
        .route("/auth/refresh", post(renew))
        .route("/auth/logout", post(log_out))
        .route("/auth/ws-ticket", post(ticket))
        .with_state(state.clone());
    vec![
        Entity::new("sign_in", "sign_ins", ways),
        Entity::new("login_session", "login_sessions", session),
    ]
}

/// How one signs in here: what the first screen shows. It names nobody.
async fn ways(State(state): Server) -> Json<SignInWays> {
    let Some(auth) = state.auth_config.as_ref() else {
        // One person uses it, who decides for everybody.
        return Json(SignInWays {
            auth_required: false,
            providers: Vec::new(),
            allow_registration: false,
            has_deciding_account: true,
        });
    };
    let mut ways = Vec::new();
    if auth.has_password_auth() {
        ways.push(SignInWay::Password {
            id: "password".into(),
            name: "Email & Password".into(),
        });
    }
    if let Some(oidc) = auth.effective_oidc() {
        // Without a scheme of its own to come back on, the desktop application needs the HTTP server.
        let native = NativeRedirect::parse(native_login::native_redirect_of(&oidc)).ok();
        ways.push(SignInWay::Oidc {
            id: "oidc".into(),
            native: native.is_some(),
            needs_http: native.is_none(),
            native_scheme: native.map(|native| native.scheme()),
            name: oidc.provider_name,
        });
    }
    Json(SignInWays {
        auth_required: true,
        providers: ways,
        allow_registration: auth.allow_registration,
        has_deciding_account: auth.deciding_email().is_some(),
    })
}

/// Who they are, the token, and the cookie that renews it.
async fn let_in(
    state: &OrchestratorState,
    auth: &AuthConfig,
    who: Person,
    picture_url: Option<String>,
) -> Result<Response> {
    let token = who.token(auth)?;
    let cookie = session::cookie_of(state, auth, who.id).await?;
    let user = account(who, picture_url, Some(auth));
    let says = SignedIn { token, user };
    Ok(([(SET_COOKIE, cookie)], Json(says)).into_response())
}

// ============================================================================
// With a password
// ============================================================================

/// The refusal is the same whatever is wrong, and takes as long.
async fn log_in(State(state): Server, Json(asked): Json<Credentials>) -> Result<Response> {
    let auth = session::settings(&state)?;
    if !auth.has_password_auth() {
        let why = "Password authentication is not configured";
        return Err(AppError::Forbidden(why.to_string()));
    }
    let known = password_account(&state, auth, &asked.email).await?;
    let (who, hash) = known.unzip();
    let right = compare(asked.password, hash).await?;
    let who = who.filter(|_| right);
    let who = who.ok_or_else(|| AppError::Unauthorized("Invalid email or password".to_string()))?;
    session::allowed(auth, &who.email)?;
    let_in(&state, auth, who, None).await
}

/// Who signs in with a password under this address, and its hash.
async fn password_account(
    state: &OrchestratorState,
    auth: &AuthConfig,
    email: &str,
) -> Result<Option<(Person, String)>> {
    let (typed, email) = (email.trim(), crate::normalize_email(email));
    let root = auth.root_account.as_ref();
    if let Some(root) = root.filter(|root| crate::normalize_email(&root.email) == email) {
        return Ok(Some((Person::from(root), root.password_hash.clone())));
    }
    // The account that `auth.root_email` names decides for everybody, and signs in elsewhere: somebody who registered
    // under its address would decide in its place.
    if auth.is_named_by_root_email(&email) {
        return Ok(None);
    }
    let store = state.orchestrator.neo4j();
    // The first accounts were kept as they were typed.
    for address in [typed, &email] {
        let user = store
            .get_user_by_email_and_provider(address, "password")
            .await?;
        let hash = user.as_ref().and_then(|user| user.password_hash.clone());
        if let (Some(user), Some(hash)) = (user, hash) {
            return Ok(Some((Person::from(&user), hash)));
        }
    }
    Ok(None)
}

#[derive(Deserialize)]
struct Registration {
    email: String,
    password: String,
    name: String,
}

async fn register(State(state): Server, Json(asked): Json<Registration>) -> Result<Response> {
    let auth = session::settings(&state)?;
    if !auth.allow_registration {
        return Err(AppError::Forbidden("Registration is disabled".to_string()));
    }
    let (email, name) = (crate::normalize_email(&asked.email), asked.name.trim());
    let domain = email.split_once('@').map(|(_, domain)| domain);
    let wrong = if name.is_empty() {
        Some("Name is required")
    } else if !domain.is_some_and(|domain| domain.contains('.')) {
        Some("Invalid email format")
    } else if asked.password.len() < 8 {
        Some("Password must be at least 8 characters")
    } else {
        None
    };
    if let Some(wrong) = wrong {
        return Err(AppError::BadRequest(wrong.to_string()));
    }
    session::allowed(auth, &email)?;
    // Known by its address, wherever it signs in: whoever registered it would decide for everybody.
    if auth.is_deciding_account(Uuid::nil(), &email) {
        return Err(AppError::Conflict(
            "This address belongs to the account that decides for everyone on this server: it signs in with the method \
             configured here, not by registering"
                .to_string(),
        ));
    }
    let taken = || AppError::Conflict("An account with this email already exists".to_string());
    if password_account(&state, auth, &asked.email)
        .await?
        .is_some()
    {
        return Err(taken());
    }
    let hash = hash(asked.password).await?;
    let store = state.orchestrator.neo4j();
    let user = store.create_password_user(&email, name, &hash).await?;
    // Somebody registered it meanwhile: the account is theirs.
    if user.password_hash.as_ref() != Some(&hash) {
        return Err(taken());
    }
    let_in(&state, auth, Person::from(&user), None).await
}

/// How slow it is to try a password, on purpose.
const COST: u32 = 12;

/// Compared with when nobody has the address: an answer that came faster would say so.
static NOBODYS: LazyLock<String> = LazyLock::new(|| {
    let password = Uuid::new_v4().to_string();
    bcrypt::hash(password, COST).unwrap_or_default()
});

async fn compare(password: String, hash: Option<String>) -> Result<bool> {
    slowly(move || {
        let hash = hash.as_ref().unwrap_or(&NOBODYS);
        bcrypt::verify(password, hash).unwrap_or(false)
    })
    .await
}

async fn hash(password: String) -> Result<String> {
    let hash = slowly(move || bcrypt::hash(password, COST)).await?;
    Ok(hash.map_err(anyhow::Error::from)?)
}

/// Off the threads that serve the others, and a few at a time: many who sign in at once wait for each other, not everybody
/// for them.
async fn slowly<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> Result<T> {
    static TURNS: Semaphore = Semaphore::const_new(4);
    let turn = TURNS.acquire().await.map_err(anyhow::Error::from)?;
    let work = move || {
        let _turn = turn;
        work()
    };
    let done = tokio::task::spawn_blocking(work).await;
    Ok(done.map_err(anyhow::Error::from)?)
}

// ============================================================================
// With an account elsewhere
// ============================================================================

impl From<Refused> for AppError {
    fn from(refused: Refused) -> Self {
        tracing::warn!("a sign-in was refused: {}", refused.why());
        let why = refused.to_string();
        match refused {
            Refused::Away { .. } => AppError::BadGateway(why),
            Refused::Code { .. } => AppError::BadRequest(why),
            Refused::Unverified { .. } => AppError::Forbidden(why),
        }
    }
}

/// The screens read this text to know that there is no provider.
fn provider(state: &OrchestratorState) -> Result<&OidcClient> {
    let why = "OIDC authentication is not configured";
    let client = state.oidc_client.as_deref();
    client.ok_or_else(|| AppError::Forbidden(why.to_string()))
}

/// Where the provider sends them back: to the address of this server that they come from, or to the one of the settings.
/// It has to be the same when they leave and when they come back.
fn back(state: &OrchestratorState, client: &OidcClient, origin: Option<&str>) -> Result<String> {
    Ok(match state.validate_origin(origin)? {
        Some(origin) => format!("{origin}/auth/callback"),
        None => client.redirect_uri().to_string(),
    })
}

#[derive(Deserialize)]
struct Leaving {
    origin: Option<String>,
}

/// The cookie of a sign-in that is under way. It holds the verifier of its code, and is the only place where it is: a code
/// that somebody else was given, and that a page makes this browser bring, opens no session here.
const BEGUN: &str = "sign_in";
/// In seconds: as long as one may take at the provider.
const TO_COME_BACK: u64 = 600;

fn begun(state: &OrchestratorState, verifier: &str, lasts: u64) -> [(HeaderName, HeaderValue); 1] {
    let secure = refresh::should_set_secure(state.public_url.as_deref());
    [(SET_COOKIE, refresh::cookie(BEGUN, verifier, lasts, secure))]
}

async fn elsewhere(State(state): Server, Query(asked): Query<Leaving>) -> Result<Response> {
    let client = provider(&state)?;
    let back = back(&state, client, asked.origin.as_deref())?;
    let verifier = native_login::new_code_verifier();
    let challenge = native_login::s256_challenge(&verifier);
    let url = client.sign_in_url(&back, &challenge).await?;
    let begun = begun(&state, &verifier, TO_COME_BACK);
    Ok((begun, Json(json!({"auth_url": url}))).into_response())
}

#[derive(Deserialize)]
struct Returned {
    code: String,
    origin: Option<String>,
}

async fn come_back(
    State(state): Server,
    headers: HeaderMap,
    Json(asked): Json<Returned>,
) -> Result<Response> {
    let auth = session::settings(&state)?;
    let client = provider(&state)?;
    let back = back(&state, client, asked.origin.as_deref())?;
    let why = "This sign-in did not begin in this browser, or began too long ago: sign in again";
    let verifier = refresh::cookie_named(&headers, BEGUN);
    let verifier = verifier.ok_or_else(|| AppError::BadRequest(why.to_string()))?;
    let who = client.who(&asked.code, &back, &verifier).await?;
    let mut answer = known_elsewhere(&state, auth, who).await?;
    let over = begun(&state, "", 0).map(|(_, cookie)| cookie);
    answer.headers_mut().extend(over.map(|it| (SET_COOKIE, it)));
    Ok(answer)
}

/// Their account here is known by their id at the provider. Their address and their name follow what it says.
async fn known_elsewhere(
    state: &OrchestratorState,
    auth: &AuthConfig,
    who: OidcUserInfo,
) -> Result<Response> {
    session::allowed(auth, &who.email)?;
    let now = Utc::now();
    let user = UserNode {
        id: Uuid::new_v4(),
        email: who.email,
        name: who.name,
        picture_url: who.picture,
        auth_provider: AuthProvider::Oidc,
        external_id: Some(who.external_id),
        password_hash: None,
        created_at: now,
        last_login_at: now,
    };
    let user = state.orchestrator.neo4j().upsert_user(&user).await?;
    let_in(state, auth, Person::from(&user), user.picture_url).await
}

// ----------------------------------------------------------------------------
// From the desktop application
// ----------------------------------------------------------------------------

/// The program that called reads the `code`.
impl From<NativeLoginError> for AppError {
    fn from(error: NativeLoginError) -> Self {
        use NativeLoginError as E;
        let status = match &error {
            E::UnknownProfile | E::RefusedRedirect(_) => StatusCode::CONFLICT,
            E::TooManyPending => StatusCode::TOO_MANY_REQUESTS,
            E::ProviderDenied(_) | E::Provider(Refused::Unverified { .. }) => StatusCode::FORBIDDEN,
            E::Provider(_) => StatusCode::BAD_GATEWAY,
            _ => StatusCode::BAD_REQUEST,
        };
        if let E::Provider(refused) = &error {
            tracing::warn!("a sign-in from the desktop was refused: {}", refused.why());
        }
        AppError::refused(status, error.code(), error.to_string())
    }
}

/// Set by the process itself on what enters without the network: no request can carry it.
type InProcess = Option<Extension<NativeTransport>>;

fn native_provider(state: &OrchestratorState, entered: InProcess) -> Result<&OidcClient> {
    let refused = |code, why: &str| AppError::refused(StatusCode::FORBIDDEN, code, why);
    if entered.is_none() {
        let why = "native sign-in is only available on the in-process transport";
        return Err(refused("native_transport_only", why));
    }
    let why = "OIDC authentication is not configured";
    let client = state.oidc_client.as_deref();
    client.ok_or_else(|| refused("oidc_not_configured", why))
}

/// Where to open the browser of the machine. `state` is good once.
async fn native_begin(State(state): Server, entered: InProcess) -> Answer<Value> {
    let client = native_provider(&state, entered)?;
    let (begun, url) = client.native_begin().await?;
    let lasts = begun.expires_in.as_secs();
    Ok(Json(
        json!({"auth_url": url, "state": begun.state, "expires_in": lasts}),
    ))
}

#[derive(Deserialize)]
struct NativeReturn {
    url: String,
}

async fn native_complete(
    State(state): Server,
    entered: InProcess,
    Json(asked): Json<NativeReturn>,
) -> Result<Response> {
    let client = native_provider(&state, entered)?;
    let auth = session::settings(&state)?;
    let who = client.native_complete(&asked.url).await?;
    known_elsewhere(&state, auth, who).await
}

// ============================================================================
// Once in
// ============================================================================

/// Another token, for the cookie, which is good once: another comes with it. The token before can be past its time.
async fn renew(State(state): Server, headers: HeaderMap) -> Result<Response> {
    let auth = session::settings(&state)?;
    let cookie = session::cookie_in(&headers);
    let cookie =
        cookie.ok_or_else(|| AppError::Unauthorized("No refresh token cookie".to_string()))?;
    let store = state.orchestrator.neo4j();
    let who = session::last_holder(store, auth, &cookie).await?;
    let token = who.token(auth)?;
    let cookie = session::cookie_of(&state, auth, who.id).await?;
    Ok(([(SET_COOKIE, cookie)], Json(Renewed { token })).into_response())
}

/// The browser forgets the cookie whatever happens. One that the base could not revoke still opens a session to whoever
/// has a copy: that is an error, and is said.
async fn log_out(State(state): Server, headers: HeaderMap) -> Result<Response> {
    if state.auth_config.is_none() {
        return Ok(StatusCode::NO_CONTENT.into_response());
    }
    let secure = refresh::should_set_secure(state.public_url.as_deref());
    let forgotten = [(SET_COOKIE, refresh::build_clear_cookie(secure))];
    let Some(cookie) = session::cookie_in(&headers) else {
        return Ok((forgotten, StatusCode::NO_CONTENT).into_response());
    };
    let store = state.orchestrator.neo4j();
    Ok(match store.revoke_refresh_token(&cookie).await {
        Ok(_) => (forgotten, StatusCode::NO_CONTENT).into_response(),
        Err(e) => (forgotten, AppError::Internal(e)).into_response(),
    })
}

/// What opens a WebSocket once, within thirty seconds, for a client whose sockets carry no cookie (the web view of macOS)
/// or that is not at the address of the server (the desktop application).
async fn ticket(State(state): Server, headers: HeaderMap) -> Answer<SocketTicket> {
    let claims = match state.auth_config.as_ref() {
        Some(auth) => who_asks(&state, auth, &headers).await?,
        None => Claims::anonymous(),
    };
    let ticket = state.tickets.give(claims);
    Ok(Json(SocketTicket { ticket }))
}

/// By their cookie, else by their token, which answers to the same rules as on any other route.
async fn who_asks(
    state: &OrchestratorState,
    auth: &AuthConfig,
    headers: &HeaderMap,
) -> Result<Claims> {
    let held = session::holder(state.orchestrator.neo4j(), auth, headers).await;
    if let Ok(Some(who)) = &held {
        return Ok(who.claims(auth));
    }
    let sent = headers.get(AUTHORIZATION).and_then(|it| it.to_str().ok());
    let token = sent.and_then(|sent| sent.strip_prefix("Bearer "));
    let claims = token.and_then(|token| decode_jwt(token, &auth.jwt_secret).ok());
    if let Some(claims) = claims {
        enforce_token_policy(state, auth, &claims, WS_TICKET_PATH).await?;
        return Ok(claims);
    }
    // The cookie was refused, or could not be read.
    held?;
    Err(AppError::Unauthorized(
        "No refresh_token cookie or Authorization Bearer — cannot issue WS ticket".to_string(),
    ))
}
