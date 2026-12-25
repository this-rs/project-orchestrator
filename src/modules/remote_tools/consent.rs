//! A program asks a person for the tools, over OAuth 2.1: an authorization code, with PKCE.
//!
//! Being signed in is not saying yes. Whoever comes can register a program, under any name, and have somebody who is
//! signed in open its page: the code is given by the button of that page, and by nothing else.
//!
//! Nothing is kept of a program. What it said of itself is its `client_id`, signed with the secret of the tokens.

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use axum::extract::{Query, RawQuery, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Redirect, Response};
use axum::{Form, Json};
use chrono::Utc;
use jsonwebtoken::{DecodingKey, EncodingKey, Header, Validation};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use url::Url;
use uuid::Uuid;

use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::{encode_mcp_token, SCOPES, SCOPE_ALL, SCOPE_READ, SCOPE_WRITE};
use crate::auth::jwt_crypto;
use crate::auth::native_login::s256_challenge;
use crate::auth::session::{self, Person};
use crate::modules::code::Server;
use crate::modules::Result;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::AuthConfig;

const DAY: i64 = 86_400;
/// A program asks again after that; whoever is still signed in answers with one button.
const A_TOKEN_LASTS: i64 = 30 * DAY;
const A_REGISTRATION_LASTS: i64 = 3650 * DAY;
/// The page stays good while somebody reads it.
const A_PAGE_LASTS: i64 = 300;
const A_CODE_LASTS: Duration = Duration::from_secs(120);

/// Where this server is, for whoever is elsewhere.
fn place(state: &OrchestratorState) -> String {
    let auth = state.auth_config.as_ref();
    let said = state.public_url.as_ref();
    // The first servers said it there.
    let said = said.or_else(|| auth?.frontend_url.as_ref());
    let here = || format!("http://localhost:{}", state.server_port);
    let place = said.cloned().unwrap_or_else(here);
    place.trim_end_matches('/').to_string()
}

/// RFC 8414.
pub(super) async fn who_gives(State(state): Server) -> Json<Value> {
    let place = place(&state);
    Json(json!({
        "issuer": place,
        "authorization_endpoint": format!("{place}/oauth/authorize"),
        "token_endpoint": format!("{place}/oauth/token"),
        "registration_endpoint": format!("{place}/oauth/register"),
        "response_types_supported": ["code"],
        "grant_types_supported": ["authorization_code"],
        "code_challenge_methods_supported": ["S256"],
        "token_endpoint_auth_methods_supported": ["none"],
        "scopes_supported": SCOPES,
    }))
}

/// RFC 9728.
pub(super) async fn what_is_given(State(state): Server) -> Json<Value> {
    let place = place(&state);
    Json(json!({
        "resource": format!("{place}/mcp"),
        "authorization_servers": [place],
        "bearer_methods_supported": ["header"],
        "scopes_supported": SCOPES,
    }))
}

/// Tells a program that calls the tools without a token, or with one that opens nothing, where to ask for it: it finds the
/// rest by itself.
pub(crate) async fn says_where_to_ask(
    State(state): Server,
    request: axum::extract::Request,
    next: Next,
) -> Response {
    let of_the_tools = request.uri().path() == "/mcp";
    let mut answer = next.run(request).await;
    if of_the_tools && answer.status() == StatusCode::UNAUTHORIZED {
        let place = place(&state);
        let says =
            format!(r#"Bearer resource_metadata="{place}/.well-known/oauth-protected-resource""#);
        if let Ok(says) = HeaderValue::try_from(says) {
            let headers = answer.headers_mut();
            headers.insert(header::WWW_AUTHENTICATE, says);
        }
    }
    answer
}

/// As OAuth says no.
fn no(status: StatusCode, error: &str, why: &str) -> Response {
    let says = json!({"error": error, "error_description": why});
    (status, Json(says)).into_response()
}

fn not_understood(why: &str) -> Response {
    no(StatusCode::BAD_REQUEST, "invalid_request", why)
}

// ============================================================================
// What this server signs, to recognise it later
// ============================================================================

/// `sub` tells one kind from another: a token of a person is no registration, and a registration no answer.
trait Signed: Serialize + DeserializeOwned {
    const KIND: &'static str;

    fn sign(&self, auth: &AuthConfig) -> anyhow::Result<String> {
        let mut says = serde_json::to_value(self)?;
        says["sub"] = Self::KIND.into();
        let key = EncodingKey::from_secret(auth.jwt_secret.as_bytes())?;
        Ok(jwt_crypto::encode(&Header::default(), &says, &key)?)
    }

    /// `None` when it was signed elsewhere, is too old, or is another kind.
    fn signed_as(token: &str, auth: &AuthConfig) -> Option<Self> {
        let key = DecodingKey::from_secret(auth.jwt_secret.as_bytes()).ok()?;
        let says = jwt_crypto::decode::<Value>(token, &key, &Validation::default());
        let says = says.ok()?.claims;
        (says["sub"] == Self::KIND).then_some(())?;
        serde_json::from_value(says).ok()
    }
}

/// What a program said of itself.
#[derive(Serialize, Deserialize)]
struct Program {
    client_name: String,
    /// Where it waits for the answer: a person is sent nowhere else.
    redirect_uris: Vec<String>,
    iat: i64,
    exp: i64,
}

impl Signed for Program {
    const KIND: &'static str = "oauth-client-registration";
}

impl Program {
    fn waits_at(&self, place: &str) -> bool {
        self.redirect_uris.iter().any(|it| it == place)
    }
}

/// What a person was asked. The page carries it: the answer is good for this program, this person and nothing else.
#[derive(Serialize, Deserialize)]
struct Asked {
    who: Uuid,
    email: String,
    name: String,
    client_id: String,
    redirect_uri: String,
    code_challenge: String,
    scope: String,
    /// The program's own, given back to it as it was.
    state: String,
    iat: i64,
    exp: i64,
}

impl Signed for Asked {
    const KIND: &'static str = "oauth-consent";
}

// ============================================================================
// A program says who it is
// ============================================================================

#[derive(Deserialize)]
pub(super) struct Registration {
    client_name: Option<String>,
    #[serde(default)]
    redirect_uris: Vec<String>,
}

/// HTTPS, or this machine for a program that runs on it. An address with a name before its host is refused: in
/// `http://127.0.0.1:80@evil`, the browser goes to `evil`.
fn can_wait_at(place: &str) -> bool {
    let Ok(url) = Url::parse(place) else {
        return false;
    };
    let named = !url.username().is_empty() || url.password().is_some();
    let here = matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"));
    let safe = match url.scheme() {
        "https" => url.host_str().is_some(),
        "http" => here,
        _ => false,
    };
    safe && !named
}

/// RFC 7591. Whoever comes can: it gives nothing by itself.
pub(super) async fn register(
    State(state): Server,
    Json(says): Json<Registration>,
) -> Result<Response> {
    let auth = session::settings(&state)?;
    let wrong = |error, why: &str| Ok(no(StatusCode::BAD_REQUEST, error, why));
    if says.redirect_uris.is_empty() {
        return wrong("invalid_client_metadata", "redirect_uris is required");
    }
    if let Some(bad) = says.redirect_uris.iter().find(|it| !can_wait_at(it)) {
        let why = format!("redirect_uri not allowed: {bad}");
        return wrong("invalid_redirect_uri", &why);
    }
    let name = says.client_name.unwrap_or_default();
    let name = Some(name.trim()).filter(|it| !it.is_empty());
    let now = Utc::now().timestamp();
    let program = Program {
        client_name: name.unwrap_or("Unnamed client").to_string(),
        redirect_uris: says.redirect_uris,
        iat: now,
        exp: now + A_REGISTRATION_LASTS,
    };
    tracing::info!(program = %program.client_name, at = ?program.redirect_uris, "a program registered");
    let answer = json!({
        "client_id": program.sign(auth)?,
        "client_name": program.client_name,
        "redirect_uris": program.redirect_uris,
        "token_endpoint_auth_method": "none",
        "grant_types": ["authorization_code"],
        "response_types": ["code"],
        "client_id_issued_at": now,
    });
    Ok((StatusCode::CREATED, Json(answer)).into_response())
}

// ============================================================================
// A person is asked
// ============================================================================

#[derive(Deserialize)]
pub(super) struct Request {
    response_type: Option<String>,
    client_id: Option<String>,
    redirect_uri: Option<String>,
    state: Option<String>,
    code_challenge: Option<String>,
    code_challenge_method: Option<String>,
    scope: Option<String>,
}

/// What it asked for, among what there is; everything when it asked for nothing that there is.
fn scope_of(asked: Option<&str>) -> &'static str {
    let words = asked.unwrap_or_default().split_whitespace();
    let asks = |scope: &str| words.clone().any(|word| word == scope);
    match asks(SCOPE_READ) && !asks(SCOPE_WRITE) {
        true => SCOPE_READ,
        false => SCOPE_ALL,
    }
}

/// Back to the program, with what is said to it.
fn back_to(place: &str, said: &[(&str, &str)], state: &str) -> Response {
    let Ok(mut url) = Url::parse(place) else {
        return not_understood("redirect_uri is no address");
    };
    let mut query = url.query_pairs_mut();
    query.extend_pairs(said);
    if !state.is_empty() {
        query.append_pair("state", state);
    }
    drop(query);
    Redirect::to(url.as_str()).into_response()
}

/// The page that asks a person. It gives nothing by itself: see [`answered`].
pub(super) async fn ask(
    State(state): Server,
    RawQuery(whole): RawQuery,
    Query(asked): Query<Request>,
    headers: HeaderMap,
) -> Result<Response> {
    let auth = session::settings(&state)?;
    // Nobody is sent to an address before it is known to be that of the program.
    let Some(client_id) = asked.client_id else {
        return Ok(not_understood("client_id is required"));
    };
    let Some(program) = Program::signed_as(&client_id, auth) else {
        let status = StatusCode::BAD_REQUEST;
        return Ok(no(status, "invalid_client", "unknown client_id"));
    };
    let Some(place_of_it) = asked.redirect_uri else {
        return Ok(not_understood("redirect_uri is required"));
    };
    if !program.waits_at(&place_of_it) {
        let why = "redirect_uri not registered for this client";
        return Ok(not_understood(why));
    }

    let its_state = asked.state.unwrap_or_default();
    let no = |error: &str, why: &str| {
        let said = [("error", error), ("error_description", why)];
        Ok(back_to(&place_of_it, &said, &its_state))
    };
    if asked.response_type.as_deref() != Some("code") {
        let why = "only response_type=code is supported";
        return no("unsupported_response_type", why);
    }
    let challenge = asked.code_challenge.filter(|it| !it.is_empty());
    let Some(code_challenge) = challenge else {
        return no("invalid_request", "PKCE code_challenge is required");
    };
    if asked.code_challenge_method.as_deref() != Some("S256") {
        return no("invalid_request", "code_challenge_method must be S256");
    }

    let Some(who) = signed_in(&state, auth, &headers).await? else {
        // They sign in, and come back here.
        let place = place(&state);
        let here = format!("{place}/oauth/authorize?{}", whole.unwrap_or_default());
        let sign_in = Url::parse_with_params(&format!("{place}/login"), [("next", here)]);
        let sign_in = sign_in.map_err(anyhow::Error::from)?;
        return Ok(Redirect::to(sign_in.as_str()).into_response());
    };
    let now = Utc::now().timestamp();
    let scope = scope_of(asked.scope.as_deref());
    let question = Asked {
        who: who.id,
        email: who.email,
        name: who.name,
        client_id,
        redirect_uri: place_of_it,
        code_challenge,
        scope: scope.to_string(),
        state: its_state,
        iat: now,
        exp: now + A_PAGE_LASTS,
    };
    page(&program, &question, auth)
}

/// Whoever holds the cookie of the screens. One that opens nothing any more is as good as none: they sign in again.
async fn signed_in(
    state: &OrchestratorState,
    auth: &AuthConfig,
    headers: &HeaderMap,
) -> Result<Option<Person>> {
    match session::holder(state.orchestrator.neo4j(), auth, headers).await {
        Err(e @ AppError::Internal(_)) => Err(e),
        held => Ok(held.ok().flatten()),
    }
}

/// It loads nothing, runs nothing, and no other page can show it in a frame, under a button of its own.
fn page(program: &Program, asked: &Asked, auth: &AuthConfig) -> Result<Response> {
    let token = asked.sign(auth)?;
    // Where the browser goes, and not a word of the program: anybody can register a name.
    let place = Url::parse(&asked.redirect_uri).map_err(anyhow::Error::from)?;
    let can = match asked.scope == SCOPE_READ {
        true => "read",
        false => "read and modify",
    };
    let body = format!(
        r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Authorize access — Project Orchestrator</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:32rem;margin:3rem auto;padding:0 1rem;line-height:1.5}}
code{{word-break:break-all}} .warn{{border-left:3px solid #b45309;padding-left:.75rem}}
button{{font:inherit;padding:.5rem 1rem;margin-right:.5rem}}
</style></head><body>
<h1>Authorize access?</h1>
<p><strong>{program}</strong> is asking for access to Project Orchestrator as <strong>{email}</strong>.</p>
<p>The authorization will be sent to <code>{place}</code>.</p>
<p class="warn">If you approve, this application receives a token valid for 30 days that can
{can} everything your account can reach through the MCP tools. Anyone can register
an application under any name: approve only if you started this connection yourself.</p>
<form method="post" action="/oauth/authorize">
<input type="hidden" name="consent_token" value="{token}">
<button type="submit" name="decision" value="deny">Deny</button>
<button type="submit" name="decision" value="approve">Authorize</button>
</form></body></html>"#,
        program = escaped(&program.client_name),
        email = escaped(&asked.email),
        place = escaped(&place.origin().ascii_serialization()),
        token = escaped(&token),
    );
    let policy =
        "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'";
    let headers = [
        (header::CONTENT_TYPE, "text/html; charset=utf-8"),
        (header::CACHE_CONTROL, "no-store"),
        (header::X_FRAME_OPTIONS, "DENY"),
        (header::CONTENT_SECURITY_POLICY, policy),
        (header::REFERRER_POLICY, "no-referrer"),
    ];
    Ok((headers, body).into_response())
}

/// For a text or an attribute of the page.
fn escaped(text: &str) -> String {
    let safe = |c: char| match c {
        '&' => "&amp;".to_string(),
        '<' => "&lt;".to_string(),
        '>' => "&gt;".to_string(),
        '"' => "&quot;".to_string(),
        '\'' => "&#39;".to_string(),
        _ => c.to_string(),
    };
    text.chars().map(safe).collect()
}

// ============================================================================
// They answer
// ============================================================================

#[derive(Deserialize)]
pub(super) struct Answered {
    consent_token: Option<String>,
    decision: Option<String>,
}

/// The button of the page. The browser has to hold the session of whoever was asked: another site can neither read what
/// the page carries, nor send the cookie.
pub(super) async fn answered(
    State(state): Server,
    headers: HeaderMap,
    Form(says): Form<Answered>,
) -> Result<Response> {
    let auth = session::settings(&state)?;
    let asked = says.consent_token.as_deref();
    let Some(asked) = asked.and_then(|token| Asked::signed_as(token, auth)) else {
        let why = "missing, invalid or expired consent — reload the authorization page";
        return Ok(not_understood(why));
    };
    let Some(program) = Program::signed_as(&asked.client_id, auth) else {
        let status = StatusCode::BAD_REQUEST;
        return Ok(no(status, "invalid_client", "unknown client_id"));
    };
    let who = signed_in(&state, auth, &headers).await?;
    if who.map(|who| who.id) != Some(asked.who) {
        let why = "no active session for the user who was asked to consent";
        return Ok(no(StatusCode::FORBIDDEN, "access_denied", why));
    }
    let (place, its_state) = (asked.redirect_uri.clone(), asked.state.clone());
    let yes = says.decision.as_deref() == Some("approve");
    tracing::info!(who = %asked.email, program = %program.client_name, yes, "a person answered a program");
    if !yes {
        let said = [
            ("error", "access_denied"),
            ("error_description", "the user denied the request"),
        ];
        return Ok(back_to(&place, &said, &its_state));
    }
    let code = codes::keep(asked);
    Ok(back_to(&place, &[("code", &code)], &its_state))
}

/// What a program holds between the answer and its token.
mod codes {
    use super::*;

    static KEPT: LazyLock<Mutex<HashMap<String, (Asked, Instant)>>> = LazyLock::new(Mutex::default);

    pub(super) fn keep(asked: Asked) -> String {
        let code = Uuid::new_v4().to_string();
        let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
        kept.retain(|_, (_, since)| since.elapsed() < A_CODE_LASTS);
        kept.insert(code.clone(), (asked, Instant::now()));
        code
    }

    /// Good once, whatever comes of it.
    pub(super) fn take(code: &str) -> Option<Asked> {
        let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
        let (asked, since) = kept.remove(code)?;
        (since.elapsed() < A_CODE_LASTS).then_some(asked)
    }
}

// ============================================================================
// The token
// ============================================================================

#[derive(Deserialize)]
pub(super) struct Exchange {
    grant_type: Option<String>,
    code: Option<String>,
    redirect_uri: Option<String>,
    client_id: Option<String>,
    code_verifier: Option<String>,
}

/// One of those that a person gives to the tools (`/auth/mcp-tokens`): it is seen there, and ended there.
pub(super) async fn give(State(state): Server, Form(says): Form<Exchange>) -> Result<Response> {
    let auth = session::settings(&state)?;
    let wrong = |error, why: &str| Ok(no(StatusCode::BAD_REQUEST, error, why));
    if says.grant_type.as_deref() != Some("authorization_code") {
        let why = "only authorization_code is supported";
        return wrong("unsupported_grant_type", why);
    }
    let (Some(code), Some(verifier)) = (says.code, says.code_verifier) else {
        return wrong("invalid_request", "code and code_verifier are required");
    };
    let Some(asked) = codes::take(&code) else {
        return wrong("invalid_grant", "unknown, expired or already-used code");
    };
    let mismatch = if says.client_id.as_ref() != Some(&asked.client_id) {
        Some("client_id mismatch")
    } else if says.redirect_uri.as_ref() != Some(&asked.redirect_uri) {
        Some("redirect_uri mismatch")
    } else if s256_challenge(&verifier) != asked.code_challenge {
        Some("PKCE verification failed")
    } else {
        None
    };
    if let Some(why) = mismatch {
        tracing::warn!(who = %asked.email, "a program was refused its token: {why}");
        return wrong("invalid_grant", why);
    }
    let program = Program::signed_as(&asked.client_id, auth);
    let program = program.map_or_else(|| "OAuth client".to_string(), |it| it.client_name);
    let (secret, lasts) = (&auth.jwt_secret, A_TOKEN_LASTS as u64);
    let (token, jti) = encode_mcp_token(
        asked.who,
        &asked.email,
        &asked.name,
        &asked.scope,
        secret,
        lasts,
    )?;
    let until = Utc::now() + chrono::Duration::seconds(A_TOKEN_LASTS);
    let (store, label) = (state.orchestrator.neo4j(), format!("OAuth: {program}"));
    store
        .create_mcp_token(asked.who, &jti, &label, &asked.scope, until)
        .await?;
    tracing::info!(who = %asked.email, program, jti, "a program was given a token");
    let says = json!({
        "access_token": token, "token_type": "Bearer", "expires_in": A_TOKEN_LASTS, "scope": asked.scope,
    });
    // RFC 6749: a token is not for the caches.
    Ok(([(header::CACHE_CONTROL, "no-store")], Json(says)).into_response())
}
