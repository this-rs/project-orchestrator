//! Native OIDC login without any local HTTP listener (PO Desktop, system browser).
//!
//! Flow:
//! 1. The engine opens a *transaction* for a registered native profile: a single-use
//!    `state` and a PKCE `code_verifier`. The verifier never leaves the engine.
//! 2. The shell opens the provider URL ([`OidcClient::native_begin`]) in the system browser.
//! 3. The provider redirects to the registered native redirect URI (a reverse-DNS
//!    custom scheme). The shell hands that full callback URL to the engine.
//! 4. The engine checks the callback against the transaction — state known, not
//!    expired, not already used, exact registered redirect — then exchanges the code
//!    with the verifier (RFC 7636, S256).
//!
//! Nothing in this module binds a socket. A loopback redirect (`http://127.0.0.1:…`)
//! needs a listener, so it is refused as a native profile: it stays on the explicit
//! HTTP web path.

use std::collections::HashMap;
use std::future::Future;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use sha2::{Digest, Sha256};
use thiserror::Error;
use url::Url;

use super::oidc::{OidcClient, OidcUserInfo, Refused};

/// Lifetime of a sign-in transaction, from `begin` to the callback.
pub const TRANSACTION_TTL: Duration = Duration::from_secs(300);
/// Maximum number of transactions waiting for a callback at once.
pub const MAX_PENDING: usize = 64;
/// Id of the single native profile an OIDC client exposes: its own registered redirect.
pub const NATIVE_PROFILE_ID: &str = "oidc";

/// Marker carried by a request that entered through the in-process IPC transport.
///
/// It lives in the request's *extensions*, which an HTTP request cannot carry (unlike a
/// header, which any client can forge). Only the engine's own in-process dispatch may
/// call [`NativeTransport::mark`]; the native sign-in routes refuse every request
/// without it, so they are unreachable from an HTTP listener even when one is on.
#[derive(Debug, Clone, Copy)]
pub struct NativeTransport(());

impl NativeTransport {
    /// Mark a request built by the in-process dispatch.
    pub fn mark(extensions: &mut axum::http::Extensions) {
        extensions.insert(Self(()));
    }

    pub fn is_present(extensions: &axum::http::Extensions) -> bool {
        extensions.get::<Self>().is_some()
    }
}

/// Why a native sign-in was refused. `code()` gives the stable identifier for the IPC.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum NativeLoginError {
    #[error("unknown native profile")]
    UnknownProfile,
    #[error("redirect URI refused: {0}")]
    RefusedRedirect(String),
    #[error("too many sign-ins are waiting for a callback")]
    TooManyPending,
    #[error("callback is malformed")]
    Malformed,
    #[error("no sign-in matches this callback")]
    UnknownTransaction,
    #[error("callback was already used")]
    Replayed,
    #[error("sign-in expired")]
    Expired,
    #[error("callback redirect does not match the registered one")]
    RedirectMismatch,
    /// What the provider said of it comes from the callback: it is not repeated.
    #[error("provider refused the sign-in")]
    ProviderDenied(String),
    #[error("{0}")]
    Provider(#[from] Refused),
}

impl NativeLoginError {
    /// Stable identifier for logs and the IPC contract.
    pub fn code(&self) -> &'static str {
        match self {
            Self::UnknownProfile => "unknown_profile",
            Self::RefusedRedirect(_) => "refused_redirect",
            Self::TooManyPending => "too_many_pending",
            Self::Malformed => "malformed_callback",
            Self::UnknownTransaction => "unknown_transaction",
            Self::Replayed => "replayed",
            Self::Expired => "expired",
            Self::RedirectMismatch => "redirect_mismatch",
            Self::ProviderDenied(_) => "provider_denied",
            Self::Provider(Refused::Away { .. }) => "provider_unreachable",
            Self::Provider(Refused::Code { .. }) => "exchange_failed",
            Self::Provider(Refused::Unverified { .. }) => "email_not_verified",
        }
    }
}

/// A redirect URI registered with the provider for a native client.
///
/// Only custom schemes are accepted (`com.example.app:/oidc/callback`): no `http`/`https`
/// (web or loopback, which need a listener), no host, no query or fragment (the provider
/// appends its own parameters, the registered value must match exactly).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeRedirect(String);

impl NativeRedirect {
    pub fn parse(raw: &str) -> Result<Self, NativeLoginError> {
        let refuse = |why: &str| NativeLoginError::RefusedRedirect(why.to_string());
        let url = Url::parse(raw).map_err(|_| refuse("not an absolute URI"))?;
        let scheme = url.scheme().to_ascii_lowercase();
        if matches!(scheme.as_str(), "http" | "https") {
            return Err(refuse(
                "web and loopback redirects need the explicit HTTP path, not a native profile",
            ));
        }
        if !scheme.contains('.') {
            return Err(refuse(
                "custom scheme must be reverse-DNS, e.g. com.example.app",
            ));
        }
        if url.host_str().is_some() {
            return Err(refuse("custom scheme must not carry a host"));
        }
        if url.query().is_some() || url.fragment().is_some() {
            return Err(refuse(
                "query and fragment are not allowed in the registered URI",
            ));
        }
        Ok(Self(url.to_string()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The custom scheme the desktop must receive for this return (`holdings.ffs…`).
    pub fn scheme(&self) -> String {
        Url::parse(&self.0)
            .map(|u| u.scheme().to_ascii_lowercase())
            .unwrap_or_default()
    }
}

/// A native client profile: a stable id and the redirect URI registered for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeProfile {
    pub id: String,
    pub redirect: NativeRedirect,
}

impl NativeProfile {
    pub fn new(id: &str, redirect_uri: &str) -> Result<Self, NativeLoginError> {
        Ok(Self {
            id: id.to_string(),
            redirect: NativeRedirect::parse(redirect_uri)?,
        })
    }
}

/// What the shell needs to open the browser: the state, the S256 challenge and the
/// redirect URI that must appear unchanged in the authorization URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Begun {
    pub state: String,
    pub code_challenge: String,
    pub redirect_uri: String,
    pub expires_in: Duration,
}

/// The token exchange, abstracted so the core is testable without a network.
pub trait CodeExchange: Sync {
    fn exchange(
        &self,
        code: &str,
        redirect_uri: &str,
        code_verifier: &str,
    ) -> impl Future<Output = Result<OidcUserInfo, Refused>> + Send;
}

impl CodeExchange for OidcClient {
    fn exchange(
        &self,
        code: &str,
        redirect_uri: &str,
        code_verifier: &str,
    ) -> impl Future<Output = Result<OidcUserInfo, Refused>> + Send {
        self.who(code, redirect_uri, Some(code_verifier))
    }
}

/// Shell-side filter for a URL the OS handed to the desktop (deep link).
///
/// True only for the registered custom `scheme` written as `scheme:/path` (no host).
/// It decides nothing else: the path, the state and the code are validated by the
/// engine's `complete`, which is the only place a return is accepted. The URL is
/// never logged here: it carries the authorization code.
pub fn is_return_candidate(raw: &str, scheme: &str) -> bool {
    let Ok(url) = Url::parse(raw) else {
        return false;
    };
    url.scheme().eq_ignore_ascii_case(scheme) && url.host_str().is_none()
}

/// The redirect URI an OIDC client offers for the native flow: the dedicated
/// `native_redirect_uri` when configured, else the web `redirect_uri` (so a deployment
/// that registered only a custom scheme still works). It may still be refused by
/// [`NativeRedirect::parse`], which leaves the client on the HTTP path.
pub fn native_redirect_of(config: &crate::OidcConfig) -> &str {
    config
        .native_redirect_uri
        .as_deref()
        .unwrap_or(&config.redirect_uri)
}

/// Fresh PKCE code verifier: 43 unreserved characters (RFC 7636 §4.1, 256 random bits).
pub fn new_code_verifier() -> String {
    random_token()
}

/// `BASE64URL(SHA256(code_verifier))`, the S256 code challenge (RFC 7636 §4.2).
pub fn s256_challenge(code_verifier: &str) -> String {
    URL_SAFE_NO_PAD.encode(Sha256::digest(code_verifier.as_bytes()))
}

fn random_token() -> String {
    URL_SAFE_NO_PAD.encode(rand::random::<[u8; 32]>())
}

/// Slot keys are hashes of the state: the raw handle is never kept in the store.
fn slot_key(state: &str) -> String {
    hex::encode(Sha256::digest(state.as_bytes()))
}

/// Callback URL without its query and fragment, the form compared to the registered URI.
fn base_uri(url: &Url) -> String {
    let mut base = url.clone();
    base.set_query(None);
    base.set_fragment(None);
    base.to_string()
}

/// The security-relevant parts of a callback URL, read strictly.
struct ParsedCallback {
    state: String,
    code: Option<String>,
    error: Option<String>,
}

impl ParsedCallback {
    /// Refuses (as `Malformed`): a fragment (the code flow answers in the query), a
    /// security parameter given more than once — names compared case-insensitively
    /// after percent-decoding, so `state`, `State` and `%73tate` all count — an
    /// answer carrying both `code` and `error`, and a missing or empty `state`.
    fn from_url(url: &Url) -> Result<Self, NativeLoginError> {
        const SECURITY: [&str; 5] = ["state", "code", "error", "error_description", "error_uri"];

        if url.fragment().is_some() {
            return Err(NativeLoginError::Malformed);
        }
        let mut seen: HashMap<&'static str, String> = HashMap::new();
        for (name, value) in url.query_pairs() {
            let name = name.to_ascii_lowercase();
            if let Some(known) = SECURITY.iter().find(|k| **k == name) {
                if seen.insert(*known, value.into_owned()).is_some() {
                    return Err(NativeLoginError::Malformed);
                }
            }
        }
        let state = seen
            .remove("state")
            .filter(|s| !s.is_empty())
            .ok_or(NativeLoginError::Malformed)?;
        let code = seen.remove("code");
        let error = seen.remove("error");
        if code.is_some() && error.is_some() {
            return Err(NativeLoginError::Malformed);
        }
        Ok(Self { state, code, error })
    }
}

#[derive(Debug, Clone)]
enum Slot {
    /// Waiting for its callback.
    Pending {
        expires_at: Instant,
        redirect_uri: String,
        code_verifier: String,
    },
    /// Used: any further callback with this state is a replay.
    Spent { until: Instant },
    /// Reached its deadline before a callback: a late callback is reported as expired.
    Expired { until: Instant },
}

/// In-memory store of sign-in transactions for the native profiles.
pub struct NativeLoginStore {
    slots: Mutex<HashMap<String, Slot>>,
    profiles: Vec<NativeProfile>,
    ttl: Duration,
    max_pending: usize,
}

impl NativeLoginStore {
    pub fn new(profiles: Vec<NativeProfile>) -> Self {
        Self::with_limits(profiles, TRANSACTION_TTL, MAX_PENDING)
    }

    pub fn with_limits(profiles: Vec<NativeProfile>, ttl: Duration, max_pending: usize) -> Self {
        Self {
            slots: Mutex::new(HashMap::new()),
            profiles,
            ttl,
            max_pending,
        }
    }

    /// Store for one OIDC client: a native profile exists only when its registered
    /// `redirect_uri` is an acceptable custom-scheme URI; otherwise the store is empty
    /// and the client stays on the HTTP path.
    pub fn for_redirect(redirect_uri: &str) -> Self {
        let profiles = NativeProfile::new(NATIVE_PROFILE_ID, redirect_uri)
            .map(|p| vec![p])
            .unwrap_or_default();
        Self::new(profiles)
    }

    /// Whether a native profile is registered.
    pub fn is_enabled(&self) -> bool {
        !self.profiles.is_empty()
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<String, Slot>> {
        // A panic elsewhere must not lock every sign-in out: the map stays consistent
        // because each mutation is a single insert/remove.
        self.slots
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Open a transaction for `profile_id`.
    pub fn begin(&self, profile_id: &str) -> Result<Begun, NativeLoginError> {
        self.begin_at(profile_id, Instant::now())
    }

    pub fn begin_at(&self, profile_id: &str, now: Instant) -> Result<Begun, NativeLoginError> {
        let profile = self
            .profiles
            .iter()
            .find(|p| p.id == profile_id)
            .ok_or(NativeLoginError::UnknownProfile)?;

        let state = random_token();
        let code_verifier = new_code_verifier();
        let code_challenge = s256_challenge(&code_verifier);
        let redirect_uri = profile.redirect.as_str().to_string();

        let mut slots = self.lock();
        self.prune(&mut slots, now);
        let waiting = slots
            .values()
            .filter(|s| matches!(s, Slot::Pending { .. }))
            .count();
        if waiting >= self.max_pending {
            return Err(NativeLoginError::TooManyPending);
        }
        slots.insert(
            slot_key(&state),
            Slot::Pending {
                expires_at: now + self.ttl,
                redirect_uri: redirect_uri.clone(),
                code_verifier,
            },
        );
        Ok(Begun {
            state,
            code_challenge,
            redirect_uri,
            expires_in: self.ttl,
        })
    }

    /// Handle the callback URL the shell received, then exchange the code.
    ///
    /// Every failure after the state is recognised spends the transaction: a callback
    /// is single-use, and a refused one cannot be retried with the same state.
    pub async fn complete<E: CodeExchange>(
        &self,
        received_url: &str,
        exchange: &E,
    ) -> Result<OidcUserInfo, NativeLoginError> {
        self.complete_at(received_url, exchange, Instant::now())
            .await
    }

    pub async fn complete_at<E: CodeExchange>(
        &self,
        received_url: &str,
        exchange: &E,
        now: Instant,
    ) -> Result<OidcUserInfo, NativeLoginError> {
        // Strict parse first. A malformed callback is refused before any transaction is
        // looked up, so a crafted URL cannot be used to spend a pending sign-in.
        let received = Url::parse(received_url).map_err(|_| NativeLoginError::Malformed)?;
        let callback = ParsedCallback::from_url(&received)?;
        let key = slot_key(&callback.state);

        let (redirect_uri, code_verifier) = {
            let mut slots = self.lock();
            self.prune(&mut slots, now);
            let current = slots.get(&key).cloned();
            match current {
                None => return Err(NativeLoginError::UnknownTransaction),
                Some(Slot::Spent { .. }) => return Err(NativeLoginError::Replayed),
                Some(Slot::Expired { .. }) => return Err(NativeLoginError::Expired),
                Some(Slot::Pending {
                    expires_at,
                    redirect_uri,
                    code_verifier,
                }) => {
                    // Spend first: from here on this state can never be used again.
                    slots.insert(
                        key,
                        Slot::Spent {
                            until: expires_at + self.ttl,
                        },
                    );
                    if now >= expires_at {
                        return Err(NativeLoginError::Expired);
                    }
                    if base_uri(&received) != redirect_uri {
                        return Err(NativeLoginError::RedirectMismatch);
                    }
                    (redirect_uri, code_verifier)
                }
            }
        };

        if let Some(error) = callback.error {
            return Err(NativeLoginError::ProviderDenied(error));
        }
        let code = callback
            .code
            .filter(|c| !c.is_empty())
            .ok_or(NativeLoginError::Malformed)?;

        let who = exchange
            .exchange(&code, &redirect_uri, &code_verifier)
            .await?;
        Ok(who)
    }

    /// Turn expired waiting transactions into `Expired` tombstones and drop the old ones.
    fn prune(&self, slots: &mut HashMap<String, Slot>, now: Instant) {
        for slot in slots.values_mut() {
            let lapsed = match slot {
                Slot::Pending { expires_at, .. } if *expires_at <= now => Some(*expires_at),
                _ => None,
            };
            if let Some(expires_at) = lapsed {
                *slot = Slot::Expired {
                    until: expires_at + self.ttl,
                };
            }
        }
        slots.retain(|_, s| match s {
            Slot::Spent { until } | Slot::Expired { until } => *until > now,
            Slot::Pending { .. } => true,
        });
    }

    /// Number of transactions currently waiting for a callback (for diagnostics).
    pub fn pending_count(&self) -> usize {
        self.lock()
            .values()
            .filter(|s| matches!(s, Slot::Pending { .. }))
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const REDIRECT: &str = "com.obrain.po:/oidc/callback";

    /// Records what the engine sent to the token endpoint and returns a fixed user.
    struct FakeExchange {
        calls: AtomicUsize,
        seen_verifier: Mutex<Option<String>>,
        seen_redirect: Mutex<Option<String>>,
        fail: bool,
    }

    impl FakeExchange {
        fn ok() -> Self {
            Self::new(false)
        }
        fn failing() -> Self {
            Self::new(true)
        }
        fn new(fail: bool) -> Self {
            Self {
                calls: AtomicUsize::new(0),
                seen_verifier: Mutex::new(None),
                seen_redirect: Mutex::new(None),
                fail,
            }
        }
        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl CodeExchange for FakeExchange {
        fn exchange(
            &self,
            code: &str,
            redirect_uri: &str,
            code_verifier: &str,
        ) -> impl Future<Output = Result<OidcUserInfo, Refused>> + Send {
            self.calls.fetch_add(1, Ordering::SeqCst);
            *self.seen_verifier.lock().unwrap() = Some(code_verifier.to_string());
            *self.seen_redirect.lock().unwrap() = Some(redirect_uri.to_string());
            let fail = self.fail;
            let code = code.to_string();
            async move {
                if fail {
                    let why = format!("token endpoint 400 for code {code}");
                    return Err(Refused::Code { why });
                }
                Ok(OidcUserInfo {
                    external_id: format!("sub-{code}"),
                    email: "user@example.com".to_string(),
                    name: "User".to_string(),
                    picture: None,
                })
            }
        }
    }

    fn store() -> NativeLoginStore {
        NativeLoginStore::new(vec![NativeProfile::new("desktop", REDIRECT).unwrap()])
    }

    fn callback(state: &str, extra: &str) -> String {
        format!("{REDIRECT}?state={state}{extra}")
    }

    #[test]
    fn s256_matches_the_rfc_7636_test_vector() {
        // RFC 7636 Appendix B.
        assert_eq!(
            s256_challenge("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"),
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
        );
    }

    #[test]
    fn verifier_and_state_are_fresh_and_unreserved() {
        let a = new_code_verifier();
        let b = new_code_verifier();
        assert_eq!(a.len(), 43, "RFC 7636 minimum verifier length");
        assert!(a
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'));
        assert_ne!(a, b);
        let s1 = random_token();
        let s2 = random_token();
        assert_ne!(s1, s2);
        assert!(s1.len() >= 43);
    }

    #[test]
    fn registered_redirect_accepts_a_reverse_dns_custom_scheme() {
        let r = NativeRedirect::parse(REDIRECT).unwrap();
        assert_eq!(r.as_str(), REDIRECT);
    }

    #[test]
    fn registered_redirect_refuses_web_loopback_and_non_exact_forms() {
        for raw in [
            "http://127.0.0.1:8080/callback",
            "http://localhost/callback",
            "https://ffs.dev/auth/callback",
            "po:/oidc/callback",             // no dot: not reverse-DNS
            "com.obrain.po://host/callback", // carries a host
            "com.obrain.po:/cb?x=1",         // query
            "com.obrain.po:/cb#frag",        // fragment
            "localhost:8080/callback",       // not an absolute URI with a custom scheme
        ] {
            let error = NativeRedirect::parse(raw).unwrap_err();
            assert_eq!(error.code(), "refused_redirect", "{raw}");
        }
    }

    #[tokio::test]
    async fn begin_then_callback_completes_once_with_a_bound_verifier() {
        let store = store();
        let begun = store.begin("desktop").unwrap();
        assert_eq!(begun.redirect_uri, REDIRECT);
        assert_eq!(begun.expires_in, TRANSACTION_TTL);

        let ex = FakeExchange::ok();
        let user = store
            .complete(&callback(&begun.state, "&code=abc"), &ex)
            .await
            .unwrap();
        assert_eq!(user.email, "user@example.com");
        assert_eq!(ex.calls(), 1);

        // PKCE binding: the verifier sent to the token endpoint hashes to the challenge
        // that was put in the authorization URL.
        let verifier = ex.seen_verifier.lock().unwrap().clone().unwrap();
        assert_eq!(s256_challenge(&verifier), begun.code_challenge);
        assert_eq!(ex.seen_redirect.lock().unwrap().as_deref(), Some(REDIRECT));
    }

    #[tokio::test]
    async fn replayed_callback_is_refused_without_a_second_exchange() {
        let store = store();
        let begun = store.begin("desktop").unwrap();
        let url = callback(&begun.state, "&code=abc");
        let ex = FakeExchange::ok();
        store.complete(&url, &ex).await.unwrap();

        let err = store.complete(&url, &ex).await.unwrap_err();
        assert_eq!(err, NativeLoginError::Replayed);
        assert_eq!(err.code(), "replayed");
        assert_eq!(ex.calls(), 1);
    }

    #[tokio::test]
    async fn expired_callback_is_refused_and_stays_expired() {
        let store = NativeLoginStore::with_limits(
            vec![NativeProfile::new("desktop", REDIRECT).unwrap()],
            Duration::from_secs(60),
            8,
        );
        let t0 = Instant::now();
        let begun = store.begin_at("desktop", t0).unwrap();
        let ex = FakeExchange::ok();
        let late = t0 + Duration::from_secs(61);

        let err = store
            .complete_at(&callback(&begun.state, "&code=abc"), &ex, late)
            .await
            .unwrap_err();
        assert_eq!(err, NativeLoginError::Expired);
        assert_eq!(err.code(), "expired");
        // A second late attempt is still reported as expired, not as an unknown state.
        let again = store
            .complete_at(&callback(&begun.state, "&code=abc"), &ex, late)
            .await
            .unwrap_err();
        assert_eq!(again, NativeLoginError::Expired);
        assert_eq!(
            ex.calls(),
            0,
            "an expired callback must never reach the token endpoint"
        );
    }

    #[tokio::test]
    async fn redirect_mismatch_is_refused_and_burns_the_transaction() {
        let store = NativeLoginStore::new(vec![NativeProfile::new("desktop", REDIRECT).unwrap()]);
        let begun = store.begin("desktop").unwrap();
        let ex = FakeExchange::ok();

        let wrong = format!("com.obrain.po:/other?state={}&code=abc", begun.state);
        assert_eq!(
            store.complete(&wrong, &ex).await.unwrap_err(),
            NativeLoginError::RedirectMismatch
        );
        // The right redirect with the same state no longer works: the transaction is spent.
        assert_eq!(
            store
                .complete(&callback(&begun.state, "&code=abc"), &ex)
                .await
                .unwrap_err(),
            NativeLoginError::Replayed
        );
        assert_eq!(ex.calls(), 0);
    }

    #[tokio::test]
    async fn forged_state_is_unknown_and_never_exchanges() {
        let store = store();
        let ex = FakeExchange::ok();
        let err = store
            .complete(&callback("not-a-real-state", "&code=abc"), &ex)
            .await
            .unwrap_err();
        assert_eq!(err, NativeLoginError::UnknownTransaction);
        assert_eq!(ex.calls(), 0);
    }

    #[tokio::test]
    async fn provider_denial_spends_the_transaction_and_skips_the_exchange() {
        let store = store();
        let begun = store.begin("desktop").unwrap();
        let ex = FakeExchange::ok();
        let err = store
            .complete(&callback(&begun.state, "&error=access_denied"), &ex)
            .await
            .unwrap_err();
        assert_eq!(
            err,
            NativeLoginError::ProviderDenied("access_denied".into())
        );
        assert_eq!(err.code(), "provider_denied");
        assert_eq!(ex.calls(), 0);
        assert_eq!(
            store
                .complete(&callback(&begun.state, "&code=abc"), &ex)
                .await
                .unwrap_err(),
            NativeLoginError::Replayed
        );
    }

    #[tokio::test]
    async fn callback_without_code_is_malformed() {
        let store = store();
        let begun = store.begin("desktop").unwrap();
        let ex = FakeExchange::ok();
        assert_eq!(
            store
                .complete(&callback(&begun.state, ""), &ex)
                .await
                .unwrap_err(),
            NativeLoginError::Malformed
        );
        assert_eq!(ex.calls(), 0);
    }

    #[tokio::test]
    async fn duplicated_security_parameters_are_refused_without_spending_the_transaction() {
        let store = store();
        let begun = store.begin("desktop").unwrap();
        let ex = FakeExchange::ok();
        let s = &begun.state;

        for url in [
            // duplicated state, a second value that is not the pending one
            format!("{REDIRECT}?state={s}&state=other&code=abc"),
            format!("{REDIRECT}?state=other&state={s}&code=abc"),
            // case and percent-encoding variants of the same name
            format!("{REDIRECT}?state={s}&State=other&code=abc"),
            format!("{REDIRECT}?state={s}&%73tate=other&code=abc"),
            // duplicated code, error
            format!("{REDIRECT}?state={s}&code=a&code=b"),
            format!("{REDIRECT}?state={s}&error=access_denied&error=x"),
            // an answer cannot be both a code and an error
            format!("{REDIRECT}?state={s}&code=abc&error=access_denied"),
            // empty state
            format!("{REDIRECT}?state=&code=abc"),
        ] {
            assert_eq!(
                store.complete(&url, &ex).await.unwrap_err(),
                NativeLoginError::Malformed,
                "{url}"
            );
        }
        assert_eq!(ex.calls(), 0);

        // None of that spent the transaction: the genuine callback still completes.
        let user = store
            .complete(&callback(s, "&code=abc"), &ex)
            .await
            .unwrap();
        assert_eq!(user.external_id, "sub-abc");
        assert_eq!(ex.calls(), 1);
    }

    #[tokio::test]
    async fn a_fragment_in_the_callback_is_refused_without_spending_the_transaction() {
        let store = store();
        let begun = store.begin("desktop").unwrap();
        let ex = FakeExchange::ok();
        for tail in ["#code=evil", "&code=abc#state=other", "&code=abc#"] {
            let url = format!("{REDIRECT}?state={}{tail}", begun.state);
            assert_eq!(
                store.complete(&url, &ex).await.unwrap_err(),
                NativeLoginError::Malformed,
                "{url}"
            );
        }
        assert_eq!(ex.calls(), 0);
        assert!(store
            .complete(&callback(&begun.state, "&code=abc"), &ex)
            .await
            .is_ok());
    }

    #[tokio::test]
    async fn unrelated_repeated_parameters_do_not_break_a_genuine_callback() {
        let store = store();
        let begun = store.begin("desktop").unwrap();
        let ex = FakeExchange::ok();
        let url = callback(
            &begun.state,
            "&code=abc&iss=https%3A%2F%2Fa&iss=b&scope=x&scope=y",
        );
        assert!(store.complete(&url, &ex).await.is_ok());
    }

    #[test]
    fn the_native_redirect_is_the_dedicated_one_else_the_web_one() {
        let mut config = crate::OidcConfig {
            provider_key: None,
            provider_name: "Okta".into(),
            client_id: "id".into(),
            client_secret: "s".into(),
            redirect_uri: "https://ffs.dev/auth/callback".into(),
            auth_endpoint: None,
            token_endpoint: None,
            userinfo_endpoint: None,
            scopes: "openid".into(),
            discovery_url: None,
            extra_auth_params: Default::default(),
            native_redirect_uri: None,
        };
        // Web only: the web redirect is offered, and refused by the native parser.
        assert_eq!(native_redirect_of(&config), "https://ffs.dev/auth/callback");
        assert!(NativeRedirect::parse(native_redirect_of(&config)).is_err());
        // Dedicated native redirect wins and the web one is untouched.
        config.native_redirect_uri = Some(REDIRECT.into());
        assert_eq!(native_redirect_of(&config), REDIRECT);
        assert_eq!(config.redirect_uri, "https://ffs.dev/auth/callback");
        // A native-only deployment (custom scheme as the only redirect) still works.
        config.native_redirect_uri = None;
        config.redirect_uri = REDIRECT.into();
        assert!(NativeRedirect::parse(native_redirect_of(&config)).is_ok());
    }

    #[tokio::test]
    async fn callback_without_state_is_malformed() {
        let store = store();
        let ex = FakeExchange::ok();
        let err = store
            .complete(&format!("{REDIRECT}?code=abc"), &ex)
            .await
            .unwrap_err();
        assert_eq!(err, NativeLoginError::Malformed);
    }

    #[tokio::test]
    async fn failed_exchange_is_reported_and_never_retried() {
        let store = store();
        let begun = store.begin("desktop").unwrap();
        let failing = FakeExchange::failing();
        let err = store
            .complete(&callback(&begun.state, "&code=abc"), &failing)
            .await
            .unwrap_err();
        assert!(
            matches!(&err, NativeLoginError::Provider(Refused::Code { why }) if why.contains("400"))
        );
        assert_eq!(err.code(), "exchange_failed");

        let ok = FakeExchange::ok();
        assert_eq!(
            store
                .complete(&callback(&begun.state, "&code=abc"), &ok)
                .await
                .unwrap_err(),
            NativeLoginError::Replayed
        );
        assert_eq!(ok.calls(), 0);
    }

    #[test]
    fn unknown_profile_is_refused() {
        assert_eq!(
            store().begin("loopback-web").unwrap_err(),
            NativeLoginError::UnknownProfile
        );
    }

    #[test]
    fn waiting_transactions_are_capped_then_freed_by_expiry() {
        let store = NativeLoginStore::with_limits(
            vec![NativeProfile::new("desktop", REDIRECT).unwrap()],
            Duration::from_secs(60),
            2,
        );
        let t0 = Instant::now();
        store.begin_at("desktop", t0).unwrap();
        store.begin_at("desktop", t0).unwrap();
        assert_eq!(
            store.begin_at("desktop", t0).unwrap_err(),
            NativeLoginError::TooManyPending
        );
        assert_eq!(store.pending_count(), 2);

        // Once the two waiting transactions have expired, there is room again.
        let later = t0 + Duration::from_secs(61);
        assert!(store.begin_at("desktop", later).is_ok());
        assert_eq!(store.pending_count(), 1);
    }

    #[test]
    fn a_store_is_enabled_only_for_a_native_registered_redirect() {
        assert!(
            NativeLoginStore::for_redirect("holdings.ffs.project-orchestrator:/oidc/callback")
                .is_enabled()
        );
        // Web and Desktop-loopback registrations stay on the explicit HTTP path.
        for http in [
            "http://127.0.0.1:8080/auth/oidc/callback",
            "http://localhost:3000/auth/callback",
            "https://ffs.dev/auth/callback",
        ] {
            let store = NativeLoginStore::for_redirect(http);
            assert!(!store.is_enabled(), "{http}");
            assert_eq!(
                store.begin(NATIVE_PROFILE_ID).unwrap_err(),
                NativeLoginError::UnknownProfile
            );
        }
    }

    #[test]
    fn only_the_registered_scheme_without_host_is_a_return_candidate() {
        let scheme = "holdings.ffs.project-orchestrator";
        assert!(is_return_candidate(
            "holdings.ffs.project-orchestrator:/oidc/callback?code=a&state=b",
            scheme
        ));
        // Scheme comparison is case-insensitive, as URL schemes are.
        assert!(is_return_candidate(
            "HOLDINGS.ffs.project-orchestrator:/oidc/callback",
            scheme
        ));
        for other in [
            "https://ffs.dev/auth/callback?code=a",
            "com.evil.app:/oidc/callback?code=a",
            "holdings.ffs.project-orchestrator://host/oidc/callback?code=a",
            "not a url",
            "",
        ] {
            assert!(!is_return_candidate(other, scheme), "{other}");
        }
    }

    #[test]
    fn the_transport_marker_lives_in_extensions_not_in_headers() {
        let mut req = axum::http::Request::builder()
            .header("x-po-native", "true")
            .body(())
            .unwrap();
        assert!(!NativeTransport::is_present(req.extensions()));
        NativeTransport::mark(req.extensions_mut());
        assert!(NativeTransport::is_present(req.extensions()));
    }

    #[test]
    fn stored_handles_are_hashed_not_raw() {
        let store = store();
        let begun = store.begin("desktop").unwrap();
        let slots = store.lock();
        assert!(!slots.contains_key(&begun.state));
        assert!(slots.contains_key(&slot_key(&begun.state)));
    }
}
