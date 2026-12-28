//! Who looks at the screens.
//!
//! A short token, in memory, and the cookie that renews it, which no script reads. The cookie is good once: two pages
//! that renew at the same time would make each other sign out, so each waits for the other, under the lock that the React
//! screens take too.

use std::cell::RefCell;

use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::accounts::{Account, Credentials, Renewed, SignInWays, SignedIn, SocketTicket};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::{JsFuture, future_to_promise};

use crate::api::{self, Asked, Failure};

/// The name under which the React screens hold the cookie (`authCookieLock.ts`).
const LOCK: &str = "project-orchestrator-auth-cookie";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Session {
    /// Not known yet.
    Opening,
    /// Only setup status is available. The operator configures the server.
    Setup,
    /// The server did not answer: nobody was signed out.
    Unreachable,
    /// Nobody: the first screen.
    Out,
    /// Somebody, or the only person of a server where one does not sign in.
    In(Option<Account>),
}

thread_local! {
    static TOKEN: RefCell<Option<String>> = const { RefCell::new(None) };
    static STATE: RefCell<Option<RwSignal<Session>>> = const { RefCell::new(None) };
    /// How many times the token was renewed: whoever waited for the lock sees that it was done meanwhile.
    static RENEWALS: RefCell<u64> = const { RefCell::new(0) };
}

pub fn token() -> Option<String> {
    TOKEN.with_borrow(Clone::clone)
}

fn keep(token: Option<String>) {
    TOKEN.set(token);
    RENEWALS.with_borrow_mut(|n| *n += 1);
}

fn becomes(session: Session) {
    if let Some(state) = STATE.with_borrow(|state| *state) {
        state.set(session);
    }
}

/// The session of this page. Called once, at the root.
pub fn provide() -> RwSignal<Session> {
    let state = RwSignal::new(Session::Opening);
    STATE.set(Some(state));
    provide_context(state);
    leptos::task::spawn_local(open());
    state
}

pub fn using() -> RwSignal<Session> {
    expect_context()
}

/// Who it is, from the cookie.
pub async fn open() {
    becomes(Session::Opening);
    // In setup mode /auth/providers reports anonymous access, but the
    // workspace API and the OAuth callback do not exist yet.
    #[derive(serde::Deserialize)]
    struct Status {
        configured: bool,
    }
    match api::open(Method::GET, "/api/setup-status", None::<&()>).await {
        Ok(Status { configured: true }) => {}
        Ok(Status { configured: false }) => return becomes(Session::Setup),
        Err(_) => return becomes(Session::Unreachable),
    }
    if window().location().pathname().ok().as_deref() == Some("/auth/callback") {
        if complete_oidc().await.is_err() {
            CALLBACK_FAILED.set(true);
            becomes(Session::Out);
        }
        return;
    }
    becomes(match who().await {
        Ok(session) => session,
        Err(Failure::Refused { .. }) => Session::Out,
        Err(_) => Session::Unreachable,
    });
}

async fn who() -> Asked<Session> {
    let ways: SignInWays = ways().await?;
    if !ways.auth_required {
        return Ok(Session::In(None));
    }
    renew().await?;
    api::get("/auth/me").await.map(|who| Session::In(Some(who)))
}

pub async fn ways() -> Asked<SignInWays> {
    api::open(Method::GET, "/auth/providers", None::<&()>).await
}

pub async fn sign_in(with: Credentials) -> Asked<()> {
    let signed = alone(async move {
        let signed: SignedIn = api::open(Method::POST, "/auth/login", Some(&with)).await?;
        keep(Some(signed.token));
        Ok(signed.user)
    });
    let who = signed.await?;
    becomes(Session::In(Some(who)));
    Ok(())
}

// A browser login keeps the existing server-side provider, cookie and
// one-use code exchange. The SPA remembers only the local path of the tab.
const RETURN_PATH: &str = "po.leptos.oidc-return";
thread_local! {
    static CALLBACK_FAILED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn take_callback_failure() -> bool {
    CALLBACK_FAILED.replace(false)
}

fn return_path(value: &str) -> &str {
    if value.starts_with("/next/workspace/") || value.starts_with("/next/?") {
        value
    } else {
        "/next/"
    }
}

pub async fn begin_oidc() -> Asked<()> {
    #[derive(serde::Deserialize)]
    struct Offered {
        auth_url: String,
    }
    let provider: Offered = api::open(Method::GET, "/auth/oidc", None::<&()>).await?;
    let url = web_sys::Url::new(&provider.auth_url).map_err(|_| Failure::Unreachable)?;
    if !matches!(url.protocol().as_str(), "https:" | "http:") {
        return Err(Failure::Unreachable);
    }
    let win = web_sys::window().ok_or(Failure::Unreachable)?;
    let here = win.location();
    let mut at = here.pathname().unwrap_or_default();
    at.push_str(&here.search().unwrap_or_default());
    at.push_str(&here.hash().unwrap_or_default());
    if let Ok(Some(store)) = win.session_storage() {
        let _ = store.set_item(RETURN_PATH, return_path(&at));
    }
    here.assign(&url.href()).map_err(|_| Failure::Unreachable)
}

async fn complete_oidc() -> Asked<()> {
    let win = web_sys::window().ok_or(Failure::Unreachable)?;
    let params =
        web_sys::UrlSearchParams::new_with_str(&win.location().search().unwrap_or_default())
            .map_err(|_| Failure::Unreachable)?;
    let back = win.session_storage().ok().flatten().and_then(|store| {
        let at = store.get_item(RETURN_PATH).ok().flatten();
        let _ = store.remove_item(RETURN_PATH);
        at
    });
    let back = return_path(back.as_deref().unwrap_or_default()).to_string();
    // Remove the code from browser history before any new request. An
    // interrupted exchange starts afresh and never replays a consumed code.
    win.history()
        .and_then(|history| history.replace_state_with_url(&JsValue::NULL, "", Some(&back)))
        .map_err(|_| Failure::Unreachable)?;
    let code = params
        .get("code")
        .filter(|code| !code.is_empty() && !params.has("error"))
        .ok_or(Failure::Unreachable)?;
    let account = alone(async move {
        let with = serde_json::json!({"code": code});
        let signed: SignedIn = api::open(Method::POST, "/auth/oidc/callback", Some(&with)).await?;
        keep(Some(signed.token));
        Ok(signed.user)
    })
    .await?;
    becomes(Session::In(Some(account)));
    Ok(())
}

/// Another token, for the cookie. Several requests that were refused together renew it once.
pub async fn renew() -> Asked<()> {
    let before = RENEWALS.with_borrow(|n| *n);
    alone(async move {
        if RENEWALS.with_borrow(|n| *n) != before && token().is_some() {
            return Ok(());
        }
        let renewed: Renewed = api::open(Method::POST, "/auth/refresh", None::<&()>).await?;
        keep(Some(renewed.token));
        Ok(())
    })
    .await
}

/// Whether whoever is here decides for everybody: the account that the server names, or anybody where nobody signs in.
pub fn decides_for_all() -> bool {
    match using().get_untracked() {
        Session::In(user) => user.is_none_or(|account| account.is_root),
        _ => false,
    }
}

/// The server knows this person no longer.
pub fn over() {
    keep(None);
    becomes(Session::Out);
}

pub async fn sign_out() {
    crate::chat::forget_drafts();
    let _ = alone(async {
        let left = api::change(Method::POST, "/auth/logout", None::<&()>);
        let _ = left.await;
        Ok(())
    })
    .await;
    over();
}

/// What opens the socket where it carries no cookie. Without one, the cookie is enough.
pub async fn ticket() -> Option<String> {
    let given = api::open::<SocketTicket>(Method::POST, "/auth/ws-ticket", None::<&()>).await;
    given.ok().map(|given| given.ticket)
}

/// Does it while no other page touches the cookie. Without the Web Locks, it is done all the same.
async fn alone<T: 'static>(what: impl Future<Output = Asked<T>> + 'static) -> Asked<T> {
    let Some((locks, request)) = locks() else {
        return what.await;
    };
    let done = std::rc::Rc::new(RefCell::new(None));
    let result = done.clone();
    let once = Closure::once_into_js(move || -> js_sys::Promise {
        future_to_promise(async move {
            *result.borrow_mut() = Some(what.await);
            Ok(JsValue::UNDEFINED)
        })
    });
    let held = request.call2(&locks, &LOCK.into(), &once);
    if let Ok(held) = held {
        let _ = JsFuture::from(js_sys::Promise::resolve(&held)).await;
    }
    done.take().unwrap_or(Err(Failure::Unreachable))
}

fn locks() -> Option<(JsValue, js_sys::Function)> {
    let navigator = web_sys::window()?.navigator();
    let locks = js_sys::Reflect::get(&navigator, &"locks".into()).ok()?;
    let request = js_sys::Reflect::get(&locks, &"request".into()).ok()?;
    Some((locks, request.dyn_into().ok()?))
}

#[cfg(test)]
mod tests {
    use super::return_path;

    #[test]
    fn provider_returns_only_to_a_local_leptos_route() {
        for path in ["/next/workspace/ws/notes?q=hello#pic", "/next/?open=tasks"] {
            assert_eq!(return_path(path), path);
        }
        for path in [
            "/auth/callback",
            "/login",
            "//another.site",
            "https://another.site",
            "",
        ] {
            assert_eq!(return_path(path), "/next/");
        }
    }
}
