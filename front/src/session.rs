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

/// The server knows this person no longer.
pub fn over() {
    keep(None);
    becomes(Session::Out);
}

pub async fn sign_out() {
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
