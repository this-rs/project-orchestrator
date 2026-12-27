use leptos::prelude::*;
use po_contract::accounts::{Credentials, SignInWay};

use crate::api::Failure;
use crate::nav::BASE;
use crate::reading::{Answer, reading};
use crate::session;
use crate::tr;
use crate::ui::Field;

/// Password and browser OIDC sign-in share the server's session endpoints.
#[component]
pub fn SignIn() -> impl IntoView {
    let ways = reading(session::ways);
    let (email, password) = (RwSignal::new(String::new()), RwSignal::new(String::new()));
    let provider_error = session::take_callback_failure().then(|| tr!("front.signIn.oidcFailed"));
    let (refused, busy) = (RwSignal::new(provider_error), RwSignal::new(false));
    let leave = move |_| {
        if busy.get_untracked() {
            return;
        }
        busy.set(true);
        refused.set(None);
        leptos::task::spawn_local(async move {
            if session::begin_oidc().await.is_err() {
                refused.set(Some(tr!("front.signIn.oidcFailed")));
                busy.set(false);
            }
        });
    };
    let enter = move |event: web_sys::SubmitEvent| {
        event.prevent_default();
        if busy.get_untracked() {
            return;
        }
        let missing = if email.read_untracked().trim().is_empty() {
            Some(tr!("auth.form.invalidEmail"))
        } else if password.read_untracked().is_empty() {
            Some(tr!("auth.form.passwordRequired"))
        } else {
            None
        };
        if missing.is_some() {
            return refused.set(missing);
        }
        busy.set(true);
        refused.set(None);
        let with = Credentials {
            email: email.get_untracked().trim().to_string(),
            password: password.get_untracked(),
        };
        leptos::task::spawn_local(async move {
            let Err(why) = session::sign_in(with).await else {
                return;
            };
            refused.set(Some(match why {
                Failure::Refused { status: 401, .. } => tr!("front.signIn.wrong"),
                other => other.said(),
            }));
            busy.set(false);
        });
    };
    let form = move |name: Option<String>| {
        let lead = match &name {
            Some(name) => tr!("auth.login.leadBoth", name = name),
            None => tr!("auth.login.leadPassword"),
        };
        view! {
            <p>{lead}</p>
            <form on:submit=enter>
                <Field label=tr!("auth.form.email") value=email kind="email" complete="username" autofocus=true />
                <Field label=tr!("auth.form.password") value=password kind="password" complete="current-password"
                    hint=tr!("auth.form.passwordPlaceholder") />
                <button type="submit" class="vw-bouton vw-bouton--primaire" disabled=busy>{tr!("auth.form.signIn")}</button>
            </form>
        }
    };
    let ways = move || {
        let Answer::Ready(ways) = ways.get() else {
            return ().into_any();
        };
        let has_password = ways
            .providers
            .iter()
            .any(|way| matches!(way, SignInWay::Password { .. }));
        let elsewhere = ways.providers.into_iter().find_map(|way| match way {
            SignInWay::Oidc { name, .. } => Some(name),
            SignInWay::Password { .. } => None,
        });
        view! {
            {has_password.then(|| form(elsewhere.clone()))}
            {(!has_password).then(|| elsewhere.clone().map(|name| view! { <p>{tr!("auth.login.leadOidc", name = name)}</p> }))}
            {elsewhere.map(|name| {
                let says = tr!("auth.login.oidc", name = name);
                if crate::nav::standalone() {
                    view! { <button type="button" class="vw-bouton" disabled=busy on:click=leave>{says}</button> }.into_any()
                } else {
                    view! { <a class="vw-bouton" rel="external" href="/login">{says}</a> }.into_any()
                }
            })}
            {move || refused.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        }
        .into_any()
    };
    view! {
        <main class="po-sign-in">
            <img src=format!("{BASE}/logo-192.png") alt="Project Orchestrator" width="48" height="48" />
            <h1>{tr!("auth.login.signIn")}</h1>
            {ways}
        </main>
    }
}
