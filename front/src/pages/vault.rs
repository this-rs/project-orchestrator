//! Only status, metadata and locking. Do not retain, render or request the value
//! of a secret. The native vault keeps the human and unlock checks.
use gloo_net::http::Method;
use leptos::prelude::*;
use serde::Deserialize;

use super::operations::{rows, show};
use crate::{
    api,
    reading::reading,
    tr,
    ui::{Page, Row, use_notices},
};

#[derive(Clone, PartialEq, Deserialize)]
struct Metadata {
    name: String,
    description: Option<String>,
}

#[derive(Clone, PartialEq, Deserialize)]
struct VaultStatus {
    unlocked_until: Option<String>,
    secrets: Vec<Metadata>,
    unavailable: Option<String>,
}

#[component]
pub fn Vault() -> impl IntoView {
    let notices = use_notices();
    let status = reading(|| api::get::<VaultStatus>("/api/vault"));
    let busy = RwSignal::new(false);
    let lock = move |_| {
        if busy.get_untracked() {
            return;
        }
        busy.set(true);
        leptos::task::spawn_local(async move {
            let answer = api::change(Method::POST, "/api/vault/lock", None::<&()>).await;
            if busy.is_disposed() {
                return;
            }
            busy.set(false);
            if let Err(why) = answer {
                notices.failed(why.said());
            }
            status.again();
        });
    };
    let body = show(status, move |v| {
        if let Some(problem) = v.unavailable {
            return view! {<p role="alert">{problem}</p>}.into_any();
        }
        let label = if v.unlocked_until.is_some() {
            tr!("front.explore.unlocked")
        } else {
            tr!("front.explore.locked")
        };
        let list = rows(
            v.secrets,
            |s| view! { <Row title=s.name says=s.description.unwrap_or_default() /> },
        );
        view!{
            <p>{label}" "{v.unlocked_until.clone()}</p>
            {v.unlocked_until.is_some().then(||view!{<button class="vw-bouton" disabled=busy on:click=lock>{tr!("front.explore.lock")}</button>})}
            <button type="button" class="vw-bouton" on:click=move |_|status.again()>{tr!("front.chat.refresh")}</button>
            {list}
        }.into_any()
    });
    view! { <main class="po-alone">
        <Page title=tr!("front.explore.vault")
            action=ViewFnOnce::from(|| view! { <a class="vw-bouton" href="/next/">{tr!("nav.workspaces")}</a> })>
            {body}
        </Page>
    </main> }
}
