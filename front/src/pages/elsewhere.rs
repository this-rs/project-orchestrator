use leptos::prelude::*;
use leptos_router::hooks::use_location;

use crate::tr;
use crate::ui::{Empty, Page};

/// An address that no screen here has. It is that of a React screen most of the time: there is where it leads.
#[component]
pub fn Elsewhere() -> impl IntoView {
    let location = use_location();
    let there = location.pathname.read_untracked();
    let there = there
        .strip_prefix(crate::nav::BASE)
        .unwrap_or(&there)
        .to_string();
    view! {
        <Page title=tr!("auth.notFound.title")>
            <Empty title=tr!("front.elsewhere") action=ViewFnOnce::from(move || view! {
                <a class="vw-bouton vw-bouton--primaire" rel="external" href=there>{tr!("front.openThere")}</a>
            }) />
        </Page>
    }
}
