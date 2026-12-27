use leptos::prelude::*;
use leptos_router::hooks::use_location;

use crate::tr;
use crate::ui::{Empty, Page};

/// Return to the workspace picker if this installation has no other application.
#[component]
pub fn Elsewhere() -> impl IntoView {
    let location = use_location();
    let there = location.pathname.read_untracked();
    let there = there
        .strip_prefix(crate::nav::BASE)
        .filter(|path| path.starts_with("/workspace/"))
        .filter(|_| !crate::nav::standalone())
        .unwrap_or("/next/")
        .to_string();
    let label = if there == "/next/" {
        tr!("nav.workspaces")
    } else {
        tr!("front.openThere")
    };
    view! {
        <Page title=tr!("auth.notFound.title")>
            <Empty title=tr!("front.elsewhere") action=ViewFnOnce::from(move || view! {
                <a class="vw-bouton vw-bouton--primaire" rel="external" href=there>{label}</a>
            }) />
        </Page>
    }
}
