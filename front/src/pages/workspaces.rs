use leptos::prelude::*;

use crate::api::encoded;
use crate::nav::BASE;
use crate::reading::Answer;
use crate::shell::workspaces;
use crate::tr;
use crate::ui::{Empty, Page, Row, Rows, RowsToCome, TryAgain};

/// Where one starts: the workspaces.
#[component]
pub fn Workspaces() -> impl IntoView {
    crate::live::provide();
    let all = workspaces();
    let list = move || match all.get() {
        Answer::Waiting => view! { <RowsToCome rows=3 /> }.into_any(),
        Answer::Failed(why) => {
            let again = Callback::new(move |()| all.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Answer::Ready(all) if all.is_empty() => view! {
            <Empty title=tr!("nav.newWorkspace") action=ViewFnOnce::from(|| view! {
                <a class="vw-bouton vw-bouton--primaire" rel="external" href="/workspace-selector">
                    {tr!("nav.newWorkspace")}
                </a>
            }) />
        }
        .into_any(),
        Answer::Ready(all) => view! {
            <Rows>
                {all.into_iter().map(|it| {
                    let at = format!("{BASE}/workspace/{}/decisions", encoded(&it.slug));
                    view! { <Row title=it.name href=at says=it.description.unwrap_or_default() /> }
                }).collect_view()}
            </Rows>
        }
        .into_any(),
    };
    view! { <main class="po-alone"><Page title=tr!("nav.workspaces")>{list}</Page></main> }
}
