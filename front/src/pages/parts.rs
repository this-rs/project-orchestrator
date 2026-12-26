//! What the pages of a task and of a plan have in common.

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::tasks::{CommitSeen, LinkCommitRequest};
use serde::Serialize;

use crate::api;
use crate::reading::Reading;
use crate::tr;
use crate::ui::{
    Action, Fact, Field, Form, RelativeTime, Row, RowMenu, Rows, Section, copied, icon,
    use_notices, words,
};

/// At the end of the title of a part: what one adds to it.
#[component]
pub fn AddButton(
    #[prop(into)] says: String,
    on_press: impl Fn() + Send + Sync + 'static,
) -> impl IntoView {
    view! {
        <button type="button" class="vw-bouton vw-bouton--fantome vw-bouton--petit" on:click=move |_| on_press()>
            {icon(lu::LuPlus)}{says}
        </button>
    }
}

/// A line where there is nothing.
#[component]
pub fn Nothing(#[prop(into)] says: String) -> impl IntoView {
    view! { <p class="po-low">{says}</p> }
}

/// Sends a form: what was wrong is said in it, and it closes once it is done.
pub fn sends(
    with: impl Serialize + 'static,
    method: Method,
    at: String,
    open: RwSignal<bool>,
    busy: RwSignal<bool>,
    wrong: RwSignal<Option<String>>,
    done: impl FnOnce() + 'static,
) {
    busy.set(true);
    leptos::task::spawn_local(async move {
        match api::change(method, &at, Some(&with)).await {
            Ok(()) => {
                done();
                open.try_set(false);
            }
            Err(why) => {
                wrong.try_set(Some(why.said()));
                busy.try_set(false);
            }
        }
    });
}

/// What was typed in a field, when something was.
pub fn filled(value: RwSignal<String>) -> Option<String> {
    let value = value.read_untracked().trim().to_string();
    Some(value).filter(|it| !it.is_empty())
}

#[component]
pub fn Commits(
    commits: Reading<Vec<CommitSeen>>,
    #[prop(into)] nothing: String,
    on_link: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let row = move |it: CommitSeen| {
        let short: String = it.hash.chars().take(7).collect();
        let title = words::title(&it.message).unwrap_or_else(|| short.clone());
        let (hash, menu_of) = (it.hash, title.clone());
        let copy = {
            let short = short.clone();
            move || copied(notices, hash.clone(), tr!("commits.copied", sha = short))
        };
        let copy = Action::new(tr!("commits.copy", sha = short), lu::LuCopy, copy);
        let when = it.timestamp.timestamp_millis();
        view! {
            <Row title=title leading=ViewFnOnce::from(|| icon(lu::LuGitCommitHorizontal))
                trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=when /> })
                facts=ViewFnOnce::from(move || view! { <code>{short}</code><Fact says=it.author /> })
                menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=vec![copy] /> }) />
        }
    };
    let all = move || commits.ready().unwrap_or_default();
    view! {
        <Section title=tr!("taskDetail.commits.title") count=Signal::derive(move || commits.ready().map(|all| all.len()))
            action=ViewFnOnce::from(move || view! {
                <AddButton says=tr!("taskDetail.commits.link") on_press=move || on_link.run(()) />
            })>
            <Show when=move || !all().is_empty() fallback=move || view! { <Nothing says=nothing.clone() /> }>
                <Rows label=tr!("taskDetail.commits.title")>{move || all().into_iter().map(row).collect_view()}</Rows>
            </Show>
        </Section>
    }
}

#[component]
pub fn LinkCommit(
    /// The address of what it is linked to.
    #[prop(into)]
    to: String,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let hash = RwSignal::new(String::new());
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let save = move || {
        let Some(commit_hash) = filled(hash) else {
            return wrong.set(Some(tr!("forms.error.required")));
        };
        let at = format!("{to}/commits");
        let with = LinkCommitRequest { commit_hash };
        sends(with, Method::POST, at, open, busy, wrong, move || {
            on_done.try_run(());
            notices.done(tr!("taskDetail.toast.commitLinked"));
        });
    };
    view! {
        <Form title=tr!("taskDetail.dialog.linkCommit") save=tr!("taskDetail.dialog.link") open=open busy=busy on_save=save>
            <Field label=tr!("tasks.rows.commitSha") value=hash error=wrong autofocus=true />
            <p class="po-hint">{tr!("front.tasks.wholeHash")}</p>
        </Form>
    }
}
