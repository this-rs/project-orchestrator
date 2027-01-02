//! What one looks for in the code: the files that are the closest to it, and what each holds.

use leptos::prelude::*;
use po_contract::code::{CodeHit, CodeMatches};
use po_contract::events::EntityType;

use super::{FileRow, Of};
use crate::api::{self, with_query};
use crate::live;
use crate::reading::{Shape, reading};
use crate::shell::Here;
use crate::tr;
use crate::ui::{Empty, Fact, Rows, RowsToCome, TryAgain, percent};

/// The most that the server gives.
const MOST: &str = "50";
/// How many names of a file, and how many of its lines, are there: the others are on its page.
const NAMES: usize = 8;
const LINES: usize = 3;

#[component]
pub fn Found(
    words: RwSignal<String>,
    one: Memo<Option<Of>>,
    projects: Memo<Option<Vec<Of>>>,
) -> impl IntoView {
    let (here, live) = (Here::using(), live::using());
    let found = reading(move || {
        live.follow(EntityType::Project);
        let (said, one) = (words.read().trim().to_string(), one.get());
        let project = one.as_ref().map(|it| it.slug.as_str());
        let slug = here.slug.read();
        let workspace = project.is_none().then_some(&**slug);
        let query = [
            ("q", Some(&*said)),
            ("limit", Some(MOST)),
            ("project_slug", project),
            ("workspace_slug", workspace),
        ];
        let at = with_query("/api/code/search", &query);
        async move {
            if said.is_empty() {
                return Ok((said, Vec::new()));
            }
            let it: CodeMatches = api::get(&at).await?;
            Ok((said, it.hits))
        }
    });
    // An answer to other words is not one to these.
    let hits = Memo::new(move |_| {
        let (said, hits) = found.ready()?;
        (said == words.read().trim()).then_some(hits)
    });
    let shape = Memo::new(move |_| found.state.with(|it| Shape::of(it, |_| false)));
    move || {
        match shape.get() {
        Shape::Failed(why) => {
            let again = Callback::new(move |()| found.again());
            view! { <TryAgain title=tr!("code.common.searchFailed") why=why again=again /> }
                .into_any()
        }
        _ => match hits.get() {
            None => view! { <RowsToCome rows=5 /> }.into_any(),
            Some(hits) if hits.is_empty() => view! {
                <Empty title=tr!("code.explorer.noResults") says=tr!("code.explorer.noResultsDescription") />
            }
            .into_any(),
            Some(hits) => {
                let projects = projects.get().unwrap_or_default();
                let are_mixed = one.with(Option::is_none);
                let row = |hit| view! { <Hit hit=hit projects=projects.clone() are_mixed=are_mixed /> };
                let rows = hits.into_iter().map(row).collect_view();
                view! { <Rows label=tr!("code.explorer.results")>{rows}</Rows> }.into_any()
            }
        },
    }
    }
}

#[component]
fn Hit(hit: CodeHit, projects: Vec<Of>, are_mixed: bool) -> impl IntoView {
    let (file, score) = (hit.document, hit.score);
    let of = projects.into_iter().find(|it| it.slug == file.project_slug);
    let of = of.unwrap_or_else(|| Of {
        slug: file.project_slug.clone(),
        name: file.project_slug.clone(),
        root: String::new(),
    });
    let project = are_mixed.then(|| of.name.clone());
    let (names, lines) = (file.symbols.len(), file.signatures.len());
    let all = file.symbols.into_iter().take(NAMES);
    let all = all.map(|it| view! { <li>{it}</li> }).collect_view();
    let hidden = names.saturating_sub(NAMES);
    let first: Vec<String> = file.signatures.into_iter().take(LINES).collect();
    let says = file.docstrings.lines().next().unwrap_or_default().trim();
    let says = Some(says.to_string()).filter(|it| !it.is_empty());
    let facts = view! {
        <Fact says=file.language />
        {(score > 0.0).then(|| view! { <Fact title=tr!("code.explorer.match") says=percent(score) /> })}
        {says.map(|it| view! { <p class="po-code-says" dir="auto">{it}</p> })}
        {(names > 0).then(|| view! {
            <ul class="po-code-names" dir="ltr">{all}
                {(hidden > 0).then(|| view! { <li class="po-code-more">{tr!("code.common.more", n = hidden)}</li> })}
            </ul>
        })}
        {(!first.is_empty()).then(|| view! { <pre class="po-code-lines" dir="ltr" tabindex="0">{first.join("\n")}
            {(lines > LINES).then_some("\n…")}</pre> })}
    };
    view! { <FileRow of=of path=file.path project=project facts=ViewFnOnce::from(move || facts) /> }
}
