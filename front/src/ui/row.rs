use std::hash::{DefaultHasher, Hash, Hasher};

use leptos::prelude::*;
use serde::Serialize;

use super::Tone;

/// The rows of a list, in one frame.
#[component]
pub fn Rows(#[prop(optional, into)] label: String, children: Children) -> impl IntoView {
    view! { <ul class="po-rows" aria-label=(!label.is_empty()).then_some(label)>{children()}</ul> }
}

/// Two that are written the same are shown the same.
fn as_is<T: Serialize>(it: &T) -> u64 {
    let mut hash = DefaultHasher::new();
    serde_json::to_string(it)
        .unwrap_or_default()
        .hash(&mut hash);
    hash.finish()
}

/// A row for each. One that did not change is not drawn again: the menu that is open in it stays, and the page does not
/// move under whoever reads it.
#[component]
pub fn Each<T, V>(
    #[prop(into)] of: Signal<Vec<T>>,
    row: impl Fn(T) -> V + Clone + Send + 'static,
) -> impl IntoView
where
    T: Serialize + Clone + Send + Sync + 'static,
    V: IntoView + 'static,
{
    view! { <For each=move || of.get() key=as_is children=row /> }
}

/// One thing of a list: what it is, then where it stands, then what is known of it. The whole row leads to it; what it
/// holds that one can press stays above.
#[component]
pub fn Row(
    #[prop(into)] title: String,
    /// Where it leads.
    #[prop(optional, into)]
    href: MaybeProp<String>,
    /// What comes before the title.
    #[prop(optional, into)]
    leading: ViewFnOnce,
    /// At the end of the line of the title: a date.
    #[prop(optional, into)]
    trailing: ViewFnOnce,
    #[prop(optional, into)] says: String,
    /// What is waited for: a mark at the edge says it from afar.
    #[prop(optional, into)]
    tone: Option<Signal<Tone>>,
    /// It is over: it is written lower.
    #[prop(optional, into)]
    over: Signal<bool>,
    /// It is the one that is looked at.
    #[prop(optional, into)]
    chosen: Signal<bool>,
    /// The state and the facts, under the title.
    #[prop(optional, into)]
    facts: ViewFnOnce,
    /// The menu.
    #[prop(optional, into)]
    menu: ViewFnOnce,
) -> impl IntoView {
    let mark = move || {
        let tone = tone.map(|tone| tone.get()).filter(|tone| tone.calls());
        tone.map(|tone| view! { <span class=format!("po-row-mark {}", tone.class()) aria-hidden="true"></span> })
    };
    // It leads somewhere or it does not; where to can change.
    let titled = match href.get_untracked() {
        Some(_) => {
            let current = move || chosen.get().then_some("true");
            view! { <a class="po-row-link" href=move || href.get() aria-current=current><bdi>{title}</bdi></a> }
                .into_any()
        }
        None => view! { <bdi>{title}</bdi> }.into_any(),
    };
    view! {
        <li class="po-row" class:po-row--over=over class:po-row--chosen=chosen>
            {mark}
            <div class="po-row-leading">{leading.run()}</div>
            <div class="po-row-body">
                <div class="po-row-title"><span class="po-row-words">{titled}</span>{trailing.run()}</div>
                {(!says.is_empty()).then(|| view! { <p class="po-row-says"><bdi>{says}</bdi></p> })}
                <div class="po-row-facts">{facts.run()}</div>
            </div>
            {menu.run()}
        </li>
    }
}
