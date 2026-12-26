use leptos::prelude::*;

use super::Tone;

/// The rows of a list, in one frame.
#[component]
pub fn Rows(#[prop(optional, into)] label: String, children: Children) -> impl IntoView {
    view! { <ul class="po-rows" aria-label=(!label.is_empty()).then_some(label)>{children()}</ul> }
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
    let titled = match href.get_untracked() {
        Some(href) => view! { <a class="po-row-link" href=href><bdi>{title}</bdi></a> }.into_any(),
        None => view! { <bdi>{title}</bdi> }.into_any(),
    };
    view! {
        <li class="po-row" class:po-row--over=over>
            {mark}
            <div class="po-row-leading">{leading.run()}</div>
            <div class="po-row-body">
                <div class="po-row-title"><span class="po-row-words">{titled}</span>{trailing.run()}</div>
                {(!says.is_empty()).then(|| view! { <p class="po-row-says">{says}</p> })}
                <div class="po-row-facts">{facts.run()}</div>
            </div>
            {menu.run()}
        </li>
    }
}
