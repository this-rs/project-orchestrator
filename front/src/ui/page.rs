use icondata_core::Icon;
use leptos::html;
use leptos::prelude::*;

use super::{Rows, icon};
use crate::api::Failure;
use crate::tr;

/// A page: what it is, how many there are, and what it holds.
#[component]
pub fn Page(
    #[prop(into)] title: String,
    #[prop(optional, into)] says: String,
    #[prop(optional, into)] count: Signal<Option<usize>>,
    /// What one does first here, at the end of the title.
    #[prop(optional, into)]
    action: ViewFnOnce,
    /// Between the title and what follows.
    #[prop(optional, into)]
    under: ViewFnOnce,
    children: Children,
) -> impl IntoView {
    named(title.clone());
    view! {
        <article class="po-page">
            <header class="po-page-head">
                <div>
                    <h1>
                        {title}
                        {move || count.get().map(|n| view! { <span class="po-page-count">{n}</span> })}
                    </h1>
                    {(!says.is_empty()).then(|| view! { <p>{says}</p> })}
                </div>
                {action.run()}
            </header>
            {under.run()}
            {children()}
        </article>
    }
}

/// What the tab is called.
pub fn named(title: String) {
    document().set_title(&format!("{title} · Project Orchestrator"));
}

/// The three sentences that say what a screen is for, folded. Whether they are open is kept (`po.intro.<key>`, as in the
/// React screens).
#[component]
pub fn Explained(
    key: &'static str,
    #[prop(into)] what: String,
    #[prop(into)] why: String,
    #[prop(into)] different: String,
) -> impl IntoView {
    let kept_at = format!("po.intro.{key}");
    let store = || window().local_storage().ok().flatten();
    let was_open = store().and_then(|kept| kept.get_item(&kept_at).ok()?);
    let details = NodeRef::<html::Details>::new();
    let keep = move |_| {
        if let (Some(details), Some(store)) = (details.get(), store()) {
            let _ = store.set_item(&kept_at, if details.open() { "1" } else { "0" });
        }
    };
    let line = |label: String, says: String| view! { <div><dt>{label}</dt><dd>{says}</dd></div> };
    view! {
        <details node_ref=details class="po-explained" open=was_open.as_deref() == Some("1") on:toggle=keep>
            <summary>{tr!("ui.conceptIntro.summary")}</summary>
            <dl>
                {line(tr!("ui.conceptIntro.what"), what)}
                {line(tr!("ui.conceptIntro.why"), why)}
                {line(tr!("ui.conceptIntro.different"), different)}
            </dl>
        </details>
    }
}

/// How a thing works, for whoever asks: the page says first what it is for.
#[component]
pub fn HowItWorks(#[prop(into)] says: String) -> impl IntoView {
    view! {
        <details class="po-explained">
            <summary>{tr!("front.howItWorks")}</summary>
            <p>{says}</p>
        </details>
    }
}

/// A part of a list, under a name.
#[component]
pub fn ListGroup(
    #[prop(into)] title: String,
    /// What the name means, for whoever stops on it.
    #[prop(optional, into)]
    says: String,
    #[prop(into)] count: Signal<usize>,
    /// It folds, and this says when it is open: what is over is there for whoever asks for it.
    #[prop(optional, into)]
    open: Option<Signal<bool>>,
    children: Children,
) -> impl IntoView {
    let says = (!says.is_empty()).then_some(says);
    let head = view! { <h2 title=says>{title.clone()}<span>{count}</span></h2> };
    let rows = view! { <Rows label=title>{children()}</Rows> };
    match open {
        None => view! { <section class="po-group">{head}{rows}</section> }.into_any(),
        Some(open) => view! {
            <details class="po-group" open=open><summary>{head}</summary>{rows}</details>
        }
        .into_any(),
    }
}

/// A part of the page of one thing.
#[component]
pub fn Section(
    #[prop(into)] title: String,
    #[prop(optional, into)] says: String,
    #[prop(optional, into)] count: Signal<Option<usize>>,
    #[prop(optional, into)] action: ViewFnOnce,
    children: Children,
) -> impl IntoView {
    view! {
        <section class="po-section">
            <header>
                <div>
                    <h2>{title}{move || count.get().map(|n| view! { <span>{n}</span> })}</h2>
                    {(!says.is_empty()).then(|| view! { <p>{says}</p> })}
                </div>
                {action.run()}
            </header>
            {children()}
        </section>
    }
}

/// There is nothing: why, and what one can do about it.
#[component]
pub fn Empty(
    #[prop(into)] title: String,
    #[prop(optional, into)] says: String,
    #[prop(optional, into)] action: ViewFnOnce,
) -> impl IntoView {
    view! {
        <div class="po-empty">
            <p class="po-empty-title">{title}</p>
            {(!says.is_empty()).then(|| view! { <p>{says}</p> })}
            {action.run()}
        </div>
    }
}

/// It could not be read.
#[component]
pub fn TryAgain(#[prop(into)] title: String, why: Failure, again: Callback<()>) -> impl IntoView {
    view! {
        <div class="po-empty" role="alert">
            <p class="po-empty-title">{title}</p>
            <p>{why.said()}</p>
            <button type="button" class="vw-bouton" on:click=move |_| again.run(())>{tr!("ui.retry")}</button>
        </div>
    }
}

/// The place of the rows that are being read.
#[component]
pub fn RowsToCome(#[prop(default = 5)] rows: usize) -> impl IntoView {
    view! {
        <ul class="po-rows po-rows--to-come" role="status" aria-label=tr!("ui.loading")>
            {(0..rows).map(|_| view! { <li class="po-row"><span></span><span></span></li> }).collect_view()}
        </ul>
    }
}

/// Something known of a thing: a drawing, and a few words.
#[component]
pub fn Fact(
    #[prop(optional, into)] drawing: Option<Icon>,
    /// The whole sentence, for whoever stops on it.
    #[prop(optional, into)]
    title: String,
    #[prop(into)] says: String,
) -> impl IntoView {
    view! {
        <span class="po-fact" title=(!title.is_empty()).then_some(title)>
            {drawing.map(icon)}<bdi>{says}</bdi>
        </span>
    }
}

/// Names, and what goes with each.
#[component]
pub fn Facts(items: Vec<(String, AnyView)>) -> impl IntoView {
    let items = items
        .into_iter()
        .map(|(name, says)| view! { <div><dt>{name}</dt><dd>{says}</dd></div> });
    view! { <dl class="po-facts">{items.collect_view()}</dl> }
}
