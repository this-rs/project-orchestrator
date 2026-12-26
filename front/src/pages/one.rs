//! The page of one thing: where it is read from, and what is said while it is not there.

use leptos::prelude::*;
use leptos_router::hooks::use_params_map;
use uuid::Uuid;

use crate::api::Failure;
use crate::nav::Concept;
use crate::reading::{Answer, Known, Reading};
use crate::shell::Here;
use crate::tr;
use crate::ui::{Empty, Page, RowsToCome, TryAgain};

/// What the address names.
pub fn named_here() -> Memo<String> {
    let params = use_params_map();
    Memo::new(move |_| params.read().get("id").unwrap_or_default())
}

/// What is said when it cannot be shown.
#[derive(Clone)]
pub struct Without {
    pub not_there: String,
    pub back: String,
    pub failed: String,
}

#[derive(Debug, Clone, PartialEq)]
enum Place {
    Waiting,
    There(Uuid),
    No(Failure),
}

/// Its page, drawn once: it stays while the thing is read again, with what one has unfolded there, or is typing.
#[component]
pub fn One<T, V>(
    of: Reading<T>,
    /// What it is one of.
    among: Concept,
    /// What it is called: the path says it.
    title: fn(&T) -> String,
    without: Without,
    page: impl Fn(Uuid, Memo<Option<T>>) -> V + Send + 'static,
) -> impl IntoView
where
    T: Known + Clone + PartialEq + Send + Sync + 'static,
    V: IntoView + 'static,
{
    let here = Here::using();
    Effect::new(move |_| here.thing.set(of.ready().map(|it| title(&it))));
    on_cleanup(move || here.thing.set(None));
    let place = Memo::new(move |_| match of.get() {
        Answer::Waiting => Place::Waiting,
        Answer::Ready(it) => Place::There(it.id()),
        Answer::Failed(why) => Place::No(why),
    });
    // What is known of it. It is there: its page is only drawn with it.
    let it = Memo::new(move |before: Option<&Option<T>>| {
        let now = of.ready();
        now.or_else(|| before.cloned().flatten())
    });
    Effect::new(move |_| {
        if let Some(it) = it.read().as_ref() {
            crate::ui::named(title(it));
        }
    });
    let list = move || among.at(&here.slug.read());
    move || {
        let without = without.clone();
        match place.get() {
            Place::Waiting => {
                view! { <div class="po-page"><RowsToCome rows=3 /></div> }.into_any()
            }
            Place::No(why) if why.is_not_there() => view! {
                <Page title=without.not_there>
                    <Empty title=tr!("siteKnowledge.shared.notFoundHint") action=ViewFnOnce::from(move || view! {
                        <a class="vw-bouton" href=list>{without.back}</a>
                    }) />
                </Page>
            }
            .into_any(),
            Place::No(why) => {
                let again = Callback::new(move |()| of.again());
                view! { <TryAgain title=without.failed why=why again=again /> }.into_any()
            }
            Place::There(id) => page(id, it).into_any(),
        }
    }
}
