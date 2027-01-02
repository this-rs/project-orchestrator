use leptos::prelude::*;
use uuid::Uuid;

use super::{Each, More, Rows, RowsToCome, Selection, TickedBar, TryAgain};
use crate::reading::{Answer, Known, Paged, Shape};
use crate::tr;

/// What a list has to show: how many there are, a row for each, and the next page when one comes near the end. When it is
/// given what is ticked, several can be, to be removed together.
#[component]
pub fn Listing<T, V>(
    list: Paged<T>,
    #[prop(optional)] ticked: Option<Selection>,
    #[prop(into)] label: String,
    /// How many are shown, among how many.
    how_many: fn(usize, usize) -> String,
    #[prop(into)] nothing: ViewFn,
    row: impl Fn(T) -> V + Copy + Send + Sync + 'static,
    /// Those that were ticked are to be removed.
    #[prop(optional)]
    on_delete: Option<Callback<Vec<Uuid>>>,
) -> impl IntoView
where
    T: Known + serde::Serialize + Clone + Send + Sync + 'static,
    V: IntoView + 'static,
{
    let items = Signal::derive(move || match list.state.get() {
        Answer::Ready(pages) => pages.items,
        _ => Vec::new(),
    });
    let counts = Memo::new(move |_| (items.read().len(), list.total().unwrap_or_default()));
    let tick_all = move |ticked: Selection| {
        let every = move || {
            let ids = list.ids();
            ticked.among(&ids).len() == ids.len()
        };
        view! {
            <button type="button" class="po-link" on:click=move |_| ticked.all(&list.ids())>
                {move || if every() { tr!("tasks.actions.deselectAll") } else { tr!("tasks.actions.selectAll") }}
            </button>
        }
    };
    let shape = Memo::new(move |_| {
        list.state
            .with(|answer| Shape::of(answer, |pages| pages.items.is_empty()))
    });
    let body = move || {
        match shape.get() {
        Shape::Waiting => view! { <RowsToCome rows=6 /> }.into_any(),
        Shape::Failed(why) => {
            let again = Callback::new(move |()| list.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Shape::Nothing => nothing.run(),
        Shape::Something => view! {
            <div class="po-list-head">
                <span>{move || { let (shown, total) = counts.get(); how_many(shown, total) }}</span>
                {ticked.map(tick_all)}
            </div>
            <Rows label=label.clone()><Each of=items row=row /></Rows>
            <Show when=move || { let (shown, total) = counts.get(); shown < total }><More list=list /></Show>
        }
        .into_any(),
    }
    };
    let bar = ticked.zip(on_delete).map(|(ticked, on_delete)| {
        let count = Signal::derive(move || ticked.among(&list.ids()).len());
        let remove = Callback::new(move |()| on_delete.run(ticked.among(&list.ids())));
        view! { <TickedBar count=count selection=ticked on_delete=remove /> }
    });
    view! { {body}{bar} }
}
