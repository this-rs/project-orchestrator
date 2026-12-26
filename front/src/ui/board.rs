use std::fmt::Display;

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use serde::Serialize;
use uuid::Uuid;

use super::{Each, More, RowsToCome, Status, TryAgain, icon, shown, use_notices};
use crate::reading::{Answer, Known, Paged, Shape};
use crate::{api, tr};

/// In the address, that one looks at a board. It says nothing of a list.
const BOARD: &str = "board";

pub fn on_the_board(view: RwSignal<String>) -> Memo<bool> {
    Memo::new(move |_| *view.read() == BOARD)
}

/// Whether one looks at a list, or at a board.
#[component]
pub fn ListOrBoard(view: RwSignal<String>) -> impl IntoView {
    let on_the_board = on_the_board(view);
    let way = |board: bool, drawing, says: String| {
        let is_it = move || on_the_board.get() == board;
        let choose = move |_| view.set(if board { BOARD } else { "" }.to_string());
        view! {
            <button type="button" class="po-icon-button" class:po-icon-button--on=is_it aria-pressed=move || is_it().to_string()
                aria-label=says.clone() title=says on:click=choose>{icon(drawing)}</button>
        }
    };
    view! {
        {way(false, lu::LuList, tr!("ui.viewToggle.list"))}
        {way(true, lu::LuColumns3, tr!("ui.viewToggle.board"))}
    }
}

/// What stands on a board, in the column of its status.
pub trait OnBoard: Known + Serialize + Clone + PartialEq + Send + Sync + 'static {
    type Status: Status + Display;
    /// What the server is told when one moves.
    type Change: Serialize;
    /// What is carried by the mouse: this, and nothing else that one could drop here.
    const CARRIED: &'static str;
    /// Where it is, on the server.
    fn at(&self) -> String;
    fn to(status: Self::Status) -> Self::Change;
}

/// Things by status, side by side. One is moved with the mouse, or by its status.
///
/// `read` reads those of a status, `count` is told how many there are in all the columns, `nothing` is what an empty one
/// says, and `card` draws one: it is given what moves it.
pub fn board<T, V>(
    read: impl Fn(T::Status) -> Paged<T>,
    count: RwSignal<Option<usize>>,
    nothing: String,
    card: impl Fn(T, Callback<T::Status>) -> V + Copy + Send + Sync + 'static,
) -> impl IntoView
where
    T: OnBoard,
    V: IntoView + 'static,
{
    let columns: Vec<_> = T::Status::all()
        .into_iter()
        .map(|status| (status.clone(), read(status)))
        .collect();
    let all: Vec<Paged<T>> = columns.iter().map(|(_, items)| *items).collect();
    let everywhere = all.clone();
    Effect::new(move |_| {
        let totals: Option<Vec<usize>> = all.iter().map(Paged::total).collect();
        count.set(totals.map(|totals| totals.iter().sum()));
    });
    let notices = use_notices();
    let goes = Callback::new(move |(id, to): (Uuid, T::Status)| {
        let everywhere = everywhere.clone();
        // It left the board meanwhile: there is nothing to move.
        let Some(it) = everywhere.iter().find_map(|items| items.one(id)) else {
            return;
        };
        leptos::task::spawn_local(async move {
            match api::change(Method::PATCH, &it.at(), Some(&T::to(to))).await {
                Ok(()) => notices.done(tr!("tasks.toast.statusUpdated")),
                Err(why) => notices.failed(why.said()),
            }
            for items in &everywhere {
                items.again();
            }
        });
    });
    let columns = columns.into_iter().map(|(status, items)| {
        view! { <Column status=status items=items goes=goes nothing=nothing.clone() card=card /> }
    });
    view! { <div class="po-board">{columns.collect_view()}</div> }
}

#[component]
fn Column<T, V>(
    status: T::Status,
    items: Paged<T>,
    goes: Callback<(Uuid, T::Status)>,
    nothing: String,
    card: impl Fn(T, Callback<T::Status>) -> V + Copy + Send + Sync + 'static,
) -> impl IntoView
where
    T: OnBoard,
    V: IntoView + 'static,
{
    let over = RwSignal::new(false);
    let drops = {
        let status = status.clone();
        move |event: web_sys::DragEvent| {
            event.prevent_default();
            over.set(false);
            let carried = event.data_transfer();
            let carried = carried.and_then(|it| it.get_data(T::CARRIED).ok());
            let is_here = |id: &Uuid| items.ids().contains(id);
            let id = carried.and_then(|id| id.parse::<Uuid>().ok());
            if let Some(id) = id.filter(|id| !is_here(id)) {
                goes.run((id, status.clone()));
            }
        }
    };
    let hovers = move |event: web_sys::DragEvent| {
        let carries = event.data_transfer().is_some_and(|it| {
            let kinds = it.types();
            kinds
                .iter()
                .any(|kind| kind.as_string().as_deref() == Some(T::CARRIED))
        });
        if carries {
            event.prevent_default();
            over.set(true);
        }
    };
    let one = move |it: T| {
        let id = it.id();
        let carries = move |event: web_sys::DragEvent| {
            if let Some(carried) = event.data_transfer() {
                let _ = carried.set_data(T::CARRIED, &id.to_string());
                carried.set_effect_allowed("move");
            }
        };
        let moves = Callback::new(move |to: T::Status| goes.run((id, to)));
        view! { <li class="po-board-card" draggable="true" on:dragstart=carries>{card(it, moves)}</li> }
    };
    let known = Signal::derive(move || match items.state.get() {
        Answer::Ready(pages) => pages.items,
        _ => Vec::new(),
    });
    let has_more = Memo::new(move |_| known.read().len() < items.total().unwrap_or_default());
    let shape = Memo::new(move |_| {
        items
            .state
            .with(|answer| Shape::of(answer, |pages| pages.items.is_empty()))
    });
    let body = move || match shape.get() {
        Shape::Waiting => view! { <RowsToCome rows=2 /> }.into_any(),
        Shape::Failed(why) => {
            let again = Callback::new(move |()| items.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Shape::Nothing => view! { <p class="po-low">{nothing.clone()}</p> }.into_any(),
        Shape::Something => view! {
            <ul><Each of=known row=one /></ul>
            <Show when=move || has_more.get()><More list=items /></Show>
        }
        .into_any(),
    };
    view! {
        <section class="po-column" class:po-column--over=over aria-label=status.word()
            on:dragover=hovers on:dragleave=move |_| over.set(false) on:drop=drops>
            <h2>{shown(&status)}<span>{move || items.total()}</span></h2>
            {body}
        </section>
    }
}
