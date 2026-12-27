//! An answer that was too long for a model: the server keeps its middle, and gives it to whoever asks for it here.

use leptos::prelude::*;
use po_contract::conversations::Spilled;
use uuid::Uuid;

use crate::api::{self, with_query};
use crate::talk::compact;
use crate::talk::transcript::Call;
use crate::tr;
use crate::ui::size;

/// The answer of a call, as far as it was read.
#[derive(Clone, Copy)]
pub struct Whole {
    session: Option<Uuid>,
    call: Memo<Option<Call>>,
    text: RwSignal<Option<String>>,
    /// Where the rest begins, and how long all of it is.
    rest: RwSignal<Option<(u64, u64)>>,
    reads: RwSignal<bool>,
    wrong: RwSignal<Option<String>>,
}

/// The conversation that the calls are of.
#[derive(Clone, Copy)]
pub struct Of(pub Uuid);

impl Whole {
    /// For all that shows this call.
    pub fn provide(call: Memo<Option<Call>>) -> Self {
        let it = Self {
            session: use_context::<Of>().map(|it| it.0),
            call,
            text: RwSignal::new(None),
            rest: RwSignal::new(None),
            reads: RwSignal::new(false),
            wrong: RwSignal::new(None),
        };
        provide_context(it);
        it
    }

    /// What was read of it takes the place of what a model was given.
    pub fn of(self, mut call: Call) -> Call {
        if let Some(text) = self.text.get() {
            call.result = Some(text);
        }
        call
    }

    /// Somebody asked for it: it is not folded again.
    pub fn is_read(self) -> bool {
        self.text.with_untracked(Option::is_some)
    }

    fn asks(self) {
        let said = self.call.with_untracked(|it| {
            let it = it.as_ref()?;
            let (_, (key, _), _) = compact::cut(it.result.as_deref()?)?;
            Some((key.to_string(), it.rank))
        });
        let (Some(session), Some((key, rank))) = (self.session, said) else {
            return;
        };
        if self.reads.get_untracked() {
            return;
        }
        self.reads.set(true);
        self.wrong.set(None);
        let from = self.rest.get_untracked().map(|it| it.0.to_string());
        let rank = rank.map(|it| it.to_string());
        let path = format!("{}/spilled/{key}", super::super::at(session));
        let path = with_query(
            &path,
            &[("seq", rank.as_deref()), ("from", from.as_deref())],
        );
        leptos::task::spawn_local(async move {
            let read = api::get::<Spilled>(&path).await;
            if self.reads.try_set(false).is_some() {
                return;
            }
            match read {
                Ok(it) => {
                    self.rest.set(it.next.map(|next| (next, it.bytes)));
                    self.text
                        .update(|text| *text = Some(text.take().unwrap_or_default() + &it.text));
                }
                Err(why) => self.wrong.set(Some(why.said())),
            }
        });
    }
}

/// In the place of the middle: how long all of it is, and a way to read it.
#[component]
pub fn Middle(bytes: u64) -> impl IntoView {
    let whole = use_context::<Whole>().filter(|it| it.session.is_some());
    view! {
        <p class="po-tool-more">{tr!("front.chat.middle", size = size(bytes))}
            {whole.map(|whole| view! {
                <button type="button" class="po-link" disabled=whole.reads on:click=move |_| whole.asks()>{tr!("front.chat.readAll")}</button>
                {move || whole.wrong.get().map(|why| view! { <span role="alert">{why}</span> })}
            })}
        </p>
    }
}

/// After what was read, when there is more.
#[component]
pub fn Rest(whole: Whole) -> impl IntoView {
    move || {
        let (from, all) = whole.rest.get()?;
        Some(view! {
            <p class="po-tool-more">{tr!("front.chat.readSoFar", read = size(from), size = size(all))}
                <button type="button" class="po-link" disabled=whole.reads on:click=move |_| whole.asks()>{tr!("front.chat.readMore")}</button>
                {whole.wrong.get().map(|why| view! { <span role="alert">{why}</span> })}
            </p>
        })
    }
}
