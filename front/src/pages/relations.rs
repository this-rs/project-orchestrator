//! The links of a thing, on its page: what is linked to it, each on its line, one more, and one less.

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use serde::Serialize;
use uuid::Uuid;

use super::notes::with_all;
use super::parts::{Nothing, sends, takes_away};
use crate::reading::{Answer, Known, Reading, Shape};
use crate::tr;
use crate::ui::{
    Action, Choice, Each, Empty, Form, ListGroup, Rows, RowsToCome, Section, Select, TryAgain,
    use_notices,
};

/// Takes a link away. `at` is its address: that of a thing, then that of what is linked to it.
pub fn unlink(at: String, done: String, again: Callback<()>) -> Action {
    let notices = use_notices();
    let run = move || takes_away(notices, at.clone(), done.clone(), again);
    Action::new(tr!("taskDetail.dependencies.unlink"), lu::LuUnlink, run)
}

/// What is linked to a thing by one sort of link.
#[component]
pub fn Linked<T, V>(
    #[prop(into)] title: String,
    /// What these links are, under the title.
    #[prop(optional, into)]
    says: String,
    #[prop(into)] of: Signal<Answer<Vec<T>>>,
    again: Callback<()>,
    /// What is said when there is none.
    #[prop(into)]
    nothing: String,
    /// What one would link, then.
    #[prop(optional, into)]
    hint: String,
    row: impl Fn(T) -> V + Copy + Send + Sync + 'static,
    /// At the end of the title: what links one more.
    #[prop(optional, into)]
    action: ViewFnOnce,
) -> impl IntoView
where
    T: Serialize + Clone + Send + Sync + 'static,
    V: IntoView + 'static,
{
    let items = Signal::derive(move || match of.get() {
        Answer::Ready(all) => all,
        _ => Vec::new(),
    });
    let known = move || of.with(|answer| matches!(answer, Answer::Ready(_)));
    let count = Signal::derive(move || known().then(|| items.read().len()));
    let shape = Memo::new(move |_| of.with(|answer| Shape::of(answer, Vec::is_empty)));
    let label = title.clone();
    let body = move || match shape.get() {
        Shape::Waiting => view! { <RowsToCome rows=1 /> }.into_any(),
        Shape::Failed(why) => {
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Shape::Nothing if hint.is_empty() => view! { <Nothing says=nothing.clone() /> }.into_any(),
        Shape::Nothing => view! { <Empty title=nothing.clone() says=hint.clone() /> }.into_any(),
        Shape::Something => {
            view! { <Rows label=label.clone()><Each of=items row=row /></Rows> }.into_any()
        }
    };
    view! { <Section title=title says=says count=count action=action>{body}</Section> }
}

/// Some rows of a long list, then the others when one asks for them.
#[component]
pub fn Several<T, V>(
    #[prop(into)] title: String,
    /// What its name means.
    #[prop(optional, into)]
    says: String,
    of: Signal<Vec<T>>,
    row: impl Fn(T) -> V + Copy + Send + Sync + 'static,
) -> impl IntoView
where
    T: serde::Serialize + Clone + Send + Sync + 'static,
    V: IntoView + 'static,
{
    const AT_ONCE: usize = 20;
    let most = RwSignal::new(AT_ONCE);
    let count = Signal::derive(move || of.read().len());
    let seen = Signal::derive(move || {
        let of = of.read();
        of.iter().take(most.get()).cloned().collect::<Vec<_>>()
    });
    view! {
        <Show when=move || count.get() != 0>
            <ListGroup title=title.clone() says=says.clone() count=count><Each of=seen row=row /></ListGroup>
            <Show when=move || count.get().gt(&most.get())>
                <button type="button" class="vw-bouton po-more" on:click=move |_| most.update(|n| *n += AT_ONCE)>
                    {tr!("ui.loadMore.more")}
                </button>
            </Show>
        </Show>
    }
}

/// One more, chosen among those that there are.
#[component]
pub fn LinkOne<T, B>(
    #[prop(into)] title: String,
    #[prop(into)] save: String,
    /// What one chooses.
    #[prop(into)]
    label: String,
    among: Reading<Vec<T>>,
    /// Those that cannot be chosen: they are linked already.
    known: Vec<Uuid>,
    named: fn(&T) -> String,
    /// Where the link is asked for, and how.
    asks: impl Fn(&T) -> (String, B) + Copy + Send + Sync + 'static,
    /// What is said once it is there.
    #[prop(into)]
    done: String,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView
where
    T: Known + Clone + Send + Sync + 'static,
    B: Serialize + 'static,
{
    let notices = use_notices();
    let others = Signal::derive(move || {
        let all = among.ready().unwrap_or_default().into_iter();
        all.filter(|it| !known.contains(&it.id()))
            .collect::<Vec<_>>()
    });
    let choices = Signal::derive(move || {
        let named = |it: &T| Choice::new(it.id().to_string(), named(it));
        others.with(|others| with_all("–".to_string(), others.iter().map(named)))
    });
    let chosen = RwSignal::new(String::new());
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let save_it = move || {
        let id = chosen.get_untracked();
        let asked = others.with_untracked(|others| {
            let one = others.iter().find(|it| it.id().to_string() == id);
            one.map(asks)
        });
        let Some((at, with)) = asked else {
            return wrong.set(Some(tr!("forms.error.required")));
        };
        let done = done.clone();
        sends(with, Method::POST, at, open, busy, wrong, move || {
            on_done.try_run(());
            notices.done(done);
        });
    };
    let unread = move || match among.get() {
        Answer::Failed(why) => Some(why.said()),
        _ => None,
    };
    view! {
        <Form title=title save=save open=open busy=busy on_save=save_it>
            <Select label=label choices=choices value=chosen titled=true />
            {move || wrong.get().or(unread()).map(|says| view! {
                <p class="vw-champ-erreur" role="alert">{says}</p>
            })}
        </Form>
    }
}
