//! What is over a conversation: what it is called, where it works, whether what one reads is live, and what one can do.

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::conversations::ConversationSeen;

use super::attach::Attach;
use super::export::markdown;
use super::heard::Heard;
use super::rename::Renames;
use super::{Aside, Chat, View, at, title, tree};
use crate::api;
use crate::live::Line;
use crate::nav::Concept;
use crate::reading::Reading;
use crate::shell::Here;
use crate::talk::line::Talk;
use crate::tr;
use crate::ui::{Action, RowMenu, copied, icon, use_notices};

/// What is said in it, once it is read.
pub type Open = RwSignal<Option<(Heard, Talk, Reading<Vec<ConversationSeen>>)>>;

/// The buttons that every conversation has, one that has not begun too.
#[component]
fn Bar(children: Children, #[prop(optional, into)] between: ViewFnOnce) -> impl IntoView {
    let chat = Chat::using();
    let lists = move |_| chat.lists.update(|it| *it = !*it);
    let is_whole = move || chat.view.get() == View::Whole;
    view! {
        <header class="po-chat-head">
            <button type="button" class="po-icon-button po-chat-narrow" aria-label=tr!("chatA-messages.panel.sessions")
                title=tr!("chatA-messages.panel.sessions") aria-pressed=move || chat.lists.get().to_string() on:click=lists>
                {icon(lu::LuMenu)}
            </button>
            {children()}
            <button type="button" class="po-icon-button po-chat-narrow" disabled=move || chat.is_new()
                aria-label=tr!("chatA-messages.panel.newChat") title=tr!("chatA-messages.panel.newChat")
                on:click=move |_| chat.begins()>{icon(lu::LuPlus)}</button>
            {between.run()}
            <Show when=is_whole>
                <button type="button" class="po-icon-button po-chat-wide" aria-label=tr!("chatA-messages.panel.exitFullscreen")
                    title=tr!("chatA-messages.panel.exitFullscreen") on:click=move |_| chat.view.set(View::Beside)>
                    {icon(lu::LuMinimize2)}
                </button>
            </Show>
            <button type="button" class="po-icon-button" aria-label=tr!("chatA-messages.panel.close")
                title=tr!("chatA-messages.panel.close") on:click=move |_| chat.view.set(View::Closed)>{icon(lu::LuX)}</button>
        </header>
    }
}

#[component]
pub fn NewHead() -> impl IntoView {
    let chat = Chat::using();
    let whole = move || {
        view! {
            <Show when=move || chat.view.get() != View::Whole>
                <button type="button" class="po-icon-button po-chat-wide" aria-label=tr!("chatA-messages.panel.fullscreen")
                    title=tr!("chatA-messages.panel.fullscreen") on:click=move |_| chat.view.set(View::Whole)>
                    {icon(lu::LuMaximize2)}
                </button>
            </Show>
        }
    };
    view! {
        <Bar between=ViewFnOnce::from(whole)>
            <div class="po-chat-title"><h2>{tr!("chatA-messages.panel.newChatTitle")}</h2></div>
        </Bar>
    }
}

/// Whether what is said comes as it is said.
#[component]
fn State(open: Open) -> impl IntoView {
    let line = Memo::new(move |_| open.get().map(|(_, talk, _)| talk.state.get()));
    let says = move || match line.get() {
        Some(Line::Open) => tr!("chatA-messages.panel.connected"),
        Some(Line::Cut) => tr!("chatA-messages.panel.reconnecting"),
        _ => tr!("ui.loading"),
    };
    let class = move || match line.get() {
        Some(Line::Open) => "po-line po-line--open",
        Some(Line::Cut) => "po-line po-line--cut",
        _ => "po-line",
    };
    view! { <span class=class role="img" aria-label=says title=says></span> }
}

#[component]
pub fn Head(
    id: uuid::Uuid,
    it: Memo<Option<ConversationSeen>>,
    /// It is not there, or it is no longer.
    gone: Memo<bool>,
    open: Open,
    /// What it is called from now on.
    on_name: Callback<String>,
    /// What it belongs to changed.
    on_links: Callback<()>,
) -> impl IntoView {
    let (chat, here, notices) = (Chat::using(), Here::using(), use_notices());
    let (renames, attaches) = (RwSignal::new(false), RwSignal::new(false));
    let named = Signal::derive(move || match gone.get() {
        true => tr!("front.chat.notFound"),
        false => it.read().as_ref().map(title).unwrap_or_default(),
    });
    // Under the title, and small: it is where it works, not what it is.
    let place = move || {
        let it = it.get()?;
        let (class, to, says) = match (it.workspace_slug, it.project_slug) {
            (Some(slug), _) => (
                "po-place po-place--workspace",
                Concept::Overview.at(&slug),
                slug,
            ),
            (None, Some(slug)) => {
                let to = Concept::Projects.one_at(&here.slug.get(), &slug);
                ("po-place", to, slug)
            }
            _ => return None,
        };
        let drawing = match class {
            "po-place" => lu::LuBox,
            _ => lu::LuHexagon,
        };
        let whole = says.clone();
        Some(view! { <a class=class href=to title=whole>{icon(drawing)}<bdi>{says}</bdi></a> })
    };
    let copy = move || {
        let Some((heard, ..)) = open.get_untracked() else {
            return;
        };
        leptos::task::spawn_local(async move {
            match heard.whole().await {
                Ok(all) => {
                    let text = it.with_untracked(|it| markdown(it.as_ref(), &all));
                    copied(notices, text, tr!("chatA-messages.panel.copied"));
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let delete = move || {
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &at(id), None::<&()>).await {
                Ok(()) => {
                    notices.done(tr!("front.chat.deleted"));
                    if chat.id.get_untracked() == Some(id) {
                        chat.id.set(None);
                    }
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let menu = move || {
        // There is nothing to do with one that is not there.
        if gone.get() {
            return None;
        }
        let whole = chat.view.get() == View::Whole;
        let has_tree = it.read().as_ref().is_some_and(tree::has_one);
        let is_shown = move || chat.aside.get() == Some(Aside::Tree);
        let tree_says = move || match is_shown() {
            true => tr!("chatA-messages.panel.hideTree"),
            false => tr!("chatA-messages.panel.showTree"),
        };
        let in_times = move || chat.aside.get() == Some(Aside::Times);
        let times_say = move || match in_times() {
            true => tr!("session.timeline.hide"),
            false => tr!("session.timeline.show"),
        };
        let mut all = vec![Action::new(
            tr!("front.chat.rename"),
            lu::LuPencil,
            move || renames.set(true),
        )];
        all.push(Action::new(
            tr!("siteChat.attach.title"),
            lu::LuLink2,
            move || attaches.set(true),
        ));
        if !whole && has_tree {
            all.push(Action::new(tree_says(), lu::LuListTree, move || {
                chat.shows_aside(Aside::Tree)
            }));
        }
        if !whole {
            all.push(Action::new(times_say(), lu::LuChartGantt, move || {
                chat.shows_aside(Aside::Times)
            }));
            all.push(Action::new(
                tr!("chatA-messages.panel.copyChat"),
                lu::LuClipboardCopy,
                copy,
            ));
            all.push(Action::new(
                tr!("chatA-messages.panel.fullscreen"),
                lu::LuMaximize2,
                move || chat.view.set(View::Whole),
            ));
        }
        let delete = Action::new(tr!("siteKnowledge.shared.delete"), lu::LuTrash2, delete);
        all.push(delete.once_sure(tr!("front.chat.deleteTitle"), tr!("front.chat.deleteSays")));
        view! {
            {(whole && has_tree).then(|| view! {
                <button type="button" class="po-icon-button po-chat-wide" class:po-icon-button--on=is_shown aria-pressed=move || is_shown().to_string()
                    aria-label=tree_says title=tree_says on:click=move |_| chat.shows_aside(Aside::Tree)>{icon(lu::LuListTree)}</button>
            })}
            {whole.then(|| view! {
                <button type="button" class="po-icon-button po-chat-wide" class:po-icon-button--on=in_times aria-pressed=move || in_times().to_string()
                    aria-label=times_say title=times_say on:click=move |_| chat.shows_aside(Aside::Times)>{icon(lu::LuChartGantt)}</button>
                <button type="button" class="po-icon-button po-chat-wide" aria-label=tr!("chatA-messages.panel.copyChat")
                    title=tr!("chatA-messages.panel.copyChat") on:click=move |_| copy()>{icon(lu::LuClipboardCopy)}</button>
            })}
            <RowMenu of=named actions=all />
        }
        .into()
    };
    let name = move || match renames.get() {
        true => {
            let before = named.get_untracked();
            view! { <Renames id=id before=before open=renames on_done=on_name /> }.into_any()
        }
        false => view! { <h2 title=named><bdi>{named}</bdi></h2> }.into_any(),
    };
    view! {
        <Bar between=ViewFnOnce::from(move || menu)>
            <State open=open />
            <div class="po-chat-title">{name}{place}</div>
        </Bar>
        <Attach id=id it=it open=attaches on_change=on_links />
    }
}
