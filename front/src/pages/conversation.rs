//! One conversation: what was said, what is said now, and what one answers.
//!
//! What is kept is read from the end, a page at a time. The line ([`line`]) says what comes after it, as it happens.

mod call;
mod composer;
mod piece;

use std::collections::{BTreeSet, HashMap};

use gloo_net::http::Method;
use gloo_timers::callback::Timeout;
use icondata_lu as lu;
use leptos::html;
use leptos::prelude::*;
use leptos_router::hooks::use_navigate;
use po_contract::conversations::{
    ConversationSeen, HistoryEvent, HistoryPage, Rename, Statement, Waiting,
};
use po_contract::events::EntityType;
use po_contract::workspaces::ProjectSeen;
use uuid::Uuid;
use wasm_bindgen::prelude::*;
use web_sys::{IntersectionObserver, IntersectionObserverEntry, IntersectionObserverInit};

use super::activity::{SESSIONS, title};
use super::one::{One, Without, named_here};
use super::parts::{filled, sends};
use crate::api::{self, Asked, Failure, encoded};
use crate::live::{self, Line};
use crate::nav::{self, Concept};
use crate::reading::{Reading, reading};
use crate::shell::Here;
use crate::talk::line::{self, Listens, Talk};
use crate::talk::transcript::{Transcript, Turn, Voice, remembers};
use crate::tr;
use crate::ui::{
    Action, Empty, Fact, Field, Form, RelativeTime, RowMenu, RowsToCome, Tone, TryAgain, icon,
    use_notices,
};

pub use composer::New;

/// So many events are read at once, from the end. One of them is a word, a call, or what it gave.
const AT_ONCE: usize = 200;
/// Several words that come together are drawn once.
const TOGETHER_MS: u32 = 40;

fn missing() -> Failure {
    Failure::Refused {
        status: 404,
        why: String::new(),
    }
}

fn in_scope(
    it: &ConversationSeen,
    id: Uuid,
    workspace: &str,
    mut projects: impl Iterator<Item = String>,
) -> bool {
    it.session.id == id
        && !workspace.is_empty()
        && (it.workspace_slug.as_deref() == Some(workspace)
            || it
                .project_slug
                .as_ref()
                .is_some_and(|project| projects.any(|p| p == *project)))
}

/// The list includes both workspace sessions and sessions of its member
/// projects. A direct session read has no scope parameter, so verify membership
/// before requesting any messages or enabling a reply.
async fn scoped(workspace: String, id: Option<Uuid>) -> Asked<ConversationSeen> {
    let id = id.ok_or_else(missing)?;
    if workspace.is_empty() {
        return Err(missing());
    }
    let it: ConversationSeen = api::get(&at(id)).await?;
    let projects = if it.workspace_slug.as_deref() != Some(&workspace) && it.project_slug.is_some()
    {
        // Always read the membership of this exact slug. The sidebar can
        // still be showing the preceding workspace while a read is pending.
        let at = format!("/api/workspaces/{}/projects", encoded(&workspace));
        api::get::<Vec<ProjectSeen>>(&at).await?
    } else {
        Vec::new()
    };
    if !in_scope(&it, id, &workspace, projects.into_iter().map(|p| p.slug)) {
        return Err(missing());
    }
    Ok(it)
}

fn at(id: Uuid) -> String {
    format!("{SESSIONS}/{id}")
}

#[component]
pub fn Conversation() -> impl IntoView {
    let (here, id) = (Here::using(), named_here());
    move || view! { <Scoped workspace=here.slug.get() id=id.read().parse().ok() /> }
}

#[component]
fn Scoped(workspace: String, id: Option<Uuid>) -> impl IntoView {
    let live = live::using();
    let session = reading(move || {
        live.follow(EntityType::ChatSession);
        live.follow(EntityType::Workspace);
        live.follow(EntityType::Project);
        scoped(workspace.clone(), id)
    });
    let without = Without {
        not_there: tr!("front.chat.notFound"),
        back: Concept::Activity.name(),
        failed: tr!("ui.errorState.title"),
    };
    let page = move |id, it| view! { <Whole id=id it=it session=session /> };
    view! { <One of=session among=Concept::Activity title=title without=without page=page /> }
}

// ============================================================================
// What was said
// ============================================================================

/// What is kept from `first` on.
#[derive(Clone, PartialEq)]
struct Kept {
    first: usize,
    events: Vec<HistoryEvent>,
}

/// The events of `from..to`, in order: their ranks only grow.
async fn between<F: Future<Output = Asked<HistoryPage>>>(
    from: usize,
    to: usize,
    read: impl Fn(usize, usize) -> F,
) -> Asked<Vec<HistoryEvent>> {
    let mut events: Vec<HistoryEvent> = Vec::new();
    while from + events.len() < to {
        let offset = from + events.len();
        let page = read(offset, to - offset).await?;
        if page.offset != offset || page.messages.is_empty() {
            return Err(Failure::Inconsistent);
        }
        events.extend(page.messages);
    }
    events.truncate(to - from);
    match events.windows(2).all(|two| two[0].seq < two[1].seq) {
        true => Ok(events),
        false => Err(Failure::Inconsistent),
    }
}

/// The last ones. How many there are is asked first: they are counted from the oldest.
async fn the_last<F: Future<Output = Asked<HistoryPage>>>(
    many: usize,
    read: impl Fn(usize, usize) -> F,
) -> Asked<Kept> {
    let total = read(0, 1).await?.total_count;
    let first = total.saturating_sub(many);
    let events = between(first, total, read).await?;
    Ok(Kept { first, events })
}

fn read(
    id: Uuid,
) -> impl Fn(usize, usize) -> std::pin::Pin<Box<dyn Future<Output = Asked<HistoryPage>>>> {
    move |offset, limit| {
        let at = format!("{}/messages?offset={offset}&limit={limit}", at(id));
        Box::pin(async move { api::get(&at).await })
    }
}

/// The conversation, as the page shows it.
#[derive(Clone, Copy)]
pub struct Heard {
    id: Uuid,
    kept: StoredValue<Kept>,
    /// What was told since the line opened, and whose rank is not known.
    told: StoredValue<Vec<HistoryEvent>>,
    said: StoredValue<Transcript>,
    /// The line says what was before: it is drawn once it is all there.
    joins: StoredValue<bool>,
    turns: RwSignal<Vec<(i64, ArcRwSignal<Turn>)>>,
    pub works: RwSignal<bool>,
    pub waiting: RwSignal<Vec<Waiting>>,
    earlier: RwSignal<bool>,
    /// What changed and is not drawn yet.
    changed: StoredValue<BTreeSet<usize>>,
    soon: StoredValue<Option<Timeout>, LocalStorage>,
    /// The end of the conversation is on the screen: what comes is followed.
    follows: RwSignal<bool>,
    /// What one writes, and did not send.
    draft: RwSignal<String>,
    end: NodeRef<html::Div>,
}

impl Heard {
    fn new(id: Uuid, kept: Kept) -> Self {
        let it = Self {
            id,
            earlier: RwSignal::new(kept.first > 0),
            said: StoredValue::new(Transcript::of(&kept.events)),
            kept: StoredValue::new(kept),
            told: StoredValue::new(Vec::new()),
            joins: StoredValue::new(false),
            turns: RwSignal::new(Vec::new()),
            works: RwSignal::new(false),
            waiting: RwSignal::new(Vec::new()),
            changed: StoredValue::new(BTreeSet::new()),
            soon: StoredValue::new_local(None),
            follows: RwSignal::new(true),
            draft: RwSignal::new(String::new()),
            end: NodeRef::new(),
        };
        it.draws_all();
        it
    }

    /// All the turns: one that was already there keeps its place on the page.
    fn draws_all(&self) {
        let known: HashMap<i64, ArcRwSignal<Turn>> = self
            .turns
            .with_untracked(|all| all.iter().cloned().collect());
        let now = self.said.with_value(|said| {
            let one = |turn: &Turn| {
                let known = known.get(&turn.key).cloned();
                if let Some(known) = &known {
                    known.set(turn.clone());
                }
                (
                    turn.key,
                    known.unwrap_or_else(|| ArcRwSignal::new(turn.clone())),
                )
            };
            said.turns.iter().map(one).collect::<Vec<_>>()
        });
        self.changed.update_value(BTreeSet::clear);
        self.turns.set(now);
        self.tells_state();
    }

    fn tells_state(&self) {
        self.said.with_value(|said| {
            if self.works.get_untracked() != said.works {
                self.works.set(said.works);
            }
            if self.waiting.with_untracked(|it| *it != said.waiting) {
                self.waiting.set(said.waiting.clone());
            }
        });
    }

    fn draws(&self) {
        let changed = self
            .changed
            .try_update_value(std::mem::take)
            .unwrap_or_default();
        let follows = self.follows.get_untracked();
        self.said.with_value(|said| {
            let mut new = Vec::new();
            for rank in changed {
                let Some(turn) = said.turns.get(rank) else {
                    continue;
                };
                let known = self
                    .turns
                    .with_untracked(|all| all.get(rank).map(|it| it.1.clone()));
                match known {
                    Some(known) => known.set(turn.clone()),
                    None => new.push((turn.key, ArcRwSignal::new(turn.clone()))),
                }
            }
            if !new.is_empty() {
                self.turns.update(|all| all.extend(new));
            }
        });
        self.tells_state();
        if follows {
            self.to_the_end();
        }
    }

    pub fn to_the_end(self) {
        let end = self.end;
        request_animation_frame(move || {
            let end = end.try_get_untracked().flatten();
            // Where one writes comes after it, and stays on the screen: the page goes down to its own end.
            if let Some(content) = end.and_then(|end| end.closest(".po-content").ok().flatten()) {
                content.set_scroll_top(content.scroll_height());
            }
        });
    }

    /// From what is kept, then from what was told since.
    fn puts_together(&self) {
        let mut now = self.kept.with_value(|kept| Transcript::of(&kept.events));
        self.told.with_value(|told| {
            for said in told {
                let _ = now.hear(said);
            }
        });
        self.said.set_value(now);
    }

    /// What was said before the first event that is known.
    async fn more(self) -> Asked<()> {
        let to = self.kept.with_value(|kept| kept.first);
        let from = to.saturating_sub(AT_ONCE);
        let before = between(from, to, read(self.id)).await?;
        let first_shown = self
            .turns
            .try_with_untracked(|all| all.first().map(|it| it.0));
        let Some(first_shown) = first_shown else {
            return Ok(());
        };
        self.kept.update_value(|kept| {
            kept.first = from;
            kept.events.splice(0..0, before);
        });
        self.puts_together();
        self.earlier.set(from > 0);
        stays(first_shown.map(|key| format!("turn-{key}")), || {
            self.draws_all()
        });
        Ok(())
    }
}

/// Draws, and leaves on the screen what was there, where it was.
fn stays(what: Option<String>, draws: impl FnOnce()) {
    let find = move |what: &Option<String>| document().get_element_by_id(what.as_deref()?);
    let before = find(&what).map(|it| it.get_bounding_client_rect().top());
    draws();
    request_animation_frame(move || {
        let (Some(it), Some(before)) = (find(&what), before) else {
            return;
        };
        let moved = it.get_bounding_client_rect().top() - before;
        if let Some(content) = it.closest(".po-content").ok().flatten() {
            content.set_scroll_top(content.scroll_top() + moved.round() as i32);
        }
    });
}

impl Listens for Heard {
    fn last(&self) -> i64 {
        let last = self
            .kept
            .try_with_value(|kept| kept.events.last().map(|it| it.seq));
        last.flatten().unwrap_or(0)
    }

    fn opens(&self) {
        if self.told.is_disposed() {
            return;
        }
        // It is told again, or it is kept now.
        self.told.update_value(Vec::clear);
        self.joins.set_value(true);
        self.puts_together();
    }

    fn hears(&self, said: HistoryEvent) {
        if self.told.is_disposed() {
            return;
        }
        let turns = self.said.try_update_value(|it| it.hear(&said));
        let is_over = said.event == Statement::ReplayComplete;
        match said.seq {
            0 => self.told.update_value(|told| remembers(told, said)),
            seq if seq > self.last() => self.kept.update_value(|kept| kept.events.push(said)),
            _ => {}
        }
        if is_over {
            self.joins.set_value(false);
            let follows = self.follows.get_untracked();
            self.draws_all();
            if follows {
                self.to_the_end();
            }
            return;
        }
        if self.joins.get_value() {
            return;
        }
        self.changed
            .update_value(|changed| changed.extend(turns.into_iter().flatten()));
        if self.soon.with_value(Option::is_none) {
            let it = *self;
            let soon = Timeout::new(TOGETHER_MS, move || {
                if it.soon.is_disposed() {
                    return;
                }
                it.soon.set_value(None);
                // The line was cut and opened again meanwhile: it draws all of it.
                if !it.joins.get_value() {
                    it.draws();
                }
            });
            self.soon.set_value(Some(soon));
        }
    }
}

// ============================================================================
// The page
// ============================================================================

#[component]
fn Whole(
    id: Uuid,
    it: Memo<Option<ConversationSeen>>,
    session: Reading<ConversationSeen>,
) -> impl IntoView {
    // Once: what comes later is said by the line.
    let first = reading(move || the_last(AT_ONCE, read(id)));
    let body = move || match first.get() {
        crate::reading::Answer::Waiting => view! { <RowsToCome /> }.into_any(),
        crate::reading::Answer::Failed(why) => {
            let again = Callback::new(move |()| first.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        crate::reading::Answer::Ready(kept) => {
            view! { <Said id=id it=it kept=kept session=session /> }.into_any()
        }
    };
    view! {
        <article class="po-page po-talk">
            <Head id=id it=it session=session />
            {body}
        </article>
    }
}

#[component]
fn Head(
    id: Uuid,
    it: Memo<Option<ConversationSeen>>,
    session: Reading<ConversationSeen>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let renames = RwSignal::new(false);
    let go = StoredValue::new_local(use_navigate());
    let named = Signal::derive(move || it.read().as_ref().map(title).unwrap_or_default());
    let delete = move || {
        let list = Concept::Activity.at(&here.slug.get_untracked());
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &at(id), None::<&()>).await {
                Ok(()) => {
                    notices.done(tr!("front.chat.deleted"));
                    go.try_with_value(|go| go(nav::within(&list), Default::default()));
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let actions = vec![
        Action::new(tr!("front.chat.rename"), lu::LuPencil, move || {
            renames.set(true)
        }),
        Action::new(tr!("siteKnowledge.shared.delete"), lu::LuTrash2, delete)
            .once_sure(tr!("front.chat.deleteTitle"), tr!("front.chat.deleteSays")),
    ];
    let links = move || {
        let it = it.get()?;
        let slug = here.slug.get();
        let related = [
            (Concept::Plans, it.linked_plans),
            (Concept::Tasks, it.linked_tasks),
            (Concept::Proposals, it.linked_rfcs),
        ];
        let links = related.into_iter().flat_map(|(kind, all)| {
            let slug = slug.clone();
            all.into_iter().map(move |link| {
                let to = kind.one_at(&slug, &link.id.to_string());
                view! { <a class="po-parent" href=to>{icon(kind.icon())}<bdi>{link.title}</bdi></a> }
            })
        });
        Some(links.collect_view())
    };
    let facts = move || {
        let it = it.get()?;
        Some(view! {
            <Fact drawing=lu::LuCpu says=it.model />
            {it.project_slug.map(|slug| view! { <Fact drawing=Concept::Projects.icon() says=slug /> })}
        })
    };
    let done = Callback::new(move |()| session.again());
    view! {
        <header class="po-page-head">
            <div>
                <h1>{named}</h1>
                <p class="po-talk-facts">{facts}{links}</p>
            </div>
            <RowMenu of=named actions=actions />
        </header>
        <Show when=move || renames.get()>
            <Renames id=id before=named.get_untracked() open=renames on_done=done />
        </Show>
    }
}

#[component]
fn Renames(id: Uuid, before: String, open: RwSignal<bool>, on_done: Callback<()>) -> impl IntoView {
    let notices = use_notices();
    let named = RwSignal::new(before);
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let save = move || {
        let Some(title) = filled(named) else {
            return wrong.set(Some(tr!("forms.error.required")));
        };
        let with = serde_json::json!(Rename { title: &title });
        sends(with, Method::PATCH, at(id), open, busy, wrong, move || {
            on_done.try_run(());
            notices.done(tr!("front.chat.renamed"));
        });
    };
    view! {
        <Form title=tr!("front.chat.rename") save=tr!("siteKnowledge.note.save") open=open busy=busy on_save=save>
            <Field label=tr!("forms.field.title") value=named error=wrong autofocus=true />
        </Form>
    }
}

/// Whether the end of the page is on the screen.
fn watches(end: NodeRef<html::Div>, near: RwSignal<bool>) {
    type Watch = (IntersectionObserver, Closure<dyn FnMut(js_sys::Array)>);
    let watch = StoredValue::new_local(None::<Watch>);
    Effect::new(move |_| {
        let Some(end) = end.get() else { return };
        let seen = Closure::new(move |seen: js_sys::Array| {
            let last = seen.iter().last();
            let is_near = last.map(|it| {
                it.unchecked_into::<IntersectionObserverEntry>()
                    .is_intersecting()
            });
            if let Some(is_near) = is_near {
                near.try_set(is_near);
            }
        });
        let options = IntersectionObserverInit::new();
        options.set_root(end.closest(".po-content").ok().flatten().as_ref());
        options.set_root_margin("0px 0px 120px 0px");
        let heard = seen.as_ref().unchecked_ref();
        if let Ok(observer) = IntersectionObserver::new_with_options(heard, &options) {
            observer.observe(&end);
            watch.set_value(Some((observer, seen)));
        }
    });
    on_cleanup(move || {
        watch.with_value(|watch| {
            if let Some((observer, _)) = watch {
                observer.disconnect();
            }
        });
    });
}

#[component]
fn Said(
    id: Uuid,
    it: Memo<Option<ConversationSeen>>,
    kept: Kept,
    session: Reading<ConversationSeen>,
) -> impl IntoView {
    let heard = Heard::new(id, kept);
    let talk = line::open(id, heard);
    watches(heard.end, heard.follows);
    heard.to_the_end();
    // What it is about, and its title, change with what is said in it.
    Effect::new(move |before: Option<bool>| {
        let works = heard.works.get();
        if before == Some(true) && !works {
            session.again();
        }
        works
    });
    let reads = RwSignal::new(false);
    let notices = use_notices();
    let more = move |_| {
        if reads.get_untracked() {
            return;
        }
        reads.set(true);
        leptos::task::spawn_local(async move {
            if let Err(why) = heard.more().await {
                notices.failed(why.said());
            }
            reads.try_set(false);
        });
    };
    // A conversation that somebody else writes: one can only read it.
    let mirror = Memo::new(move |_| it.read().as_ref().is_some_and(|it| it.mirror_of.is_some()));
    let empty = move || heard.turns.read().is_empty() && !heard.works.get();
    view! {
        <Show when=move || heard.earlier.get()>
            <button class="vw-bouton po-more" type="button" disabled=reads on:click=more>{tr!("front.chat.earlier")}</button>
        </Show>
        <Show when=empty><Empty title=tr!("front.chat.empty") /></Show>
        <ol class="po-turns" aria-live="polite" aria-busy=move || heard.works.get().to_string()>
            <For each=move || heard.turns.get() key=|it| it.0 let(turn)>
                <Speaks key=turn.0 turn=turn.1 heard=heard talk=talk mirror=mirror />
            </For>
        </ol>
        <State heard=heard talk=talk />
        <div node_ref=heard.end class="po-talk-end"></div>
        <div class="po-talk-foot">
            <Show when=move || !heard.follows.get()>
                <button type="button" class="vw-bouton po-talk-down" aria-label=tr!("chatA-page.scrollBottom")
                    title=tr!("chatA-page.scrollBottom") on:click=move |_| heard.to_the_end()>{icon(lu::LuArrowDown)}</button>
            </Show>
            <Show when=move || !mirror.get() fallback=|| view! { <p class="po-hint">{tr!("front.chat.readOnly")}</p> }>
                <composer::Queue heard=heard talk=talk />
                <composer::Reply id=id heard=heard talk=talk />
            </Show>
        </div>
    }
}

/// What it does now, under what was said.
#[component]
fn State(heard: Heard, talk: Talk) -> impl IntoView {
    move || {
        let cut = talk.state.get() == Line::Cut;
        let (tone, says) = match (cut, heard.works.get()) {
            (true, _) => (Tone::Warning, tr!("front.chat.cut")),
            (_, true) => (Tone::Progress, tr!("front.chat.works")),
            _ => return None,
        };
        Some(view! {
            <p class=format!("po-status po-talk-state {}", tone.class()) role="status">{icon(tone.icon())}{says}</p>
        })
    }
}

#[component]
fn Speaks(
    key: i64,
    turn: ArcRwSignal<Turn>,
    heard: Heard,
    talk: Talk,
    mirror: Memo<bool>,
) -> impl IntoView {
    let turn = RwSignal::from(turn);
    let voice = turn.with_untracked(|turn| turn.voice);
    let (class, named) = match voice {
        Voice::Person => ("po-turn po-turn--person", tr!("front.chat.user")),
        Voice::Assistant => ("po-turn", tr!("front.chat.assistant")),
    };
    let when = move || {
        let at = turn.with(|turn| turn.at)?;
        Some(view! { <RelativeTime ms=at /> })
    };
    let many = Memo::new(move |_| turn.with(|turn| turn.pieces.len()));
    let end = Memo::new(move |_| turn.with(|turn| turn.end.clone()));
    let cost = move || {
        let end = end.get()?;
        let mut says = vec![piece::lasts(end.ms as i64)];
        says.extend(
            end.usd
                .filter(|usd| *usd > 0.0)
                .map(|usd| format!("${usd:.2}")),
        );
        says.extend(end.model);
        let says = says.into_iter().map(|it| view! { <bdi>{it}</bdi> });
        Some(view! { <p class="po-turn-end">{says.collect_view()}</p> })
    };
    view! {
        <li class=class id=format!("turn-{key}") data-chat-voice=if voice == Voice::Person { "person" } else { "assistant" }>
            <p class="po-turn-who"><strong>{named}</strong>{when}</p>
            <For each=move || 0..many.get() key=|rank| *rank let(rank)>
                <piece::Shown turn=turn rank=rank heard=heard talk=talk mirror=mirror />
            </For>
            {cost}
        </li>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    fn ready<T>(read: impl Future<Output = T>) -> T {
        match pin!(read).poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Ready(value) => value,
            Poll::Pending => panic!("a test page was not ready"),
        }
    }

    /// At most a thousand at once, as the server gives them.
    fn page(offset: usize, limit: usize, total_count: usize) -> HistoryPage {
        let event = |n: usize| HistoryEvent {
            seq: n as i64 + 1,
            created_at: Some(n as f64),
            replaying: false,
            event: Statement::UserMessage {
                content: n.to_string(),
            },
        };
        HistoryPage {
            offset,
            total_count,
            messages: (offset..total_count)
                .take(limit.min(1000))
                .map(event)
                .collect(),
        }
    }

    #[test]
    fn a_conversation_is_read_from_its_end_and_never_whole() {
        for (many, total, first) in [
            (200, 1153, 953),
            (1100, 5000, 3900),
            (200, 3, 0),
            (200, 0, 0),
        ] {
            let asked = std::cell::RefCell::new(Vec::new());
            let kept = ready(the_last(many, |offset, limit| {
                asked.borrow_mut().push(limit);
                std::future::ready(Ok(page(offset, limit, total)))
            }));
            let kept = kept.unwrap();
            assert_eq!(kept.first, first);
            let ranks: Vec<_> = kept.events.iter().map(|it| it.seq as usize - 1).collect();
            assert_eq!(ranks, (first..total).collect::<Vec<_>>());
            assert!(asked.borrow().iter().all(|limit| *limit <= many));
        }
    }

    #[test]
    fn a_repeated_rank_is_not_presented_as_two_messages() {
        let read = the_last(200, |offset, limit| {
            let mut answer = page(offset, limit, 170);
            if limit > 1 {
                answer.messages[100].seq = 100;
            }
            std::future::ready(Ok(answer))
        });
        assert!(matches!(ready(read), Err(Failure::Inconsistent)));
        // One that gives nothing where there is something is not asked for ever.
        let read = between(0, 5, |offset, _| std::future::ready(Ok(page(offset, 0, 5))));
        assert!(matches!(ready(read), Err(Failure::Inconsistent)));
    }

    #[test]
    fn direct_links_require_the_requested_session_in_this_workspace_or_a_member_project() {
        let id = Uuid::from_u128(10);
        let mut it: ConversationSeen = serde_json::from_value(json!({
            "id":id, "model":"local", "updated_at":"2026-01-01T12:00:00Z",
            "workspace_slug":"here"
        }))
        .unwrap();
        let projects = || ["inside".to_string()].into_iter();
        assert!(in_scope(&it, id, "here", projects()));
        assert!(!in_scope(&it, Uuid::nil(), "here", projects()));
        assert!(!in_scope(&it, id, "elsewhere", projects()));
        it.workspace_slug = None;
        it.project_slug = Some("inside".to_string());
        assert!(in_scope(&it, id, "here", projects()));
        assert!(!in_scope(&it, id, "here", std::iter::empty()));
    }
}
