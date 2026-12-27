//! A conversation while it is on the screen: what was kept of it, read from its end, and what is told since.
//!
//! What is kept is read a page at a time. The line ([`crate::talk::line`]) says what comes after it, as it happens.

use std::collections::{BTreeSet, HashMap};

use gloo_timers::callback::Timeout;
use leptos::html;
use leptos::prelude::*;
use po_contract::conversations::{HistoryEvent, HistoryPage, Statement, Waiting};
use uuid::Uuid;
use wasm_bindgen::prelude::*;
use web_sys::{IntersectionObserver, IntersectionObserverEntry, IntersectionObserverInit};

use super::at;
use crate::api::{self, Asked, Failure};
use crate::talk::line::Listens;
use crate::talk::transcript::{Question, Standing, Transcript, Turn, remembers};

/// So many events are read at once, from the end. One of them is a word, a call, or what it gave.
pub const AT_ONCE: usize = 200;
/// Several words that come together are drawn once.
const TOGETHER_MS: u32 = 40;
/// What moves when one reads: where one writes stays over it.
const SCROLLS: &str = ".po-chat-said";

/// What is kept from `first` on.
#[derive(Clone, PartialEq)]
pub struct Kept {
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
pub async fn the_last<F: Future<Output = Asked<HistoryPage>>>(
    many: usize,
    read: impl Fn(usize, usize) -> F,
) -> Asked<Kept> {
    let total = read(0, 1).await?.total_count;
    let first = total.saturating_sub(many);
    let events = between(first, total, read).await?;
    Ok(Kept { first, events })
}

pub fn read(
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
    pub id: Uuid,
    kept: StoredValue<Kept>,
    /// What was told since the line opened, and whose rank is not known.
    told: StoredValue<Vec<HistoryEvent>>,
    said: StoredValue<Transcript>,
    /// The line says what was before: it is drawn once it is all there.
    joins: StoredValue<bool>,
    pub turns: RwSignal<Vec<(i64, ArcRwSignal<Turn>)>>,
    pub works: RwSignal<bool>,
    pub waiting: RwSignal<Vec<Waiting>>,
    /// The question that waits for its answer.
    pub asked: RwSignal<Option<Question>>,
    /// What it runs on, as it last said it.
    pub standing: RwSignal<Standing>,
    pub earlier: RwSignal<bool>,
    /// What changed and is not drawn yet.
    changed: StoredValue<BTreeSet<usize>>,
    soon: StoredValue<Option<Timeout>, LocalStorage>,
    /// The end of the conversation is on the screen: what comes is followed.
    pub follows: RwSignal<bool>,
    /// What one writes, and did not send.
    pub draft: RwSignal<String>,
    pub end: NodeRef<html::Div>,
}

impl Heard {
    pub fn new(id: Uuid, kept: Kept, draft: RwSignal<String>) -> Self {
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
            asked: RwSignal::new(None),
            standing: RwSignal::new(Standing::default()),
            changed: StoredValue::new(BTreeSet::new()),
            soon: StoredValue::new_local(None),
            follows: RwSignal::new(true),
            draft,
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
            if self.standing.with_untracked(|it| *it != said.standing) {
                self.standing.set(said.standing.clone());
            }
            let asked = said.asked();
            if self.asked.with_untracked(|it| it.as_ref() != asked) {
                self.asked.set(asked.cloned());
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
            if let Some(content) = end.and_then(|end| end.closest(SCROLLS).ok().flatten()) {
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

    /// All that was said, from the first word: it is read again, and not drawn.
    pub async fn whole(self) -> Asked<Transcript> {
        let first = self.kept.with_value(|kept| kept.first);
        let mut all = between(0, first, read(self.id)).await?;
        let later = self.kept.try_with_value(|kept| kept.events.clone());
        all.extend(later.unwrap_or_default());
        Ok(Transcript::of(&all))
    }

    /// What was said before the first event that is known.
    pub async fn more(self) -> Asked<()> {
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
        if let Some(content) = it.closest(SCROLLS).ok().flatten() {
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

/// Whether the end of the page is on the screen.
pub fn watches(end: NodeRef<html::Div>, near: RwSignal<bool>) {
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
        options.set_root(end.closest(SCROLLS).ok().flatten().as_ref());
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

#[cfg(test)]
mod tests {
    use super::*;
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
}
