//! A conversation while it is on the screen: what was kept of it, read from its end, and what is told since.
//!
//! What is kept is read a page at a time. The line ([`crate::talk::line`]) says what comes after it, as it happens.

use std::collections::{BTreeSet, HashMap};

use gloo_net::http::Method;
use gloo_timers::callback::Timeout;
use leptos::html;
use leptos::prelude::*;
use po_contract::conversations::{
    BesideTask, BesideTasks, HistoryEvent, HistoryPage, Reply, Statement, Waiting,
};
use uuid::Uuid;
use wasm_bindgen::prelude::*;
use web_sys::{IntersectionObserver, IntersectionObserverEntry, IntersectionObserverInit};

use super::at;
use super::beside::now_ms;
use crate::api::{self, Asked, Failure};
use crate::talk::beside::Under;
use crate::talk::line::Listens;
use crate::talk::message::Message;
use crate::talk::transcript::{
    Hold, Outage, Piece, Question, Standing, Transcript, Turn, Voice, remembers,
};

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

impl Kept {
    pub fn events(self) -> Vec<HistoryEvent> {
        self.events
    }
}

/// The events of `from..to`, in order: their ranks only grow.
pub async fn between<F: Future<Output = Asked<HistoryPage>>>(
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

/// A message that somebody looked for, as the search says it.
#[derive(Debug, Clone, PartialEq)]
pub struct Sought {
    /// Milliseconds since the epoch.
    pub at: i64,
    pub voice: Voice,
    /// Some of its words, cut at both ends.
    pub words: String,
}

impl Sought {
    /// Its turn: the one that has these words, the nearest in time when several have them, or when none has.
    fn turn<'a>(&self, turns: &'a [Turn]) -> Option<&'a Turn> {
        let plain = |text: &str| text.split_whitespace().collect::<Vec<_>>().join(" ");
        let cut = |it: char| it == '…' || it == '.' || it.is_whitespace();
        let words = plain(self.words.trim_matches(cut));
        let has_them = |turn: &&Turn| {
            !words.is_empty()
                && turn.pieces.iter().any(|it| match &**it {
                    Piece::Text { said, .. } => plain(said).contains(&words),
                    _ => false,
                })
        };
        let far = |turn: &&Turn| turn.at.map_or(i64::MAX, |at| (at - self.at).abs());
        let mine = || turns.iter().filter(|it| it.voice == self.voice);
        let known = mine().filter(has_them).min_by_key(far);
        known
            .or_else(|| mine().min_by_key(far))
            .or_else(|| turns.iter().min_by_key(far))
    }
}

/// Those around a time: the server finds where they are.
async fn around(id: Uuid, at_ms: i64) -> Asked<Kept> {
    let seconds = at_ms as f64 / 1_000.0;
    let path = format!("{}/messages?around={seconds}&limit={AT_ONCE}", at(id));
    let page = api::get::<HistoryPage>(&path).await?;
    Ok(Kept {
        first: page.offset,
        events: page.messages,
    })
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
    /// A part of it that is far from its end, while one reads there. The rest goes on, and is not drawn.
    passage: StoredValue<Option<Kept>>,
    pub away: RwSignal<bool>,
    /// The turn that one came for.
    pub found: RwSignal<Option<i64>>,
    /// The line says what was before: it is drawn once it is all there.
    joins: StoredValue<bool>,
    pub turns: RwSignal<Vec<(i64, ArcRwSignal<Turn>)>>,
    pub works: RwSignal<bool>,
    pub waiting: RwSignal<Vec<Waiting>>,
    /// The question that waits for its answer.
    pub asked: RwSignal<Option<Question>>,
    /// What the turn under way waits for.
    pub held: RwSignal<Option<Hold>>,
    /// What was said is being made shorter.
    pub compacts: RwSignal<bool>,
    /// The engines that answer nobody now.
    pub outages: RwSignal<Vec<Outage>>,
    /// A secret is asked for, or is not any more: the safe has the list.
    pub secrets: Trigger,
    /// What it runs on, as it last said it.
    pub standing: RwSignal<Standing>,
    /// The commands and the monitors that run now. None: nobody said.
    pub runs: RwSignal<Option<Vec<BesideTask>>>,
    /// The agents and the workflows that go on.
    pub under: RwSignal<Vec<Under>>,
    /// The call that one wants to see: it is unfolded, and brought on the screen.
    pub shows: RwSignal<Option<String>>,
    pub earlier: RwSignal<bool>,
    /// What changed and is not drawn yet.
    changed: StoredValue<BTreeSet<usize>>,
    /// More of it was said, or read.
    pub tells: Trigger,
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
            passage: StoredValue::new(None),
            away: RwSignal::new(false),
            found: RwSignal::new(None),
            joins: StoredValue::new(false),
            turns: RwSignal::new(Vec::new()),
            works: RwSignal::new(false),
            waiting: RwSignal::new(Vec::new()),
            asked: RwSignal::new(None),
            held: RwSignal::new(None),
            compacts: RwSignal::new(false),
            outages: RwSignal::new(Vec::new()),
            secrets: Trigger::new(),
            standing: RwSignal::new(Standing::default()),
            runs: RwSignal::new(None),
            under: RwSignal::new(Vec::new()),
            shows: RwSignal::new(None),
            changed: StoredValue::new(BTreeSet::new()),
            tells: Trigger::new(),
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
        let passage = self.passage.with_value(|it| {
            let it = it.as_ref()?;
            Some((it.first, Transcript::of(&it.events)))
        });
        let drawn = |said: &Transcript| {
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
        };
        let now = match &passage {
            Some((_, passage)) => drawn(passage),
            None => self.said.with_value(drawn),
        };
        let first = match &passage {
            Some((first, _)) => *first,
            None => self.kept.with_value(|kept| kept.first),
        };
        self.changed.update_value(BTreeSet::clear);
        self.tells.notify();
        self.turns.set(now);
        self.earlier.set(first > 0);
        if self.away.get_untracked() != passage.is_some() {
            self.away.set(passage.is_some());
        }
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
            // The last word is that of the line, whatever was read before it.
            if said.runs.is_some() && self.runs.with_untracked(|it| *it != said.runs) {
                self.runs.set(said.runs.clone());
            }
            let under = said.under_way();
            if self.under.with_untracked(|it| *it != under) {
                self.under.set(under);
            }
            if self.held.with_untracked(|it| it.as_ref() != said.held()) {
                self.held.set(said.held().cloned());
            }
            if self.compacts.get_untracked() != said.compacts {
                self.compacts.set(said.compacts);
            }
            if self.outages.with_untracked(|it| *it != said.outages) {
                self.outages.set(said.outages.clone());
            }
            let asked = said.asked();
            if self.asked.with_untracked(|it| it.as_ref() != asked) {
                self.asked.set(asked.cloned());
            }
        });
    }

    /// Those that run already: the line only says it when it changes.
    pub async fn asks_what_runs(self) {
        let read = api::get::<BesideTasks>(&format!("{}/background-tasks", at(self.id))).await;
        // Nobody follows them on a server that has no engine: it is not said, and nothing is guessed from it.
        if let Ok(read) = read
            && self.runs.try_with_untracked(Option::is_none) == Some(true)
        {
            self.runs.set(Some(read.tasks));
        }
    }

    /// How many events come before what is read of it.
    pub fn first(self) -> usize {
        self.kept.with_value(|kept| kept.first)
    }

    /// What is read of it, then what was told since and is kept nowhere yet. None: nobody reads it any more.
    pub fn with_events<T>(
        self,
        reads: impl FnOnce(&[HistoryEvent], &[HistoryEvent]) -> T,
    ) -> Option<T> {
        let read = self
            .kept
            .try_with_value(|kept| self.told.try_with_value(|told| reads(&kept.events, told)));
        read.flatten()
    }

    /// Whether the call is in what is read of the conversation.
    pub fn has(self, call: &str) -> bool {
        let turn = self.said.try_with_value(|said| said.turn_of(call));
        turn.flatten().is_some()
    }

    pub fn name_of(self, call: &str) -> Option<String> {
        let name = self.said.try_with_value(|said| said.name_of(call));
        name.flatten()
    }

    /// Brings a call on the screen, wherever one reads.
    pub fn shows_it(self, call: String) {
        if self.away.get_untracked() {
            self.goes_to_the_end();
        }
        self.follows.set(false);
        self.shows.set(Some(call));
    }

    fn draws(&self) {
        let changed = self
            .changed
            .try_update_value(std::mem::take)
            .unwrap_or_default();
        self.tells.notify();
        // One reads something else: all of it is drawn when one comes back.
        if self.away.get_untracked() {
            return self.tells_state();
        }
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

    /// Sends the last message again, with what it was sent with.
    pub async fn says_again(self) -> Asked<()> {
        let last = self.said.try_with_value(|said| {
            let all = said.turns.iter().rev();
            let mut all = all.filter(|it| it.voice == Voice::Person);
            all.next()?.pieces.iter().find_map(|it| match &**it {
                Piece::Text { said, .. } => Some(Message::of(said)),
                _ => None,
            })
        });
        let Some(last) = last.flatten() else {
            return Ok(());
        };
        let files = last.files.iter().filter_map(|it| it.id.parse().ok());
        let files: Vec<Uuid> = files.collect();
        let with = Reply {
            content: &last.text,
            attachments: &files,
            refs: &last.points,
        };
        let path = format!("{}/messages", at(self.id));
        api::change(Method::POST, &path, Some(&with)).await
    }

    /// All that was said, from the first word: it is read again, and not drawn.
    pub async fn whole(self) -> Asked<Transcript> {
        let first = self.kept.with_value(|kept| kept.first);
        let mut all = between(0, first, read(self.id)).await?;
        let later = self.kept.try_with_value(|kept| kept.events.clone());
        all.extend(later.unwrap_or_default());
        Ok(Transcript::of(&all))
    }

    /// What was said before the first event that is shown.
    pub async fn more(self) -> Asked<()> {
        let away = self.away.get_untracked();
        let to = match self.passage.with_value(|it| it.as_ref().map(|it| it.first)) {
            Some(first) => first,
            None => self.kept.with_value(|kept| kept.first),
        };
        let from = to.saturating_sub(AT_ONCE);
        let before = between(from, to, read(self.id)).await?;
        // The first one can be the end of a turn whose start comes now: it is another one then.
        let first_shown = self
            .turns
            .try_with_untracked(|all| all.get(1).or(all.first()).map(|it| it.0));
        let Some(first_shown) = first_shown else {
            return Ok(());
        };
        // One went somewhere else meanwhile.
        if self.away.get_untracked() != away {
            return Ok(());
        }
        let grows = |kept: &mut Kept| {
            kept.first = from;
            kept.events.splice(0..0, before);
        };
        match away {
            true => self.passage.update_value(|it| {
                if let Some(it) = it.as_mut().filter(|it| it.first == to) {
                    grows(it);
                }
            }),
            false => {
                self.kept.update_value(grows);
                self.puts_together();
            }
        }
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

#[derive(Debug, Clone, Copy, PartialEq)]
enum Meets {
    /// There is something between them.
    Not,
    Now,
}

/// Puts what was read before what is kept, when nothing is between them: what is in both is there once.
fn joins(before: &mut Kept, kept: &mut Kept) -> Meets {
    if before.first + before.events.len() < kept.first {
        return Meets::Not;
    }
    before
        .events
        .truncate(kept.first.saturating_sub(before.first));
    if before.first < kept.first {
        kept.first = before.first;
        kept.events.splice(0..0, std::mem::take(&mut before.events));
    }
    Meets::Now
}

impl Heard {
    /// What is on the screen has this time.
    fn holds(self, at_ms: i64) -> bool {
        let has = |kept: &Kept, to_the_end: bool| {
            let ms = |it: &HistoryEvent| it.created_at.map(|it| (it * 1_000.0) as i64);
            let first = kept.events.first().and_then(ms);
            let last = kept.events.last().and_then(ms);
            first.is_some_and(|it| it <= at_ms)
                && (to_the_end || last.is_some_and(|it| at_ms <= it))
        };
        self.passage.with_value(|it| match it {
            Some(passage) => has(passage, false),
            None => self.kept.with_value(|kept| has(kept, true)),
        })
    }

    /// Shows a message, wherever it is. One that is far from the end is shown with what is around it, and what is told
    /// meanwhile waits: the end is there again as soon as one asks for it, or gets to it.
    pub async fn goes_to(self, to: Sought) -> Asked<()> {
        self.follows.set(false);
        if !self.holds(to.at) {
            let mut before = around(self.id, to.at).await?;
            // The end was on the screen until now.
            self.follows.set(false);
            let met = self.kept.try_update_value(|kept| joins(&mut before, kept));
            match met {
                None => return Ok(()),
                Some(Meets::Now) => {
                    self.passage.set_value(None);
                    self.puts_together();
                }
                Some(Meets::Not) => self.passage.set_value(Some(before)),
            }
            self.draws_all();
        }
        let turn = self.turns.with_untracked(|all| {
            let turns: Vec<Turn> = all.iter().map(|it| it.1.get_untracked()).collect();
            to.turn(&turns).map(|it| it.key)
        });
        self.found.set(turn);
        if let Some(turn) = turn {
            // It is drawn after this, and then what it holds.
            request_animation_frame(move || {
                request_animation_frame(move || {
                    let it = document().get_element_by_id(&format!("turn-{turn}"));
                    if let Some(it) = it {
                        it.scroll_into_view();
                    }
                });
            });
        }
        Ok(())
    }

    /// What comes after the passage that one reads.
    pub async fn later(self) -> Asked<()> {
        let from = self.passage.with_value(|it| {
            let it = it.as_ref()?;
            Some(it.first + it.events.len())
        });
        let Some(from) = from else { return Ok(()) };
        let to = self.kept.with_value(|kept| kept.first).min(from + AT_ONCE);
        let next = between(from, to, read(self.id)).await?;
        let last_shown = self
            .turns
            .try_with_untracked(|all| all.last().map(|it| it.0));
        let Some(last_shown) = last_shown else {
            return Ok(());
        };
        let passage = self.passage.try_update_value(|it| {
            it.as_mut()?.events.extend(next);
            it.take()
        });
        let Some(mut passage) = passage.flatten() else {
            return Ok(());
        };
        let met = self.kept.try_update_value(|kept| joins(&mut passage, kept));
        match met {
            Some(Meets::Now) => self.puts_together(),
            _ => self.passage.set_value(Some(passage)),
        }
        stays(last_shown.map(|key| format!("turn-{key}")), || {
            self.draws_all()
        });
        Ok(())
    }

    /// Back to what is said now.
    pub fn goes_to_the_end(self) {
        if self.away.get_untracked() {
            self.passage.set_value(None);
            self.draws_all();
        }
        self.found.set(None);
        self.to_the_end();
    }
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
        // What was asked for while the line was cut was told to nobody.
        self.secrets.notify();
        self.puts_together();
    }

    fn hears(&self, mut said: HistoryEvent) {
        if self.told.is_disposed() {
            return;
        }
        // What is told now does not say when: the server dates what it keeps.
        said.created_at
            .get_or_insert_with(|| now_ms() as f64 / 1_000.0);
        if matches!(
            said.event,
            Statement::SecretRequest { .. } | Statement::SecretRequestResolved { .. }
        ) {
            self.secrets.notify();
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

/// What comes is followed for as long as the end of the page is on the screen. That of a passage is the end of nothing.
pub fn watches(heard: Heard) {
    let end = heard.end;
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
            if let Some(is_near) = is_near
                && let Some(away) = heard.away.try_get_untracked()
            {
                heard.follows.set(is_near && !away);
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

    #[test]
    fn a_passage_meets_what_is_kept_when_nothing_is_between_them() {
        let kept = |first: usize, to: usize| Kept {
            first,
            events: page(first, to - first, to).messages,
        };
        let ranks = |it: &Kept| it.events.iter().map(|it| it.seq).collect::<Vec<_>>();
        // Far from it.
        let (mut before, mut last) = (kept(10, 20), kept(30, 40));
        assert_eq!(joins(&mut before, &mut last), Meets::Not);
        assert_eq!((last.first, before.events.len()), (30, 10));
        // Next to it, over it, and in it.
        for (from, to) in [(20, 30), (20, 35), (32, 38)] {
            let (mut before, mut last) = (kept(from, to), kept(30, 40));
            assert_eq!(joins(&mut before, &mut last), Meets::Now);
            assert_eq!(last.first, from.min(30));
            let all: Vec<i64> = (last.first as i64 + 1..=40).collect();
            assert_eq!(ranks(&last), all);
        }
    }

    #[test]
    fn the_message_that_one_looked_for_is_the_one_with_its_words() {
        let said = |key: i64, voice: Voice, at: i64, said: &str| Turn {
            key,
            voice,
            at: Some(at),
            pieces: vec![std::sync::Arc::new(Piece::Text {
                said: said.into(),
                draft: false,
            })],
            known: vec![],
            end: None,
        };
        let turns = [
            said(1, Voice::Person, 1_000, "the plan\n of the week"),
            said(2, Voice::Assistant, 2_000, "the plan is there"),
            said(3, Voice::Person, 9_000, "the plan again"),
        ];
        let key = |at: i64, voice: Voice, words: &str| {
            let to = Sought {
                at,
                voice,
                words: words.into(),
            };
            to.turn(&turns).map(|it| it.key)
        };
        assert_eq!(key(8_000, Voice::Person, "…plan of the…"), Some(1));
        assert_eq!(key(1_000, Voice::Assistant, "the plan"), Some(2));
        assert_eq!(key(8_000, Voice::Person, "the plan"), Some(3));
        // Its words are not there: the nearest one of the same voice.
        assert_eq!(key(1_500, Voice::Person, "nothing like it"), Some(1));
        let none = Sought {
            at: 0,
            voice: Voice::Person,
            words: String::new(),
        };
        assert!(none.turn(&[]).is_none());
    }
}
