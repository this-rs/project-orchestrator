//! What a screen reads of the server, and reads again when it changes.

use gloo_timers::callback::Interval;
use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use this_app::convergence::{Generation, Prefix};
use uuid::Uuid;

use crate::api::{Asked, Failure};

/// What was read last, while the next comes.
#[derive(Debug, Clone, PartialEq)]
pub enum Answer<T> {
    Waiting,
    Ready(T),
    Failed(Failure),
}

/// What a list has to show. Kept apart from what is in it: while it stays the same, nothing around the rows is drawn again.
#[derive(Debug, Clone, PartialEq)]
pub enum Shape {
    Waiting,
    Failed(Failure),
    Nothing,
    Something,
}

impl Shape {
    pub fn of<T>(answer: &Answer<T>, is_nothing: impl FnOnce(&T) -> bool) -> Self {
        match answer {
            Answer::Waiting => Self::Waiting,
            Answer::Failed(why) => Self::Failed(why.clone()),
            Answer::Ready(known) if is_nothing(known) => Self::Nothing,
            Answer::Ready(_) => Self::Something,
        }
    }
}

/// Only the current request may schedule a retry. Timers of closed or replaced
/// views expire without performing a read.
#[derive(Clone, Copy, Default)]
struct Attempt {
    generation: Generation,
    retries: u8,
}

impl Attempt {
    async fn retry(current: StoredValue<Self>, mine: Generation, again: Trigger, why: &Failure) {
        if !matches!(
            why,
            Failure::Late
                | Failure::Inconsistent
                | Failure::Unreachable
                | Failure::Refused {
                    status: 408 | 429 | 500..=599,
                    ..
                }
        ) {
            return;
        }
        let Some(delay) = current.try_update_value(|a| {
            let delay = (500_u32 << a.retries.min(6)).min(30_000);
            a.retries = a.retries.saturating_add(1);
            delay
        }) else {
            return;
        };
        TimeoutFuture::new(delay).await;
        if current
            .try_get_value()
            .is_some_and(|a| a.generation == mine)
        {
            again.notify();
        }
    }
}

/// Something that is read. `Copy`, as every handle of a page.
pub struct Reading<T: Send + Sync + 'static> {
    pub state: RwSignal<Answer<T>>,
    again: Trigger,
}

impl<T: Send + Sync + 'static> Clone for Reading<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Send + Sync + 'static> Copy for Reading<T> {}

impl<T: Clone + Send + Sync + 'static> Reading<T> {
    pub fn again(&self) {
        self.again.notify();
    }

    pub fn get(&self) -> Answer<T> {
        self.state.get()
    }

    pub fn ready(&self) -> Option<T> {
        self.state.with(|state| match state {
            Answer::Ready(known) => Some(known.clone()),
            _ => None,
        })
    }

    /// The same, for whoever does not wait for it to change.
    pub fn known(&self) -> Option<T> {
        self.state.try_with_untracked(|state| match state {
            Answer::Ready(known) => Some(known.clone()),
            _ => None,
        })?
    }

    /// Changes what is shown before the server says it again.
    pub fn amend(&self, how: impl FnOnce(&mut T)) {
        self.state.update(|state| {
            if let Answer::Ready(known) = state {
                how(known);
            }
        });
    }
}

/// Reads now, then each time that something `what` looked at has changed. What was read stays on the screen meanwhile; an
/// answer that comes after the next question is not the answer to it, and is dropped.
///
/// The same answer as before says nothing to whoever shows it: what is open on the page stays open.
///
/// A failure takes the place of what was read only when there was nothing: a screen does not empty because the network
/// went away for a moment.
pub fn reading<T, F>(what: impl Fn() -> F + 'static) -> Reading<T>
where
    T: Clone + PartialEq + Send + Sync + 'static,
    F: Future<Output = Asked<T>> + 'static,
{
    let state = RwSignal::new(Answer::Waiting);
    let again = Trigger::new();
    let asked = StoredValue::new(Attempt::default());
    Effect::new(move |_| {
        again.track();
        let question = what();
        let Some(mine) = asked.try_update_value(|a| a.generation.renew()) else {
            return;
        };
        leptos::task::spawn_local(async move {
            let answer = question.await;
            if asked.try_get_value().is_none_or(|a| a.generation != mine) {
                return;
            }
            match answer {
                Ok(known) => {
                    asked.update_value(|a| a.retries = 0);
                    becomes(state, known);
                }
                Err(gone) => {
                    if !state.with_untracked(|s| matches!(s, Answer::Ready(_)))
                        || gone.is_not_found()
                    {
                        state.set(Answer::Failed(gone.clone()));
                    }
                    Attempt::retry(asked, mine, again, &gone).await;
                }
            }
        });
    });
    Reading { state, again }
}

fn becomes<T: PartialEq + Send + Sync + 'static>(state: RwSignal<Answer<T>>, known: T) {
    let known = Answer::Ready(known);
    if state.with_untracked(|before| *before != known) {
        state.set(known);
    }
}

/// What a list holds, and how much there is of it.
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
pub struct Pages<T> {
    offset: Option<usize>,
    revision: Option<String>,
    #[serde(alias = "feature_graphs")]
    pub items: Vec<T>,
    pub total: usize,
}

/// Something that a list holds.
pub trait Known {
    fn id(&self) -> Uuid;
}

/// A list that the server gives page by page. `Copy`, as [`Reading`].
pub struct Paged<T: Send + Sync + 'static> {
    pub state: RwSignal<Answer<Pages<T>>>,
    again: Trigger,
    wanted: RwSignal<usize>,
    at_once: usize,
    /// The next page comes, or did not.
    pub coming: RwSignal<Option<Result<(), Failure>>>,
}

impl<T: Send + Sync + 'static> Clone for Paged<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Send + Sync + 'static> Copy for Paged<T> {}

impl<T: Known + Clone + Send + Sync + 'static> Paged<T> {
    pub fn again(&self) {
        self.again.notify();
    }

    pub fn more(&self) {
        if matches!(self.coming.get_untracked(), Some(Ok(()))) {
            return;
        }
        let shown = self.state.with_untracked(|answer| match answer {
            Answer::Ready(pages) if pages.items.len() < pages.total => Some(pages.items.len()),
            _ => None,
        });
        if let Some(shown) = shown {
            self.coming.set(Some(Ok(())));
            self.wanted.set(shown.saturating_add(self.at_once));
        }
    }

    /// The ids of what is shown, in order.
    pub fn ids(&self) -> Vec<Uuid> {
        self.state.with(|state| match state {
            Answer::Ready(pages) => pages.items.iter().map(Known::id).collect(),
            _ => Vec::new(),
        })
    }

    /// One of those that are shown.
    pub fn one(&self, id: Uuid) -> Option<T> {
        self.state.with_untracked(|state| match state {
            Answer::Ready(pages) => pages.items.iter().find(|it| it.id() == id).cloned(),
            _ => None,
        })
    }

    pub fn total(&self) -> Option<usize> {
        self.state.with(|state| match state {
            Answer::Ready(pages) => Some(pages.total),
            _ => None,
        })
    }

    /// Changes one that is shown before the server says it again.
    pub fn amend(&self, id: Uuid, how: impl FnOnce(&mut T)) {
        self.state.update(|state| {
            if let Answer::Ready(pages) = state
                && let Some(one) = pages.items.iter_mut().find(|it| it.id() == id)
            {
                how(one);
            }
        });
    }
}

/// How many the server gives at once, at most.
const LARGEST_PAGE: usize = 100;

/// Reads the first page, then the next ones when [`Paged::more`] asks for them. `what` says how a page is asked: it is
/// called again when something that it looked at has changed, and as much as was shown is read again.
pub fn paged<T, A, F>(at_once: usize, what: impl Fn() -> A + 'static) -> Paged<T>
where
    T: Known + Clone + PartialEq + Send + Sync + 'static,
    A: Fn(usize, usize) -> F + Clone + 'static,
    F: Future<Output = Asked<Pages<T>>> + 'static,
{
    let paged = Paged {
        state: RwSignal::new(Answer::Waiting),
        again: Trigger::new(),
        wanted: RwSignal::new(at_once),
        at_once,
        coming: RwSignal::new(None),
    };
    let (state, coming, again) = (paged.state, paged.coming, paged.again);
    let asked = StoredValue::new(Attempt::default());
    // One writer for both “more” and invalidations. Keep the requested depth
    // even if the invalidation races a pending extension of the window.
    Effect::new(move |_| {
        again.track();
        let wanted = paged.wanted.get();
        let ask = what();
        let Some(mine) = asked.try_update_value(|a| a.generation.renew()) else {
            return;
        };
        leptos::task::spawn_local(async move {
            let current = move || asked.try_get_value().is_some_and(|a| a.generation == mine);
            let read = until(wanted, ask, current).await;
            if !current() {
                return;
            }
            match read {
                Ok(pages) => {
                    asked.update_value(|a| a.retries = 0);
                    becomes(state, pages);
                    coming.set(None);
                }
                Err(gone) => {
                    if !state.with_untracked(|s| matches!(s, Answer::Ready(_))) {
                        state.set(Answer::Failed(gone.clone()));
                    }
                    coming.set(Some(Err(gone.clone())));
                    Attempt::retry(asked, mine, again, &gone).await;
                }
            }
        });
    });
    paged
}

pub(crate) async fn until<T: Known, F: Future<Output = Asked<Pages<T>>>>(
    wanted: usize,
    ask: impl Fn(usize, usize) -> F,
    current: impl Fn() -> bool,
) -> Asked<Pages<T>> {
    let mut prefix = Prefix::new(wanted);
    let mut revision = None;
    while !prefix.complete() {
        if !current() {
            return Err(Failure::Late);
        }
        let before = prefix.offset();
        let limit = (wanted - before).min(LARGEST_PAGE);
        let page = ask(before, limit).await?;
        if page.items.len() > limit {
            return Err(Failure::Inconsistent);
        }
        revision = page.revision;
        prefix = prefix
            .append(
                page.offset.unwrap_or(before),
                page.items,
                page.total,
                revision.clone(),
                Known::id,
            )
            .map_err(|_| Failure::Inconsistent)?;
    }
    let (items, total) = prefix.finish().ok_or(Failure::Inconsistent)?;
    Ok(Pages {
        items,
        total,
        offset: Some(0),
        revision,
    })
}

/// Asks again every so often, while somebody looks: for what the server says no event of.
pub fn again_every(ms: u32, asks: impl Fn() + 'static) {
    let every = Interval::new(ms, move || {
        if !document().hidden() {
            asks();
        }
    });
    // It goes with whoever asked for it.
    StoredValue::new_local(every);
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    use super::*;

    impl Known for u128 {
        fn id(&self) -> Uuid {
            Uuid::from_u128(*self)
        }
    }

    /// A list of `total`, on which nothing waits.
    fn read(wanted: usize, total: usize) -> (Pages<u128>, Vec<(usize, usize)>) {
        let asked = RefCell::new(Vec::new());
        let reading = until(
            wanted,
            |offset, limit| {
                asked.borrow_mut().push((offset, limit));
                let items = (offset..total).take(limit).map(|n| n as u128).collect();
                async move {
                    Ok(Pages {
                        items,
                        total,
                        offset: Some(offset),
                        revision: None,
                    })
                }
            },
            || true,
        );
        let read = match pin!(reading).poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Ready(read) => read.unwrap(),
            Poll::Pending => panic!("it waits"),
        };
        (read, asked.into_inner())
    }

    #[test]
    fn as_much_as_was_shown_is_read_again() {
        let (all, asked) = read(50, 230);
        assert_eq!((all.items.len(), all.total), (50, 230));
        assert_eq!(asked, [(0, 50)]);
        let (all, asked) = read(250, 230);
        assert_eq!(all.items.len(), 230);
        assert_eq!(asked, [(0, 100), (100, 100), (200, 50)]);
        assert_eq!(read(50, 0).1, [(0, 50)]);
    }

    #[test]
    fn all_pages_are_bounded_and_changes_without_a_revision_still_fail_closed() {
        let (all, asked) = read(usize::MAX, 201);
        assert_eq!(all.items.len(), 201);
        assert_eq!(asked, [(0, 100), (100, 100), (200, 100)]);
        for (next_offset, next_items, total) in [
            (100, vec![100], 102), // insertion between reads
            (100, vec![99], 101),  // same count, duplicate across pages
            (99, vec![100], 101),  // wrong offset
            (100, vec![], 101),    // missing tail
        ] {
            let reading = until(
                usize::MAX,
                |offset, _| {
                    let page = if offset == 0 {
                        Pages {
                            offset: Some(0),
                            items: (0..100u128).collect(),
                            total: 101,
                            revision: None,
                        }
                    } else {
                        Pages {
                            offset: Some(next_offset),
                            items: next_items.clone(),
                            total,
                            revision: None,
                        }
                    };
                    async move { Ok(page) }
                },
                || true,
            );
            let result = pin!(reading).poll(&mut Context::from_waker(Waker::noop()));
            assert_eq!(result, Poll::Ready(Err(Failure::Inconsistent)));
        }
    }

    #[test]
    fn rejects_a_torn_read_instead_of_showing_a_partial_result() {
        let reading = until(
            150,
            |offset, limit| async move {
                Ok(Pages {
                    items: (offset..offset + limit).map(|id| id as u128).collect(),
                    total: 150,
                    offset: Some(offset),
                    revision: Some(offset.to_string()),
                })
            },
            || true,
        );
        let read = pin!(reading).poll(&mut Context::from_waker(Waker::noop()));
        assert_eq!(read, Poll::Ready(Err(Failure::Inconsistent)));
    }
}
