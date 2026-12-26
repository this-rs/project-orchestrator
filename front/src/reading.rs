//! What a screen reads of the server, and reads again when it changes.

use leptos::prelude::*;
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
    let asked = StoredValue::new(0_u64);
    Effect::new(move |_| {
        again.track();
        let question = what();
        asked.update_value(|n| *n += 1);
        let mine = asked.get_value();
        leptos::task::spawn_local(async move {
            let answer = question.await;
            // The page may be gone.
            if asked.try_get_value() != Some(mine) {
                return;
            }
            let had = matches!(state.get_untracked(), Answer::Ready(_));
            match answer {
                Ok(known) => becomes(state, known),
                Err(gone) if !had || gone.is_not_found() => state.set(Answer::Failed(gone)),
                Err(_) => {}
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
#[derive(Debug, Clone, PartialEq)]
pub struct Pages<T> {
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
    more: Trigger,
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
        self.more.notify();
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
        more: Trigger::new(),
        coming: RwSignal::new(None),
    };
    let (state, coming) = (paged.state, paged.coming);
    let asked = StoredValue::new(0_u64);
    let asks = StoredValue::new_local(None::<A>);
    let shown = move || {
        state.with_untracked(|state| match state {
            Answer::Ready(pages) => pages.items.len(),
            _ => 0,
        })
    };
    Effect::new(move |_| {
        paged.again.track();
        let ask = what();
        asks.set_value(Some(ask.clone()));
        asked.update_value(|n| *n += 1);
        let (mine, wanted) = (asked.get_value(), shown().max(at_once));
        leptos::task::spawn_local(async move {
            let read = until(wanted, ask).await;
            // The page may be gone.
            if asked.try_get_value() != Some(mine) {
                return;
            }
            coming.set(None);
            match read {
                Ok(pages) => becomes(state, pages),
                Err(gone) if !matches!(state.get_untracked(), Answer::Ready(_)) => {
                    state.set(Answer::Failed(gone));
                }
                Err(_) => {}
            }
        });
    });
    Effect::new(move |before: Option<()>| {
        paged.more.track();
        let comes = matches!(coming.get_untracked(), Some(Ok(())));
        let Some(ask) = asks.get_value().filter(|_| before.is_some() && !comes) else {
            return;
        };
        coming.set(Some(Ok(())));
        let mine = asked.get_value();
        leptos::task::spawn_local(async move {
            let read = ask(shown(), at_once).await;
            if asked.try_get_value() != Some(mine) {
                return;
            }
            match read {
                Ok(next) => {
                    state.update(|state| {
                        if let Answer::Ready(pages) = state {
                            join(pages, next);
                        }
                    });
                    coming.set(None);
                }
                Err(gone) => coming.set(Some(Err(gone))),
            }
        });
    });
    paged
}

async fn until<T: Known, F: Future<Output = Asked<Pages<T>>>>(
    wanted: usize,
    ask: impl Fn(usize, usize) -> F,
) -> Asked<Pages<T>> {
    let mut all = ask(0, wanted.min(LARGEST_PAGE)).await?;
    while all.items.len() < wanted.min(all.total) {
        let (before, left) = (all.items.len(), wanted - all.items.len());
        join(&mut all, ask(before, left.min(LARGEST_PAGE)).await?);
        // It shrank meanwhile.
        if all.items.len() == before {
            break;
        }
    }
    Ok(all)
}

/// Something was written since the page before: what came down from it comes again, and is not shown twice.
fn join<T: Known>(pages: &mut Pages<T>, next: Pages<T>) {
    let new = |it: &T| !pages.items.iter().any(|known| known.id() == it.id());
    let new: Vec<T> = next.items.into_iter().filter(new).collect();
    pages.items.extend(new);
    pages.total = next.total;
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
        let reading = until(wanted, |offset, limit| {
            asked.borrow_mut().push((offset, limit));
            let items = (offset..total).take(limit).map(|n| n as u128).collect();
            async move { Ok(Pages { items, total }) }
        });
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
    fn what_comes_twice_is_shown_once() {
        let mut pages = Pages {
            items: vec![1_u128, 2, 3],
            total: 5,
        };
        let next = Pages {
            items: vec![3, 4, 5],
            total: 6,
        };
        join(&mut pages, next);
        assert_eq!((pages.items, pages.total), (vec![1, 2, 3, 4, 5], 6));
    }
}
