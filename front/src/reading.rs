//! What a screen reads of the server, and reads again when it changes.

use leptos::prelude::*;

use crate::api::{Asked, Failure};

/// What was read last, while the next comes.
#[derive(Debug, Clone, PartialEq)]
pub enum Answer<T> {
    Waiting,
    Ready(T),
    Failed(Failure),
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
/// A failure takes the place of what was read only when there was nothing: a screen does not empty because the network
/// went away for a moment.
pub fn reading<T, F>(what: impl Fn() -> F + 'static) -> Reading<T>
where
    T: Clone + Send + Sync + 'static,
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
                Ok(known) => state.set(Answer::Ready(known)),
                Err(gone) if !had || gone.is_not_found() => state.set(Answer::Failed(gone)),
                Err(_) => {}
            }
        });
    });
    Reading { state, again }
}
