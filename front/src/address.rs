//! What a list is looked at through is in the address: one comes back to the same list, and can send it.

use gloo_timers::callback::Timeout;
use leptos::prelude::*;
use leptos_router::NavigateOptions;
use leptos_router::hooks::{use_location, use_navigate};

use crate::api::encoded;
use crate::chat;
use crate::nav::within;

/// The words are looked for once one stops typing.
const TYPING_MS: u32 = 300;

/// What is typed becomes what is looked for, a little later.
pub fn settle(typed: RwSignal<String>, looked_for: RwSignal<String>) {
    let waits = StoredValue::new_local(None::<Timeout>);
    Effect::new(move |before: Option<()>| {
        let words = typed.get();
        if before.is_some() {
            let later = Timeout::new(TYPING_MS, move || {
                looked_for.try_set(words);
            });
            waits.set_value(Some(later));
        }
    });
}

/// Writes what is not empty in the address, in the place of what was there.
pub fn keep<const N: usize>(what: [(&'static str, RwSignal<String>); N]) {
    let (go, here) = (use_navigate(), use_location());
    let (path, search) = (here.pathname, here.search);
    Effect::new(move |before: Option<()>| {
        let query: Vec<String> = what
            .iter()
            .filter(|(_, value)| !value.read().is_empty())
            .map(|(name, value)| format!("{name}={}", encoded(&value.read())))
            .collect();
        if before.is_none() {
            return;
        }
        let path = path.get_untracked();
        // What the chat says there is not ours.
        let (id, view) = chat::asked(&search.get_untracked());
        let query = chat::with(&query.join("&"), id, view);
        let at = format!("{}{query}", within(&path));
        let options = NavigateOptions {
            replace: true,
            scroll: false,
            ..Default::default()
        };
        go(&at, options);
    });
}
