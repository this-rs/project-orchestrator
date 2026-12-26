//! What a list is looked at through is in the address: one comes back to the same list, and can send it.

use gloo_timers::callback::Timeout;
use leptos::prelude::*;
use leptos_router::NavigateOptions;
use leptos_router::hooks::{use_location, use_navigate};

use crate::api::encoded;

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
    let (go, path) = (use_navigate(), use_location().pathname);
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
        let path = path.strip_prefix(crate::nav::BASE).unwrap_or(&path);
        let at = format!("{path}?{}", query.join("&"));
        let options = NavigateOptions {
            replace: true,
            scroll: false,
            ..Default::default()
        };
        go(at.trim_end_matches('?'), options);
    });
}
