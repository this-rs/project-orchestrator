use leptos::prelude::*;

use super::Notices;
use crate::tr;

/// Puts a text where one pastes from, and says so.
pub fn copied(notices: Notices, text: String, done: String) {
    leptos::task::spawn_local(async move {
        let written = window().navigator().clipboard().write_text(&text);
        match wasm_bindgen_futures::JsFuture::from(written).await {
            Ok(_) => notices.done(done),
            Err(_) => notices.failed(tr!("siteKnowledge.shared.copyFailed")),
        }
    });
}
