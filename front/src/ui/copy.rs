use gloo_timers::callback::Timeout;
use leptos::prelude::*;
use wasm_bindgen::prelude::*;
use web_sys::{HtmlAnchorElement, Url};

use super::Notices;
use crate::api::{self, Asked, Failure};
use crate::tr;

/// The browser keeps what is at this address, under this name.
pub async fn kept_as(at: &str, name: &str) -> Asked<()> {
    let bytes = api::file(at).await?;
    let held = Url::create_object_url_with_blob(&bytes);
    let held = held.map_err(|_| Failure::Unreachable)?;
    let link = document().create_element("a");
    if let Ok(link) = link.map(|it| it.unchecked_into::<HtmlAnchorElement>()) {
        link.set_href(&held);
        link.set_download(name);
        link.click();
    }
    // The browser has to have begun to read it.
    let let_go = move || {
        let _ = Url::revoke_object_url(&held);
    };
    Timeout::new(60_000, let_go).forget();
    Ok(())
}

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

/// What is at this address of the server, saved by the browser under this name.
pub fn saved(notices: Notices, at: String, name: String, done: Option<String>) {
    leptos::task::spawn_local(async move {
        match kept_as(&at, &name).await {
            Err(why) => notices.failed(format!("{name} — {}", why.said())),
            Ok(()) => done.into_iter().for_each(|done| notices.done(done)),
        }
    });
}
