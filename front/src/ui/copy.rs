use gloo_timers::callback::Timeout;
use leptos::prelude::*;
use wasm_bindgen::prelude::*;
use web_sys::{HtmlAnchorElement, HtmlDocument, HtmlElement, HtmlTextAreaElement, Url};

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
        let clipboard = window().navigator().clipboard();
        // Away from this computer and without https, a browser has none: a phone on the network of the server, for one.
        let is_done = match clipboard.is_undefined() {
            true => copied_by_hand(&text),
            false => {
                let written = clipboard.write_text(&text);
                wasm_bindgen_futures::JsFuture::from(written).await.is_ok()
            }
        };
        match is_done {
            true => notices.done(done),
            false => notices.failed(tr!("siteKnowledge.shared.copyFailed")),
        }
    });
}

/// As if somebody chose the text and copied it.
fn copied_by_hand(text: &str) -> bool {
    let page = document();
    let before = page
        .active_element()
        .and_then(|it| it.dyn_into::<HtmlElement>().ok());
    // What is over the page, when something is, is all that one can choose in.
    let over = page.query_selector_all("dialog[open]").ok();
    let last = over.and_then(|all| all.item(all.length().checked_sub(1)?));
    let holder = last.or_else(|| page.body().map(Into::into));
    let field = page.create_element("textarea").ok();
    let field = field.map(|it| it.unchecked_into::<HtmlTextAreaElement>());
    let (Some(holder), Some(field)) = (holder, field) else {
        return false;
    };
    field.set_value(text);
    field.set_read_only(true);
    let _ = field.set_attribute(
        "style",
        "position:fixed;inset:0 auto auto 0;opacity:0;font-size:16px",
    );
    let _ = holder.append_child(&field);
    field.select();
    let is_done = page
        .unchecked_into::<HtmlDocument>()
        .exec_command("copy")
        .unwrap_or(false);
    field.remove();
    if let Some(before) = before {
        let _ = before.focus();
    }
    is_done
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
