use leptos::html;
use leptos::prelude::*;
use this_ui::views::{markdown::markdown, markdown_click};

use crate::tr;

/// The one word that `this-ui` writes in a text, in French whatever the language. What somebody wrote is escaped: it can
/// hold no such mark, and no tag.
const COPY: &str = r#"aria-label="Copier le bloc de code">Copier</button>"#;

fn drawn(text: &str) -> String {
    let copy = tr!("siteChat.providerState.copy");
    let drawn = markdown(text).replace(COPY, &format!(">{copy}</button>"));
    // A list goes the way of its own words, with its marks.
    drawn
        .replace("<ul>", r#"<ul dir="auto">"#)
        .replace("<ol", r#"<ol dir="auto""#)
}

/// A text that somebody wrote, with its Markdown: that of `this-ui`, where no HTML of the text is ever alive. A long one is
/// folded until it is asked for.
#[component]
pub fn Prose(#[prop(into)] text: Signal<String>) -> impl IntoView {
    /// The height, in pixels, past which it is folded (`.po-prose--folded`).
    const TALL: i32 = 320;
    let body = NodeRef::<html::Div>::new();
    let (is_tall, unfolded) = (RwSignal::new(false), RwSignal::new(false));
    Effect::new(move |_| {
        text.track();
        if let Some(body) = body.get() {
            is_tall.set(body.scroll_height() > TALL);
        }
    });
    let folded = move || is_tall.get() && !unfolded.get();
    view! {
        <div node_ref=body class="po-prose vw-message-body" class=("po-prose--folded", folded)
            inner_html=move || drawn(&text.read())
            on:click:capture=|event| markdown_click(None, event)></div>
        <Show when=move || is_tall.get()>
            <button type="button" class="po-link" aria-expanded=move || unfolded.get().to_string()
                on:click=move |_| unfolded.update(|it| *it = !*it)>
                {move || if unfolded.get() { tr!("ui.showLess") } else { tr!("ui.showMore") }}
            </button>
        </Show>
    }
}

/// A text of a conversation: all of it, as it comes.
#[component]
pub fn Written(#[prop(into)] text: Signal<String>) -> impl IntoView {
    view! {
        <div class="po-prose vw-message-body" inner_html=move || drawn(&text.read())
            on:click:capture=|event| markdown_click(None, event)></div>
    }
}
