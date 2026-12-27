use leptos::html;
use leptos::prelude::*;
use this_ui::views::{markdown::markdown, markdown_click};

use crate::talk::code;
use crate::tr;

/// The one word that `this-ui` writes in a text, in French whatever the language. What somebody wrote is escaped: it can
/// hold no such mark, and no tag.
const COPY: &str = r#"aria-label="Copier le bloc de code">Copier</button>"#;

fn drawn(text: &str) -> String {
    let copy = tr!("siteChat.providerState.copy");
    let drawn = markdown(text).replace(COPY, &format!(">{copy}</button>"));
    // A list goes the way of its own words, with its marks.
    let drawn = drawn
        .replace("<ul>", r#"<ul dir="auto">"#)
        .replace("<ol", r#"<ol dir="auto""#);
    coloured(&drawn)
}

/// The blocks of code in the colours of their language, from left to right whatever the language of the text around.
fn coloured(html: &str) -> String {
    const OPENS: &str = "<pre><code";
    const CLOSES: &str = "</code></pre>";
    let mut out = String::with_capacity(html.len() * 2);
    let mut rest = html;
    while let Some(at) = rest.find(OPENS) {
        out.push_str(&rest[..at]);
        let block = &rest[at + OPENS.len()..];
        // What is not written as expected is left as it is.
        let read = block.find('>').and_then(|open| {
            let close = block.find(CLOSES)?;
            (open < close).then_some((open, close))
        });
        let Some((open, close)) = read else {
            out.push_str(&rest[at..]);
            return out;
        };
        let class = block[..open].trim();
        let language = class.strip_prefix("class=\"language-");
        let language = language.map_or("", |it| it.trim_end_matches('"'));
        out.push_str("<pre dir=\"ltr\"><code>");
        out.push_str(&code::html(language, &unescaped(&block[open + 1..close])));
        out.push_str(CLOSES);
        rest = &block[close + CLOSES.len()..];
    }
    out.push_str(rest);
    out
}

/// The text that was written, before its marks were escaped: `&` is the last to come back.
fn unescaped(html: &str) -> String {
    let marks = [
        ("&lt;", "<"),
        ("&gt;", ">"),
        ("&quot;", "\""),
        ("&#39;", "'"),
        ("&#x27;", "'"),
        ("&amp;", "&"),
    ];
    let one = |said: String, (from, to): (&str, &str)| said.replace(from, to);
    marks.into_iter().fold(html.to_string(), one)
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

/// What is done with a text once it is drawn, by who knows more of it than its words.
#[derive(Clone, Copy)]
pub struct Rewrites(StoredValue<Rewriting>);

type Rewriting = Box<dyn Fn(String) -> String + Send + Sync>;

impl Rewrites {
    pub fn new(with: impl Fn(String) -> String + Send + Sync + 'static) -> Self {
        Self(StoredValue::new(Box::new(with)))
    }
}

/// A text of a conversation: all of it, as it comes.
#[component]
pub fn Written(
    #[prop(into)] text: Signal<String>,
    #[prop(optional_no_strip)] then: Option<Rewrites>,
) -> impl IntoView {
    let drawn = move || {
        let html = drawn(&text.read());
        match then {
            Some(then) => then.0.with_value(|then| then(html)),
            None => html,
        }
    };
    view! {
        <div class="po-prose vw-message-body" inner_html=drawn on:click:capture=|event| markdown_click(None, event)></div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_of_code_takes_the_colours_of_its_language() {
        let html = coloured(&markdown(
            "a\n\n```rust\nlet a = \"<b>&amp;\";\n```\n\nb `c`",
        ));
        assert!(html.contains(r#"<pre dir="ltr"><code><i class="po-c-word">let</i>"#));
        // What somebody wrote stays a text: no tag of it is alive, and its marks are its own.
        assert!(html.contains("&lt;b&gt;&amp;amp;"), "{html}");
        assert!(!html.contains("<b>"));
        assert!(html.contains("<p>b <code>c</code></p>"), "{html}");
        // Several blocks, one with no language, one that is not closed yet.
        let html = coloured(&markdown("```\na\n```\n```js\nconst b = 1"));
        assert_eq!(html.matches("<pre dir=\"ltr\">").count(), 2);
        assert!(html.contains(r#"<i class="po-c-word">const</i>"#));
    }

    #[test]
    fn what_was_escaped_comes_back_once() {
        assert_eq!(unescaped("&amp;lt; &lt;a&gt; &quot;&#39;"), "&lt; <a> \"'");
    }
}
