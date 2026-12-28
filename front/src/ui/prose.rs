use std::any::Any;

use leptos::html;
use leptos::prelude::*;
use this_ui::views::{markdown::markdown, markdown_click};
use wasm_bindgen::JsCast;
use web_sys::HtmlElement;

use super::figure::{self, Figures};
use super::scene;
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
    coloured(&drawn, is_in_code(text), figure::html)
}

/// The place of a scene in a text: it is alive, and put there once the text is.
const HERE: &str = "data-scene";

/// The scenes of a text. At each word that comes the text is written again, and they are not: each goes back to its place.
#[derive(Clone, Copy)]
struct Alive {
    kept: StoredValue<Vec<Kept>, LocalStorage>,
    /// What they can use is what the text can.
    within: StoredValue<Owner>,
}

struct Kept {
    source: String,
    room: HtmlElement,
    /// It is there for as long as this is.
    _scene: Box<dyn Any>,
}

impl Alive {
    fn new() -> Self {
        Self {
            kept: StoredValue::new_local(Vec::new()),
            within: StoredValue::new(Owner::current().unwrap_or_default()),
        }
    }

    /// To be called with what is about to be written in `body`.
    fn follows(self, html: &str, body: NodeRef<html::Div>) {
        if html.contains(HERE) || self.kept.with_value(|it| !it.is_empty()) {
            queue_microtask(move || {
                if let Some(body) = body.try_get_untracked().flatten() {
                    self.place(&body);
                }
            });
        }
    }

    fn place(self, body: &HtmlElement) {
        let Ok(places) = body.query_selector_all(&format!("[{HERE}]")) else {
            return;
        };
        let Some(mut old) = self.kept.try_update_value(std::mem::take) else {
            return;
        };
        let mut kept = Vec::new();
        for n in 0..places.length() {
            let place = places
                .item(n)
                .and_then(|it| it.dyn_into::<HtmlElement>().ok());
            let Some((place, source)) =
                place.and_then(|it| Some((it.clone(), it.get_attribute(HERE)?)))
            else {
                continue;
            };
            let it = match old.iter().position(|it| it.source == source) {
                Some(n) => old.remove(n),
                None => {
                    let Ok(room) = document().create_element("div") else {
                        continue;
                    };
                    let room = room.unchecked_into::<HtmlElement>();
                    let shows = source.clone();
                    let (within, to) = (self.within.get_value(), room.clone());
                    let scene = within.with(|| {
                        leptos::mount::mount_to(to, move || view! { <scene::Shown source=shows /> })
                    });
                    Kept {
                        source,
                        room,
                        _scene: Box::new(scene),
                    }
                }
            };
            if it.room.parent_element().as_ref() != Some(place.as_ref()) {
                let _ = place.append_child(&it.room);
            }
            kept.push(it);
        }
        self.kept.set_value(kept);
    }
}

/// The text ends in a block of code: it is still being written.
fn is_in_code(text: &str) -> bool {
    let mut open = None::<&str>;
    for line in text.lines() {
        let line = line.trim_start();
        let sign = ["```", "~~~"].into_iter().find(|it| line.starts_with(*it));
        open = match (open, sign) {
            (None, sign) => sign,
            // Nothing is said after the sign that closes.
            (Some(open), Some(sign))
                if open == sign && line.trim_end().trim_matches(['`', '~']).is_empty() =>
            {
                None
            }
            (open, _) => open,
        };
    }
    open.is_some()
}

/// The blocks of code in the colours of their language, from left to right whatever the language of the text around. One
/// that describes a diagram is given to `drawn`, once all of it is `written`.
fn coloured(html: &str, last_is_open: bool, figure: impl Fn(&str, &str) -> String) -> String {
    const OPENS: &str = "<div class=\"vw-markdown-code\">";
    const CLOSES: &str = "</code></pre></div>";
    let mut out = String::with_capacity(html.len() * 2);
    let mut rest = html;
    while let Some(at) = rest.find(OPENS) {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        // What is not written as expected is left as it is.
        let read = rest.find(CLOSES).and_then(|close| {
            let (head, code) = rest[..close].split_once("<pre><code")?;
            let (class, code) = code.split_once('>')?;
            let language = class.trim().strip_prefix("class=\"language-");
            Some((
                close,
                head,
                language.map_or("", |it| it.trim_end_matches('"')),
                code,
            ))
        });
        let Some((close, head, language, code)) = read else {
            break;
        };
        let text = unescaped(code);
        let block = format!(
            "{head}<pre dir=\"ltr\"><code>{}{CLOSES}",
            code::html(language, &text)
        );
        rest = &rest[close + CLOSES.len()..];
        let is_open = last_is_open && !rest.contains(OPENS);
        out.push_str(&match language {
            "mermaid" if !is_open => figure(&text, &block),
            "iso-scene" if is_open => scene::comes(),
            "iso-scene" => format!("<div {HERE}=\"{}\"></div>", figure::escaped(text.trim())),
            _ => block,
        });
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
    let figures = use_context::<Figures>();
    Effect::new(move |_| {
        text.track();
        // A diagram that comes makes it higher.
        if let Some(figures) = figures {
            figures.track();
        }
        if let Some(body) = body.get() {
            is_tall.set(body.scroll_height() > TALL);
        }
    });
    let folded = move || is_tall.get() && !unfolded.get();
    let alive = Alive::new();
    let written = move || {
        let html = drawn(&text.read());
        alive.follows(&html, body);
        html
    };
    view! {
        <div node_ref=body class="po-prose vw-message-body" class=("po-prose--folded", folded)
            inner_html=written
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
    let (body, alive) = (NodeRef::<html::Div>::new(), Alive::new());
    let drawn = move || {
        let html = drawn(&text.read());
        let html = match then {
            Some(then) => then.0.with_value(|then| then(html)),
            None => html,
        };
        alive.follows(&html, body);
        html
    };
    view! {
        <div node_ref=body class="po-prose vw-message-body" inner_html=drawn on:click:capture=|event| markdown_click(None, event)></div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(text: &str) -> String {
        coloured(&markdown(text), is_in_code(text), |text, _| {
            format!("[{}]", text.trim())
        })
    }

    #[test]
    fn a_block_of_code_takes_the_colours_of_its_language() {
        let html = plain("a\n\n```rust\nlet a = \"<b>&amp;\";\n```\n\nb `c`");
        assert!(html.contains(r#"<pre dir="ltr"><code><i class="po-c-word">let</i>"#));
        // What somebody wrote stays a text: no tag of it is alive, and its marks are its own.
        assert!(html.contains("&lt;b&gt;&amp;amp;"), "{html}");
        assert!(!html.contains("<b>"));
        assert!(html.contains("<p>b <code>c</code></p>"), "{html}");
        // Several blocks, one with no language, one that is not closed yet.
        let html = plain("```\na\n```\n```js\nconst b = 1");
        assert_eq!(html.matches("<pre dir=\"ltr\">").count(), 2);
        assert!(html.contains(r#"<i class="po-c-word">const</i>"#));
        assert_eq!(html.matches("<div").count(), html.matches("</div>").count());
    }

    #[test]
    fn a_diagram_is_drawn_once_it_is_written() {
        let whole = "a\n\n```mermaid\nflowchart LR\n A --> B\n```\n\nb";
        assert_eq!(
            plain(whole).replace('\n', ""),
            "<p>a</p>[flowchart LR A --> B]<p>b</p>"
        );
        let open = "```mermaid\nA\n```\n\n```mermaid\nflowchart LR\n A -->";
        let html = plain(open);
        assert!(
            html.starts_with("[A]") && html.contains("A --&gt;</code>"),
            "{html}"
        );
        for (text, open) in [
            ("```\na\n```", false),
            ("```\na\n~~~", true),
            ("```rust\na\n``` ", false),
            ("```\na\n```rust", true),
            ("a ``` b", false),
        ] {
            assert_eq!(is_in_code(text), open, "{text}");
        }
    }

    #[test]
    fn a_scene_has_its_place_once_it_is_written() {
        let html = plain("a\n\n```iso-scene\n{\"title\":\"a < b\"}\n```\n\nb");
        assert!(
            html.contains("<div data-scene=\"{&quot;title&quot;:&quot;a &lt; b&quot;}\"></div>"),
            "{html}"
        );
        // While it is being written, what is there so far is not a scene.
        assert!(!plain("```iso-scene\n{\"title\":").contains("data-scene"));
        // Nothing of what somebody wrote is alive.
        assert!(!plain("<div data-scene=\"{}\"></div>").contains("<div data"));
    }

    #[test]
    fn what_was_escaped_comes_back_once() {
        assert_eq!(unescaped("&amp;lt; &lt;a&gt; &quot;&#39;"), "&lt; <a> \"'");
    }
}
