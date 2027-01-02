//! The diagrams that a text describes: the server draws them, and they are shown as pictures. A picture runs nothing and asks
//! for nothing, whatever the text that it was drawn from.

use std::collections::HashMap;

use gloo_net::http::Method;
use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use po_contract::figures::{Drawing, Figure as Picture};
use wasm_bindgen::JsCast;
use web_sys::MouseEvent;

use super::sheet::Sheet;
use crate::api::{self, Failure};
use crate::tr;

/// So many are kept: past it, those that one comes back to are drawn again.
const KEPT: usize = 200;
/// The server went away: it is asked again after so long, in milliseconds.
const AGAIN: u32 = 5_000;

#[derive(Debug, Clone, PartialEq)]
enum Figure {
    Comes,
    /// The address of the picture, which holds all of it, and its width and height.
    Drawn(String, (f64, f64)),
    /// Why there is none, when who draws them says it.
    Refused(String),
}

/// Those of every text. The same one is drawn once.
#[derive(Clone, Copy)]
pub struct Figures {
    known: RwSignal<HashMap<String, Figure>>,
    /// The one that is looked at.
    wide: RwSignal<Option<String>>,
}

impl Figures {
    pub fn provide() -> Self {
        let it = Self {
            known: RwSignal::new(HashMap::new()),
            wide: RwSignal::new(None),
        };
        provide_context(it);
        it
    }

    /// Who asks is told again when one of them comes.
    pub fn track(self) {
        self.known.track();
    }

    /// How it stands. The first time, it is asked for: what is read here changes when it comes.
    fn of(self, text: &str) -> Figure {
        if text.is_empty() {
            return Figure::Refused(String::new());
        }
        if let Some(it) = self.known.read().get(text) {
            return it.clone();
        }
        let text = text.to_string();
        // Not while something is being drawn from it.
        leptos::task::spawn_local(async move {
            if self.known.read_untracked().contains_key(&text) {
                return;
            }
            self.known.update(|known| {
                if known.len() >= KEPT {
                    known.clear();
                }
                known.insert(text.clone(), Figure::Comes);
            });
            let with = Drawing { text: &text };
            let figure = loop {
                match api::write::<Picture>(Method::POST, "/api/figures", &with).await {
                    Ok(it) => break Figure::Drawn(address(&it.svg), (it.width, it.height)),
                    // It is not that there is none: nobody is there to draw it.
                    Err(Failure::Unreachable | Failure::Late) => {
                        TimeoutFuture::new(AGAIN).await;
                    }
                    Err(why) => break Figure::Refused(why.said()),
                }
            };
            self.known.try_update(|known| known.insert(text, figure));
        });
        Figure::Comes
    }

    /// The button of a picture is written with its text: it hears nothing by itself.
    pub fn is_pressed(self, event: &MouseEvent) {
        let target = event.target();
        let target = target.and_then(|it| it.dyn_into::<web_sys::Element>().ok());
        let pressed = target.and_then(|it| it.closest("[data-figure]").ok().flatten());
        if let Some(text) = pressed.and_then(|it| it.get_attribute("data-figure")) {
            event.prevent_default();
            self.wide.set(Some(text));
        }
    }
}

/// All of a picture, for its address: in a picture, nothing of it is alive.
fn address(svg: &str) -> String {
    let svg: String = js_sys::encode_uri_component(svg).into();
    format!("data:image/svg+xml;charset=utf-8,{svg}")
}

/// What a diagram calls itself: in what comes before it, or on a line of its own.
pub fn title(text: &str) -> Option<String> {
    const MOST: usize = 80;
    let named = |line: &str| {
        let said = line.trim().strip_prefix("title:")?.trim();
        Some(said.trim_matches(['"', '\'']).to_string())
    };
    let front = text.trim_start().strip_prefix("---\n");
    let front = front.and_then(|it| it.split_once("\n---"));
    let front = front.and_then(|(front, _)| front.lines().find_map(named));
    let line = || {
        text.lines().find_map(|line| {
            let line = line.trim();
            let line = line.strip_prefix("pie ").map_or(line, str::trim_start);
            Some(line.strip_prefix("title ")?.trim().to_string())
        })
    };
    let title = front.or_else(line).filter(|it| !it.is_empty())?;
    Some(title.chars().take(MOST).collect())
}

pub(super) fn escaped(text: &str) -> String {
    let text = text.replace('&', "&amp;").replace('<', "&lt;");
    text.replace('>', "&gt;").replace('"', "&quot;")
}

/// The diagram in the place of its text; or its text, `code`, with what is to be said over it.
pub fn html(text: &str, code: &str) -> String {
    let text = text.trim();
    let Some(figures) = use_context::<Figures>() else {
        return code.to_string();
    };
    let figure = figures.of(text);
    let name = title(text).unwrap_or_else(|| tr!("chatA-tools.viz.mermaid.title"));
    match figure {
        Figure::Drawn(at, (width, height)) => {
            format!(
                "<figure class=\"po-figure\" dir=\"ltr\"><figcaption><span dir=\"auto\">{}</span>\
                 <button type=\"button\" class=\"vw-markdown-copy\" data-figure=\"{}\">{}</button></figcaption>\
                 <img src=\"{at}\" alt=\"{}\" width=\"{}\" height=\"{}\"></figure>",
                escaped(&name),
                escaped(text),
                escaped(&tr!("siteChat.viz.expand")),
                escaped(text),
                width.ceil(),
                height.ceil(),
            )
        }
        Figure::Comes => format!(
            "{code}<p class=\"po-figure-says\">{}</p>",
            escaped(&tr!("chatA-tools.viz.mermaid.loading"))
        ),
        // What cannot be drawn can be read: its text says all of it.
        Figure::Refused(why) if text.is_empty() || why.is_empty() => code.to_string(),
        Figure::Refused(why) => format!(
            "{code}<p class=\"po-figure-says po-tone--warning\">{} <bdi>{}</bdi></p>",
            escaped(&tr!("chatA-tools.viz.mermaid.refused")),
            escaped(&why)
        ),
    }
}

/// The one that a text describes, on its own. While another one is drawn in its place, it stays.
#[component]
pub fn Diagram(
    #[prop(into)] text: Signal<String>,
    /// What it is a diagram of.
    #[prop(into)]
    title: Signal<String>,
) -> impl IntoView {
    let figures = expect_context::<Figures>();
    let drawn = Memo::new(move |before: Option<&(String, Figure)>| {
        let text = text.get();
        match (figures.of(&text), before) {
            (Figure::Comes, Some(before @ (_, Figure::Drawn(..)))) => before.clone(),
            (now, _) => (text, now),
        }
    });
    move || {
        let (text, figure) = drawn.get();
        match figure {
            Figure::Comes => view! {
                <p class="po-diagram-comes" role="status">{tr!("chatA-tools.viz.mermaid.loading")}</p>
            }
            .into_any(),
            Figure::Refused(why) => view! {
                <p class="po-hint po-tone--warning">{tr!("chatA-tools.viz.mermaid.refused")}" "<bdi>{why}</bdi></p>
            }
            .into_any(),
            Figure::Drawn(at, (width, height)) => {
                let wide = move |_| figures.wide.set(Some(text.clone()));
                view! {
                    <figure class="po-figure" dir="ltr">
                        <figcaption>
                            <span dir="auto">{title}</span>
                            <button type="button" class="vw-markdown-copy" on:click=wide>{tr!("siteChat.viz.expand")}</button>
                        </figcaption>
                        <img src=at alt=title width=width.ceil() height=height.ceil() />
                    </figure>
                }
                .into_any()
            }
        }
    }
}

/// One of them, over the page: as large as it can be, or as large as it is.
#[component]
pub fn Wide(figures: Figures) -> impl IntoView {
    let real = RwSignal::new(false);
    let close = Callback::new(move |()| figures.wide.set(None));
    move || {
        let text = figures.wide.get()?;
        let Figure::Drawn(at, (width, _)) = figures.known.read_untracked().get(&text)?.clone()
        else {
            return None;
        };
        // On a phone, all of a wide one is no larger there than where it was.
        let window = window().inner_width().ok().and_then(|it| it.as_f64());
        real.set(window.is_some_and(|it| width > 1.5 * it));
        let name = title(&text).unwrap_or_else(|| tr!("chatA-tools.viz.mermaid.title"));
        let size = move || match real.get() {
            true => tr!("front.figure.fit"),
            false => tr!("front.figure.real"),
        };
        let actions = move || {
            view! {
                <button type="button" class="vw-bouton" aria-pressed=move || real.get().to_string()
                    on:click=move |_| real.update(|it| *it = !*it)>{size}</button>
            }
        };
        Some(view! {
            <div class="po-figure-wide">
                <Sheet title=name on_close=close actions=actions>
                    <div class="po-figure-room" class=("po-figure-room--real", real) tabindex="0" dir="ltr"><img src=at alt=text /></div>
                </Sheet>
            </div>
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_diagram_says_what_it_is_called() {
        let of = |text: &str| title(text);
        let is = |it: &str| Some(it.to_string());
        assert_eq!(
            of("---\ntitle: \"Un plan\"\n---\nflowchart LR"),
            is("Un plan")
        );
        assert_eq!(of("pie title Temps\n \"a\" : 1"), is("Temps"));
        assert_eq!(of("gantt\n  title Les lots\n"), is("Les lots"));
        assert_eq!(of("flowchart LR\n A[title x] --> B"), None);
    }
}
