//! The things that a text names, `#plan:0f3c…`: each becomes its name, and leads to it. Only those that the server read for
//! this conversation: what an agent made up stays the text that it is.

use leptos::prelude::*;
use po_contract::conversations::Reference;

use crate::nav;
use crate::shell::Here;
use crate::talk::transcript::Turn;
use crate::tr;
use crate::ui::{Rewrites, things};

/// What the texts of a turn name, put in its texts once they are drawn.
pub fn names_in(turn: RwSignal<Turn>) -> Rewrites {
    let slug = Here::using().slug;
    let known = Memo::new(move |_| turn.with(|turn| turn.known.clone()));
    Rewrites::new(move |html| {
        let known = known.read();
        if known.is_empty() {
            return html;
        }
        let slug = slug.read();
        cited(&html, &known, |it| nav::of_entity(&slug, &it.kind, &it.id))
    })
}

/// Its name, or the start of its number.
pub fn name(it: &Reference) -> String {
    let label = it.label.as_deref().map(str::trim);
    let label = label.filter(|it| !it.is_empty()).map(str::to_string);
    label.unwrap_or_else(|| things::short(&it.kind, &it.id))
}

/// It is not there, or this conversation may not read it: the server does not say which.
pub fn unread() -> String {
    tr!("front.chat.given.unread")
}

fn escaped(text: &str) -> String {
    let text = text.replace('&', "&amp;").replace('<', "&lt;");
    text.replace('>', "&gt;").replace('"', "&quot;")
}

/// Goes through the HTML of a text: only its words are read, and neither its code nor what leads somewhere already.
fn cited(html: &str, known: &[Reference], leads: impl Fn(&Reference) -> Option<String>) -> String {
    let mut out = String::with_capacity(html.len() + 256);
    let (mut rest, mut closed) = (html, None::<&str>);
    while let Some(at) = rest.find('<') {
        let (words, tag) = rest.split_at(at);
        match closed {
            None => named(&mut out, words, known, &leads),
            Some(_) => out.push_str(words),
        }
        let end = tag.find('>').map_or(tag.len(), |it| it + 1);
        let (tag, after) = tag.split_at(end);
        match closed {
            Some(name) if tag.starts_with("</") && tag[2..].starts_with(name) => closed = None,
            Some(_) => {}
            None => {
                let opens = |it: &&str| {
                    let rest = tag[1..].strip_prefix(*it);
                    rest.is_some_and(|it| it.starts_with([' ', '>']))
                };
                closed = ["pre", "code", "a", "button"].into_iter().find(opens);
            }
        }
        out.push_str(tag);
        rest = after;
    }
    match closed {
        None => named(&mut out, rest, known, &leads),
        Some(_) => out.push_str(rest),
    }
    out
}

/// The words between two tags. A name begins with its sign, and ends where its number does.
fn named(
    out: &mut String,
    words: &str,
    known: &[Reference],
    leads: &impl Fn(&Reference) -> Option<String>,
) {
    let mut from = 0;
    for (at, sign) in words.match_indices(['#', '@']) {
        if at < from || words[..at].ends_with(|c: char| c.is_alphanumeric() || c == '/') {
            continue;
        }
        let said = &words[at + sign.len()..];
        let is_it = |it: &&Reference| {
            let after = said.strip_prefix(it.kind.as_str());
            let after = after.and_then(|it| it.strip_prefix(':'));
            let of_its_length = after.and_then(|after| after.split_at_checked(it.id.len()));
            of_its_length.is_some_and(|(id, rest)| {
                let goes_on = |c: char| c.is_ascii_alphanumeric() || c == '-' || c == '_';
                id.eq_ignore_ascii_case(&it.id) && !rest.starts_with(goes_on)
            })
        };
        let Some(it) = known.iter().find(is_it) else {
            continue;
        };
        if !it.is_read() {
            out.push_str(&words[from..at]);
            let (kind, says) = (escaped(&things::kind_of(&it.kind)), escaped(&unread()));
            out.push_str(&format!(
                "<span class=\"po-cited po-cited--unread\" title=\"{says}\">{kind} — {says}</span>"
            ));
            from = at + sign.len() + it.kind.len() + 1 + it.id.len();
            continue;
        }
        let Some(to) = leads(it) else { continue };
        out.push_str(&words[from..at]);
        let drawing = things::drawing_of(&it.kind).data;
        let (to, kind, name) = (escaped(&to), things::kind_of(&it.kind), escaped(&name(it)));
        let kind = escaped(&kind);
        out.push_str(&format!(
            "<a class=\"po-cited\" href=\"{to}\" title=\"{kind}\"><svg class=\"po-icon\" viewBox=\"0 0 24 24\" fill=\"none\" \
             stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\" \
             aria-hidden=\"true\">{drawing}</svg><bdi>{name}</bdi></a>"
        ));
        from = at + sign.len() + it.kind.len() + 1 + it.id.len();
    }
    out.push_str(&words[from..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: &str = "0f3c2a10-0000-4000-8000-000000000000";

    fn drawn(html: &str) -> String {
        let known = [Reference {
            kind: "plan".into(),
            id: ID.into(),
            status: "ok".into(),
            label: Some("Le <chat>".into()),
        }];
        cited(html, &known, |it| Some(format!("/plans/{}", it.id)))
    }

    #[test]
    fn what_a_text_names_leads_to_it() {
        let html = drawn(&format!(
            "<p>Voir #plan:{ID}, puis #plan:{}.</p>",
            ID.to_uppercase()
        ));
        assert_eq!(html.matches("<a class=\"po-cited\"").count(), 2);
        assert!(html.contains(&format!("href=\"/plans/{ID}\"")));
        assert!(html.contains("<bdi>Le &lt;chat&gt;</bdi></a>, puis "));
        assert!(html.starts_with("<p>Voir <a ") && html.ends_with("</a>.</p>"));
    }

    #[test]
    fn what_is_not_a_name_stays_as_it_is() {
        for html in [
            format!("<p><code>#plan:{ID}</code></p>"),
            format!("<pre dir=\"ltr\"><code><i>#plan:{ID}</i></code></pre>"),
            format!("<p><a href=\"#plan:{ID}\">#plan:{ID}</a></p>"),
            format!("<p>#plan:{ID}0 x#plan:{ID} #task:{ID} #plan: # @</p>"),
            "<p>#plan:0f3c2a10-é</p>".to_string(),
        ] {
            assert_eq!(drawn(&html), html);
        }
    }
}
