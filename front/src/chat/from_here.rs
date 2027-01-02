//! A question that one asks from a page, about what the page shows: it opens a conversation that is about it from its first
//! word. `⌘K` opens it, and the menu of anything does.

use icondata_lu as lu;
use leptos::ev;
use leptos::html;
use leptos::prelude::*;
use po_contract::conversations::AnchorAsked;
use uuid::Uuid;

use super::Chat;
use super::composer::is_touched;
use super::given::{Thing, of_the_page};
use super::namer::{SeenPage, Within};
use crate::api::{self, with_query};
use crate::reading::{Reading, reading};
use crate::shell::Here;
use crate::tr;
use crate::ui::{Sheet, icon, things};

/// What a conversation can be anchored on. The rest goes with the message, and that is all.
const ANCHORED: [&str; 11] = [
    "file",
    "function",
    "component",
    "feature",
    "release",
    "plan",
    "task",
    "note",
    "decision",
    "project",
    "workspace",
];
/// So long is a name that leaves, in letters.
const LONGEST: usize = 120;

/// What one asked, until a conversation opens with it.
#[derive(Debug, Clone, PartialEq)]
pub struct Question {
    pub said: String,
    pub about: Option<Thing>,
    pub anchor: Option<AnchorAsked>,
    /// Where the thing is: it is asked there, in the folder of its project.
    pub project: Option<Uuid>,
}

/// The project of a thing. The server finds things by their words, and says where they are. None: it is in none, or one
/// does not know; it is asked in the workspace then.
fn project_of(here: Here, about: &Thing) -> Reading<Option<Within>> {
    let about = about.clone();
    reading(move || {
        let (slug, about) = (here.slug.get(), about.clone());
        async move {
            let Some(name) = about.name.as_deref() else {
                return Ok(None);
            };
            let query = [
                ("q", Some(name)),
                ("kinds", Some(about.kind.as_str())),
                ("limit", Some("20")),
                ("workspace_slug", Some(slug.as_str())),
            ];
            let page = api::get::<SeenPage>(&with_query("/api/refs/search", &query)).await?;
            let it = page.items.into_iter().find(|it| it.id == about.id);
            Ok(it.and_then(|it| it.project))
        }
    })
}

/// Whether a word is a secret, by how it is made: a key of a known shape, or a long run that nobody writes.
fn is_a_secret(word: &str) -> bool {
    let rest = |start: &str| word.strip_prefix(start).map_or(0, str::len);
    let is_a_key = rest("sk-") >= 16
        || ["ghp_", "gho_", "ghu_", "ghs_", "ghr_"]
            .iter()
            .any(|it| rest(it) >= 20)
        || ["xoxa-", "xoxb-", "xoxp-", "xoxr-", "xoxs-"]
            .iter()
            .any(|it| rest(it) >= 10)
        || (rest("AKIA") == 16 && word.bytes().all(|it| it.is_ascii_alphanumeric()));
    let is_a_token = word.starts_with("eyJ")
        && word.split('.').count() == 3
        && word.split('.').all(|it| it.len() >= 8);
    let is_a_run = |it: &str| {
        let of_a_key = |it: u8| it.is_ascii_alphanumeric() || b"+/_-".contains(&it);
        it.len() >= 40 && it.bytes().all(of_a_key)
    };
    is_a_key || is_a_token || word.split('.').any(|it| is_a_run(it.trim_end_matches('=')))
}

/// A name as it leaves: in one line, without what looks like a secret, and not longer than a name. And whether something was
/// taken out of it.
fn cleaned(name: &str, mask: &str) -> (String, bool) {
    let mut masked = false;
    let words = name.split(|it: char| it.is_whitespace() || it.is_control());
    let words = words.filter(|it| !it.is_empty()).map(|word| {
        // What is around a key is not in it.
        let outside = |it: char| !it.is_ascii_alphanumeric() && !"+/_-=.".contains(it);
        let hides = |part: &str| {
            let secret = is_a_secret(part);
            if secret {
                mask.to_string()
            } else {
                part.to_string()
            }
        };
        let mut out = String::new();
        let mut from = 0;
        for (at, sign) in word.match_indices(outside) {
            out.push_str(&hides(&word[from..at]));
            out.push_str(sign);
            from = at + sign.len();
        }
        out.push_str(&hides(&word[from..]));
        masked |= out != word;
        out
    });
    let text = words.collect::<Vec<_>>().join(" ");
    let text = match text.chars().count() > LONGEST {
        true => text.chars().take(LONGEST - 1).chain(['…']).collect(),
        false => text,
    };
    (text, masked)
}

/// What leaves about a thing. None: nothing can be anchored on it.
fn anchor(about: &Thing, mask: &str) -> (Option<AnchorAsked>, bool) {
    if !ANCHORED.contains(&about.kind.as_str()) {
        return (None, false);
    }
    let (name, masked) = cleaned(about.name.as_deref().unwrap_or_default(), mask);
    let anchor = AnchorAsked {
        target_type: about.kind.clone(),
        target_id: about.id.clone(),
        roles: vec!["focus"],
        snapshot_name: Some(name).filter(|it| !it.is_empty()),
    };
    (Some(anchor), masked)
}

/// What the key is called on this machine.
fn key() -> &'static str {
    match window().navigator().platform() {
        Ok(it)
            if ["Mac", "iPhone", "iPad"]
                .iter()
                .any(|one| it.starts_with(one)) =>
        {
            "⌘K"
        }
        _ => "Ctrl+K",
    }
}

pub fn opens_with_a_key(chat: Chat, here: Here) {
    let keys = window_event_listener(ev::keydown, move |event| {
        let asks = (event.meta_key() || event.ctrl_key()) && !event.alt_key() && !event.shift_key();
        if !asks || !event.key().eq_ignore_ascii_case("k") || event.default_prevented() {
            return;
        }
        event.prevent_default();
        if chat.asks_about.read_untracked().is_none() {
            chat.asks_about.set(Some(of_the_page(here)));
        }
    });
    on_cleanup(move || keys.remove());
}

#[component]
pub fn AskHere() -> impl IntoView {
    let chat = Chat::using();
    move || {
        let about = chat.asks_about.get()?;
        Some(view! { <Asks about=about /> })
    }
}

#[component]
fn Asks(about: Option<Thing>) -> impl IntoView {
    const FORM: &str = "po-ask-here";
    let (chat, here) = (Chat::using(), Here::using());
    let (text, with_it) = (RwSignal::new(String::new()), RwSignal::new(true));
    let error = RwSignal::new(None::<String>);
    let field = NodeRef::<html::Textarea>::new();
    Effect::new(move |_| {
        if let Some(field) = field.get() {
            let _ = field.focus();
        }
    });
    let close = Callback::new(move |()| chat.asks_about.set(None));
    let (leaves, masked) = match &about {
        Some(it) => anchor(it, &tr!("anchors.ask.redacted")),
        None => (None, false),
    };
    let kept = StoredValue::new((about.clone(), leaves.clone()));
    let place = about.as_ref().map(|it| {
        let itself = Uuid::parse_str(&it.id)
            .ok()
            .filter(|_| it.kind == "project");
        (itself, project_of(here, it))
    });
    let asks = move || {
        let said = text.get_untracked().trim().to_string();
        if said.is_empty() {
            error.set(Some(tr!("anchors.ask.emptyQuestion")));
            if let Some(field) = field.get_untracked() {
                let _ = field.focus();
            }
            return;
        }
        let (about, anchor) = match with_it.get_untracked() {
            true => kept.get_value(),
            false => (None, None),
        };
        let project = place
            .filter(|_| about.is_some())
            .and_then(|(itself, read)| {
                let known = move || untrack(move || read.ready()).flatten()?.id;
                itself.or_else(known)
            });
        chat.begins();
        chat.asked.set(Some(Question {
            said,
            about,
            anchor,
            project,
        }));
        close.run(());
    };
    let keys = move |event: web_sys::KeyboardEvent| {
        let sends = event.key() == "Enter" && !event.shift_key() && !event.is_composing();
        if sends && !is_touched() {
            event.prevent_default();
            asks();
        }
    };
    let submit = move |event: web_sys::SubmitEvent| {
        event.prevent_default();
        asks();
    };
    let what = about.map(|it| {
        let kind = things::kind_of(&it.kind);
        let name = it.name.clone().unwrap_or_else(|| things::short(&it.kind, &it.id));
        let says = match leaves {
            None => view! { <p class="po-low">{tr!("anchors.ask.referenceOnly")}</p> }.into_any(),
            Some(it) => {
                let line = |name: String, says: String| view! { <div><dt>{name}</dt><dd><bdi>{says}</bdi></dd></div> };
                view! {
                    <details class="po-ask-leaves">
                        <summary>{icon(lu::LuChevronRight)}{tr!("anchors.ask.snapshotTitle")}</summary>
                        <dl>
                            {line(tr!("anchors.ask.fieldType"), it.target_type)}
                            {line(tr!("anchors.ask.fieldId"), it.target_id)}
                            {it.snapshot_name.map(|it| line(tr!("anchors.ask.fieldName"), it))}
                        </dl>
                        <p>{tr!("anchors.ask.unverified")}</p>
                        {masked.then(|| view! { <p>{tr!("anchors.ask.redactedNote")}</p> })}
                    </details>
                }
                .into_any()
            }
        };
        view! {
            <label class="po-ask-about">
                <input type="checkbox" checked on:change=move |event| with_it.set(event_target_checked(&event)) />
                {icon(things::drawing_of(&it.kind))}
                <span><bdi>{name}</bdi><small>{kind}{move || {
                    let project = place?.1.ready().flatten()?;
                    Some(format!(" · {}", project.name))
                }}</small></span>
            </label>
            <div hidden=move || !with_it.get()>{says}</div>
        }
    });
    let what = match what {
        Some(it) => it.into_any(),
        None => view! { <p class="po-low">{tr!("anchors.ask.nothing")}</p> }.into_any(),
    };
    view! {
        <Sheet title=tr!("anchors.ask.title") on_close=close actions=move || view! {
            <button type="button" class="vw-bouton vw-bouton--fantome" on:click=move |_| close.run(())>{tr!("anchors.ask.cancel")}</button>
            <button type="submit" form=FORM class="vw-bouton vw-bouton--primaire">{tr!("anchors.ask.submit")}</button>
        }>
            <form id=FORM class="po-form po-ask" on:submit=submit>
                <p class="po-low">{tr!("anchors.ask.description")}" "
                    {(!is_touched()).then(|| view! { <span>{tr!("anchors.ask.shortcut", shortcut = key())}</span> })}</p>
                <div class="vw-champ" class=("vw-champ--ko", move || error.read().is_some())>
                    <label class="vw-champ-label" for="po-ask-text">{tr!("anchors.ask.questionLabel")}</label>
                    <textarea node_ref=field id="po-ask-text" class="vw-champ-saisie po-area" rows="3" dir="auto" autofocus
                        placeholder=tr!("anchors.ask.questionPlaceholder") prop:value=text enterkeyhint=if is_touched() { "enter" } else { "send" }
                        aria-invalid=move || error.read().is_some().then_some("true")
                        on:input=move |event| { error.set(None); text.set(event_target_value(&event)); } on:keydown=keys></textarea>
                    {move || error.get().map(|says| view! { <p class="vw-champ-erreur" role="alert">{says}</p> })}
                    {(!is_touched()).then(|| view! { <p class="po-low po-ask-keys">{tr!("anchors.ask.keys")}</p> })}
                </div>
                <fieldset><legend class="vw-champ-label">{tr!("anchors.ask.anchorsLegend")}</legend>{what}</fieldset>
            </form>
        </Sheet>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_leaves_without_what_looks_like_a_secret() {
        let of = |name: &str| cleaned(name, "[…]");
        assert_eq!(of("  Le\n plan\u{7} 3 "), ("Le plan 3".into(), false));
        for secret in [
            "sk-ant-api03-abcdefghijkl",
            "ghp_abcdefghijklmnopqrst",
            "xoxb-1234567890",
            "AKIAABCDEFGHIJKLMNOP",
            "eyJhbGciOiJI.eyJzdWIiOiIx.SflKxwRJSMeKKF2QT4",
            "0123456789abcdef0123456789abcdef01234567",
        ] {
            let (name, masked) = of(&format!("Clé : ({secret}), à changer"));
            assert!(masked, "{secret}");
            assert_eq!(name, "Clé : ([…]), à changer");
        }
        // Words, addresses and numbers of things are not secrets.
        for name in [
            "sk-learn",
            "crates/po-contract/src/conversations.rs",
            "0f3c2a10-0000-4000-8000-000000000000",
            "v1.2.3",
        ] {
            assert_eq!(of(name), (name.to_string(), false));
        }
        assert_eq!(of(&"é".repeat(200)).0.chars().count(), LONGEST);
    }

    #[test]
    fn what_cannot_be_anchored_goes_with_the_message_alone() {
        let of = |kind: &str| Thing {
            kind: kind.into(),
            id: "x".into(),
            name: Some("Un".into()),
        };
        let (it, _) = anchor(&of("plan"), "");
        assert_eq!(it.unwrap().snapshot_name.as_deref(), Some("Un"));
        assert_eq!(anchor(&of("rfc"), "").0, None);
    }
}
