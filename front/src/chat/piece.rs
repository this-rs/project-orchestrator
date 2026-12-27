//! What a turn is made of, drawn: a text, a call and what it gave, a request that somebody answers.

use std::collections::BTreeSet;
use std::sync::Arc;

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::conversations::{Ask, Permit, Reply};

use super::heard::Heard;
use super::{at, call as named};
use crate::api::{self, encoded};
use crate::shell::Here;
use crate::talk::line::Talk;
use crate::talk::message::{File, Message, Pointed};
use crate::talk::transcript::{
    Asked, Call, Permission, Piece, Question, Stands, Turn, Voice, Went, Word,
};
use crate::tr;
use crate::ui::{Fact, TextArea, Tone, Written, icon, things};

/// How long something took: `850 ms`, `12 s`, `3 min 4 s`.
pub fn lasts(ms: i64) -> String {
    match ms {
        ..1_000 => format!("{} ms", ms.max(0)),
        1_000..60_000 => tr!("ui.time.seconds", n = ms / 1_000),
        _ => tr!(
            "ui.time.minutesSeconds",
            m = ms / 60_000,
            s = ms / 1_000 % 60
        ),
    }
}

/// The same piece: a text is not read to know it.
#[derive(Clone)]
struct Same(Arc<Piece>);

impl PartialEq for Same {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Text,
    Thought,
    Call,
    Permission,
    Question,
    Word,
    Gone,
}

/// A piece of a turn. What one unfolded in it, or is typing, stays when it changes.
#[component]
pub fn Shown(
    turn: RwSignal<Turn>,
    rank: usize,
    heard: Heard,
    talk: Talk,
    mirror: Memo<bool>,
) -> impl IntoView {
    let piece = Memo::new(move |_| turn.with(|turn| turn.pieces.get(rank).cloned().map(Same)));
    let kind = Memo::new(move |_| match piece.read().as_ref().map(|it| &*it.0) {
        Some(Piece::Text { .. }) => Kind::Text,
        Some(Piece::Thought(_)) => Kind::Thought,
        Some(Piece::Call(_)) => Kind::Call,
        Some(Piece::Permission(_)) => Kind::Permission,
        Some(Piece::Question(_)) => Kind::Question,
        Some(Piece::Word(_)) => Kind::Word,
        None => Kind::Gone,
    });
    let text = move || match piece.read().as_ref().map(|it| &*it.0) {
        Some(Piece::Text { said, .. } | Piece::Thought(said)) => said.clone(),
        _ => String::new(),
    };
    let voice = turn.with_untracked(|turn| turn.voice);
    move || match kind.get() {
        Kind::Text if voice == Voice::Person => {
            view! { <Typed said=Signal::derive(text) /> }.into_any()
        }
        Kind::Text => view! { <Written text=Signal::derive(text) /> }.into_any(),
        Kind::Thought => view! {
            <details class="po-thought">
                <summary>{icon(lu::LuBrain)}{tr!("front.chat.thought")}</summary>
                <Written text=Signal::derive(text) />
            </details>
        }
        .into_any(),
        Kind::Call => {
            let call = Memo::new(move |before: Option<&Option<Call>>| {
                let now = match piece.read().as_ref().map(|it| &*it.0) {
                    Some(Piece::Call(call)) => Some(call.clone()),
                    _ => None,
                };
                now.or_else(|| before.cloned().flatten())
            });
            view! { <Called call=call /> }.into_any()
        }
        Kind::Permission => {
            let it = Memo::new(move |_| match piece.read().as_ref().map(|it| &*it.0) {
                Some(Piece::Permission(it)) => Some(it.clone()),
                _ => None,
            });
            view! { <Permits it=it heard=heard mirror=mirror /> }.into_any()
        }
        Kind::Question => {
            let it = Memo::new(move |_| match piece.read().as_ref().map(|it| &*it.0) {
                Some(Piece::Question(it)) => Some(it.clone()),
                _ => None,
            });
            view! { <Asks it=it heard=heard talk=talk mirror=mirror /> }.into_any()
        }
        Kind::Word => {
            let word = move || match piece.get().map(|it| it.0) {
                Some(it) => match &*it {
                    Piece::Word(word) => Some(said(word)),
                    _ => None,
                },
                None => None,
            };
            view! { {word} }.into_any()
        }
        Kind::Gone => ().into_any(),
    }
}

/// What a person said, and what they said it with.
#[component]
fn Typed(#[prop(into)] said: Signal<String>) -> impl IntoView {
    let here = Here::using();
    let message = Memo::new(move |_| Message::of(&said.read()));
    let with = move || {
        let Message { files, points, .. } = message.get();
        if files.is_empty() && points.is_empty() {
            return None;
        }
        let file = |it: File| view! { <Fact drawing=lu::LuPaperclip says=it.filename /> };
        let point = move |it: Pointed| {
            let (drawing, says) = (
                things::drawing_of(&it.kind),
                things::short(&it.kind, &it.id),
            );
            let (kind, to) = (things::kind_of(&it.kind), here.leads_to(&it.kind, &it.id));
            view! { <a class="po-fact po-fact--leads" href=move || to.get() title=kind>{icon(drawing)}<bdi>{says}</bdi></a> }
        };
        let files = files.into_iter().map(file).collect_view();
        let points = points.into_iter().map(point).collect_view();
        Some(view! { <p class="po-typed-with">{files}{points}</p> })
    };
    view! { <Written text=Signal::derive(move || message.read().text.clone()) />{with} }
}

fn said(word: &Word) -> AnyView {
    let line = |tone: Tone, says: String, more: String| {
        view! {
            <div class=format!("po-word {}", tone.class()) role=(tone == Tone::Danger).then_some("alert")>
                {icon(tone.icon())}<p>{says}{(!more.is_empty()).then(|| view! { <span>{more}</span> })}</p>
            </div>
        }
        .into_any()
    };
    match word {
        Word::Wrong(why) if why.trim().is_empty() => {
            line(Tone::Danger, tr!("ui.errorState.title"), String::new())
        }
        Word::Wrong(why) => line(Tone::Danger, why.clone(), String::new()),
        Word::Gone(why) => line(Tone::Warning, tr!("front.chat.gone"), why.clone()),
        Word::MaxTurns => line(Tone::Warning, tr!("app.chat.maxTurns"), String::new()),
        Word::Model(model) => line(
            Tone::Neutral,
            tr!("siteKnowledge.timeline.modelChanged", model = model),
            String::new(),
        ),
        Word::Compacted(before) => {
            let before = before.map(|n| tr!("chatA-messages.compact.tokens", count = n / 1_000));
            line(
                Tone::Neutral,
                tr!("chatA-messages.compact.label"),
                before.unwrap_or_default(),
            )
        }
        Word::Again { attempt, of, why } => line(
            Tone::Warning,
            tr!("front.chat.again", n = attempt, of = of),
            why.clone(),
        ),
        Word::Beside { source, said } => line(Tone::Neutral, source.clone(), said.clone()),
    }
}

// ============================================================================
// A call
// ============================================================================

fn how(went: Went) -> (Tone, String) {
    match went {
        Went::Runs => (Tone::Progress, tr!("siteChat.toolCall.running")),
        Went::Well => (Tone::Success, tr!("front.chat.went")),
        Went::Wrong => (Tone::Danger, tr!("ui.status.failed")),
        Went::Cut => (Tone::Neutral, tr!("siteChat.toolCall.cancelled")),
    }
}

/// A call: what it is in one line, and all of it once it is unfolded.
#[component]
fn Called(call: Memo<Option<Call>>) -> impl IntoView {
    let unfolded = RwSignal::new(false);
    let one = Memo::new(move |_| {
        let call = call.read();
        let call = call.as_ref()?;
        let name = named::name(&call.tool, &call.input);
        Some((name, named::gist(&call.input), call.went, call.inside.len()))
    });
    let took = move || {
        let call = call.read();
        let call = call.as_ref()?;
        let ms = call.ended? - call.began?;
        (ms >= 100).then(|| lasts(ms))
    };
    let head = move || {
        let (name, gist, went, inside) = one.get()?;
        let (tone, says) = how(went);
        Some(view! {
            <span class=format!("po-status {}", tone.class()) role="img" aria-label=says.clone() title=says>{icon(tone.icon())}</span>
            <b>{name}</b><span class="po-call-gist">{gist}</span>
            {(inside > 0).then(|| view! { <span class="po-call-took">{inside}</span> })}
        })
    };
    view! {
        <details class="po-call" on:toggle=move |event| unfolded.set(event_target::<web_sys::Element>(&event).has_attribute("open"))>
            <summary>{head}<span class="po-call-took">{took}</span></summary>
            // What is not looked at is not drawn: a turn can hold hundreds of them.
            <Show when=move || unfolded.get()><Unfolded call=call /></Show>
        </details>
    }
}

/// All that a call is called with: a change shows its two sides, and what they do not say.
fn called_with(input: &serde_json::Value) -> AnyView {
    let main = match named::change(input) {
        Some((old, new)) => view! {
            {(!old.is_empty()).then(|| view! { <Long said=old class="po-code po-code--old" /> })}
            <Long said=new class="po-code po-code--new" />
        }
        .into_any(),
        None => {
            let whole = named::whole(input);
            (!whole.is_empty())
                .then(|| view! { <Long said=whole class="po-code" /> })
                .into_any()
        }
    };
    let rest = named::rest(input);
    let rest = (!rest.is_empty()).then(|| view! { <Long said=rest class="po-code" /> });
    view! { {main}{rest} }.into_any()
}

#[component]
fn Unfolded(call: Memo<Option<Call>>) -> impl IntoView {
    let input = Memo::new(move |_| call.read().as_ref().map(|call| call.input.clone()));
    let result = Memo::new(move |_| call.read().as_ref().and_then(|call| call.result.clone()));
    let lines = Memo::new(move |_| {
        let call = call.read();
        call.as_ref()
            .map(|call| call.lines.join("\n"))
            .unwrap_or_default()
    });
    let inside = Memo::new(move |_| {
        let call = call.read();
        let all = call.as_ref().map(|call| call.inside.as_slice());
        let all = all.unwrap_or_default().iter().cloned();
        all.map(Same).collect::<Vec<_>>()
    });
    let with = move || input.read().as_ref().map(called_with);
    let gave = move || {
        let result = result.get().filter(|it| !it.trim().is_empty())?;
        Some(
            view! { <p class="po-code-name">{tr!("chatA-activity.card.result")}</p><Long said=result class="po-code" /> },
        )
    };
    let beside = move || {
        let lines = lines.get();
        (!lines.is_empty()).then(|| view! {
            <p class="po-code-name">{tr!("chatA-activity.card.latestOutput")}</p><Long said=lines class="po-code" />
        })
    };
    // What a sub-agent does is drawn as it is now: it is looked at once in a while.
    let inside = move || {
        let all = inside.get();
        (!all.is_empty()).then(|| {
            let one = |it: Same| match &*it.0 {
                Piece::Text { said, .. } => {
                    view! { <Written text=Signal::stored(said.clone()) /> }.into_any()
                }
                Piece::Call(call) => {
                    let call = Some(call.clone());
                    view! { <Called call=Memo::new(move |_| call.clone()) /> }.into_any()
                }
                _ => ().into_any(),
            };
            view! { <div class="po-call-inside">{all.into_iter().map(one).collect_view()}</div> }
        })
    };
    view! { {with}{inside}{beside}{gave} }
}

/// A text of a machine, as it is. A long one is not drawn whole before one asks.
#[component]
fn Long(#[prop(into)] said: String, class: &'static str) -> impl IntoView {
    let whole = RwSignal::new(false);
    let is_long = named::folded(&said).1;
    let said = StoredValue::new(said);
    let shown = move || {
        said.with_value(|said| match whole.get() {
            true => said.clone(),
            false => named::folded(said).0.to_string(),
        })
    };
    view! {
        <pre class=class tabindex="0" dir="ltr">{shown}</pre>
        <Show when=move || is_long && !whole.get()>
            <button type="button" class="po-link" on:click=move |_| whole.set(true)>{tr!("ui.showMore")}</button>
        </Show>
    }
}

// ============================================================================
// What waits for somebody
// ============================================================================

#[component]
fn Permits(it: Memo<Option<Permission>>, heard: Heard, mirror: Memo<bool>) -> impl IntoView {
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));
    let request = it.with_untracked(|it| it.as_ref().map(|it| it.id.clone()).unwrap_or_default());
    let request = StoredValue::new(request);
    let answers = move |allow: bool, scope: &'static str| {
        if busy.get_untracked() {
            return;
        }
        busy.set(true);
        wrong.set(None);
        let at = format!(
            "{}/permissions/{}",
            at(heard.id),
            encoded(&request.read_value())
        );
        leptos::task::spawn_local(async move {
            let with = Permit { allow, scope };
            // What was decided comes with the conversation: the buttons go when it is there.
            if let Err(why) = api::change(Method::POST, &at, Some(&with)).await {
                wrong.try_set(Some(why.said()));
                busy.try_set(false);
            }
        });
    };
    let head = move || {
        let it = it.get()?;
        let name = named::name(&it.tool, &it.input);
        let (tone, says) = match &it.stands {
            Stands::Open => (Tone::Warning, tr!("front.chat.permission")),
            Stands::Allowed(scope) => {
                let says = match scope.as_deref() {
                    Some("session") => tr!("chatA-tools.permission.allowedSession"),
                    Some("always") => tr!("chatA-tools.permission.allowedAlways"),
                    _ => tr!("chatA-tools.permission.allowed"),
                };
                (Tone::Success, says)
            }
            Stands::Denied => (Tone::Danger, tr!("chatA-tools.permission.denied")),
            Stands::Expired => (Tone::Neutral, tr!("front.chat.expired")),
        };
        let exact = named::path(&it.input).map(str::to_string);
        let gist = exact.unwrap_or_else(|| named::gist(&it.input));
        let with = (it.stands == Stands::Open).then(|| called_with(&it.input));
        Some(view! {
            <p class=format!("po-status {}", tone.class())>{icon(tone.icon())}{says}</p>
            <p><b>{name}</b>" "<span class="po-asks-gist">{gist}</span></p>
            {with}
        })
    };
    let is_open = Memo::new(move |_| {
        let it = it.read();
        it.as_ref().is_some_and(|it| it.stands == Stands::Open) && !mirror.get()
    });
    let always = Memo::new(move |_| it.read().as_ref().is_some_and(|it| it.always));
    view! {
        <div class="po-asks" class=("po-asks--open", is_open)>
            {head}
            <Show when=move || is_open.get()>
                <div class="po-asks-answers" role="group" aria-label=tr!("chatA-tools.permission.actions")>
                    <button type="button" class="vw-bouton vw-bouton--primaire" disabled=busy on:click=move |_| answers(true, "once")>
                        {tr!("chatA-tools.permission.allowOnce")}
                    </button>
                    <button type="button" class="vw-bouton" disabled=busy title=tr!("chatA-tools.permission.sessionHint")
                        on:click=move |_| answers(true, "session")>{tr!("chatA-tools.permission.allowSession")}</button>
                    <Show when=move || always.get()>
                        <button type="button" class="vw-bouton" disabled=busy title=tr!("chatA-tools.permission.alwaysHint")
                            on:click=move |_| answers(true, "always")>{tr!("chatA-tools.permission.allowAlways")}</button>
                    </Show>
                    <button type="button" class="vw-bouton" disabled=busy on:click=move |_| answers(false, "once")>
                        {tr!("chatA-tools.permission.deny")}
                    </button>
                </div>
            </Show>
            {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        </div>
    }
}

/// What was chosen, in the words of the one who asks.
fn answer(it: &Question, chosen: &[BTreeSet<usize>], typed: &str) -> String {
    let one = |(asked, chosen): (&Asked, &BTreeSet<usize>)| {
        let labels: Vec<&str> = chosen
            .iter()
            .filter_map(|rank| asked.options.get(*rank).map(|it| it.0.as_str()))
            .collect();
        let labels = (!labels.is_empty()).then(|| labels.join(", "))?;
        Some(match it.asks.len() {
            1 => labels,
            _ => format!(
                "{}: {labels}",
                asked.header.as_ref().unwrap_or(&asked.question)
            ),
        })
    };
    let mut lines: Vec<String> = it.asks.iter().zip(chosen).filter_map(one).collect();
    lines.extend(Some(typed.trim().to_string()).filter(|it| !it.is_empty()));
    lines.join("\n")
}

#[component]
fn Asks(it: Memo<Option<Question>>, heard: Heard, talk: Talk, mirror: Memo<bool>) -> impl IntoView {
    let many = it.with_untracked(|it| it.as_ref().map_or(0, |it| it.asks.len()));
    let chosen = RwSignal::new(vec![BTreeSet::<usize>::new(); many]);
    let typed = RwSignal::new(String::new());
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));
    let is_open = Memo::new(move |_| {
        let it = it.read();
        it.as_ref()
            .is_some_and(|it| it.answer.is_none() && !it.expired)
            && !mirror.get()
    });
    let says = Memo::new(move |_| {
        let it = it.read();
        it.as_ref()
            .map(|it| answer(it, &chosen.read(), &typed.read()))
            .unwrap_or_default()
    });
    let sends = move |event: web_sys::SubmitEvent| {
        event.prevent_default();
        let Some(it) = it.get_untracked() else { return };
        let says = says.get_untracked();
        if says.is_empty() || busy.get_untracked() {
            return;
        }
        wrong.set(None);
        busy.set(true);
        if !it.synthetic {
            let ask = Ask::InputResponse {
                id: &it.call,
                content: &says,
            };
            // Its answer comes with the conversation. One that nobody heard can be sent again.
            if !talk.says(&ask) {
                wrong.set(Some(tr!("chatA-input.ask.notSent")));
                busy.set(false);
            }
            return;
        }
        let at = format!("{}/messages", at(heard.id));
        leptos::task::spawn_local(async move {
            let with = Reply { content: &says };
            if let Err(why) = api::change(Method::POST, &at, Some(&with)).await {
                wrong.try_set(Some(why.said()));
                busy.try_set(false);
            }
        });
    };
    let asks = move || {
        let Some(it) = it.get() else { return vec![] };
        let group = format!("asks-{}", it.call);
        let open = is_open.get();
        let given = it.answer.clone().unwrap_or_default();
        let one = |(place, asked): (usize, Asked)| {
            let kind = if asked.several { "checkbox" } else { "radio" };
            let several = asked.several;
            let name = format!("{group}-{place}");
            let options = asked.options.into_iter().enumerate().map(|(rank, (label, means))| {
                let was = given.contains(&label);
                let checked = move || match open {
                    true => chosen.read().get(place).is_some_and(|it| it.contains(&rank)),
                    false => was,
                };
                let picks = move |_| chosen.update(|all| {
                    let Some(it) = all.get_mut(place) else { return };
                    if several {
                        if !it.remove(&rank) {
                            it.insert(rank);
                        }
                    } else {
                        *it = BTreeSet::from([rank]);
                    }
                });
                view! {
                    <label class="po-choice">
                        <input type=kind name=name.clone() prop:checked=checked disabled=!open on:change=picks />
                        <span><b>{label}</b>{means.map(|it| view! { <span>{it}</span> })}</span>
                    </label>
                }
            });
            let options = options.collect_view();
            view! {
                <fieldset class="po-choices">
                    <legend>{asked.header.map(|it| view! { <b>{it}</b>" " })}{asked.question}</legend>
                    {options}
                </fieldset>
            }
        };
        it.asks.into_iter().enumerate().map(one).collect::<Vec<_>>()
    };
    let stands = move || {
        let it = it.get()?;
        Some(match (it.answer, it.expired) {
            (Some(answer), _) => view! {
                <p class=format!("po-status {}", Tone::Success.class())>{icon(Tone::Success.icon())}{tr!("chatA-input.ask.answered")}" "{answer}</p>
            }
            .into_any(),
            (None, true) => view! { <p class="po-hint">{tr!("chatA-input.ask.expired")}</p> }.into_any(),
            _ => ().into_any(),
        })
    };
    view! {
        <form class="po-asks" class=("po-asks--open", is_open) on:submit=sends>
            <Show when=move || is_open.get()>
                <p class=format!("po-status {}", Tone::Warning.class())>{icon(Tone::Warning.icon())}{tr!("chatA-input.ask.composerTitle")}</p>
            </Show>
            {asks}
            {stands}
            <Show when=move || is_open.get()>
                <TextArea label=tr!("front.chat.ownWords") hint=tr!("chatA-input.ask.placeholder") value=typed error=wrong rows=2 />
                <div class="po-asks-answers">
                    <button type="submit" class="vw-bouton vw-bouton--primaire" disabled=move || busy.get() || says.read().is_empty()>
                        {tr!("chatA-input.ask.submit")}
                    </button>
                </div>
            </Show>
        </form>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_answer_says_what_was_chosen_and_to_which_question() {
        let asked = |header: Option<&str>, question: &str| Asked {
            header: header.map(str::to_string),
            question: question.to_string(),
            options: vec![("A".into(), None), ("B".into(), None)],
            several: true,
        };
        let question = |asks: Vec<Asked>| Question {
            call: "c".into(),
            asks,
            synthetic: false,
            answer: None,
            expired: false,
        };
        let one = question(vec![asked(None, "Which?")]);
        assert_eq!(answer(&one, &[BTreeSet::from([1, 0])], "  "), "A, B");
        assert_eq!(answer(&one, &[BTreeSet::new()], " mine "), "mine");
        assert_eq!(answer(&one, &[BTreeSet::new()], ""), "");
        let two = question(vec![asked(Some("Base"), "Which?"), asked(None, "How?")]);
        let chosen = [BTreeSet::from([0]), BTreeSet::from([1])];
        assert_eq!(
            answer(&two, &chosen, "and more"),
            "Base: A\nHow?: B\nand more"
        );
    }
}
