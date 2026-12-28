//! A question to whoever reads, with its answers.

use std::collections::BTreeSet;

use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::conversations::{Ask, Reply};

use super::at;
use super::composer::{Does, Go, Turn, is_touched};
use super::heard::Heard;
use crate::api;
use crate::talk::line::Talk;
use crate::talk::transcript::{Asked, Question};
use crate::tr;
use crate::ui::{Tone, icon};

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

/// What it asks, with its answers. `chosen`: one can still choose.
fn choices(it: Question, chosen: Option<RwSignal<Vec<BTreeSet<usize>>>>) -> impl IntoView {
    let many = it.asks.len();
    let group = format!("asks-{}", it.call);
    let given = it.answer.unwrap_or_default();
    let one = move |(place, asked): (usize, Asked)| {
        let kind = if asked.several { "checkbox" } else { "radio" };
        let several = asked.several;
        let name = format!("{group}-{place}");
        let option = |(rank, (label, means)): (usize, (String, Option<String>))| {
            let was = given.contains(&label);
            let checked = move || match chosen {
                Some(it) => it.read().get(place).is_some_and(|it| it.contains(&rank)),
                None => was,
            };
            let picks = move |_| {
                let Some(chosen) = chosen else { return };
                chosen.update(|all| {
                    let Some(it) = all.get_mut(place) else { return };
                    if several {
                        if !it.remove(&rank) {
                            it.insert(rank);
                        }
                    } else {
                        *it = BTreeSet::from([rank]);
                    }
                });
            };
            view! {
                <label class="po-choice">
                    <input type=kind name=name.clone() prop:checked=checked disabled=chosen.is_none() on:change=picks />
                    <span><b dir="auto">{label}</b>{means.map(|it| view! { <span dir="auto">{it}</span> })}</span>
                </label>
            }
        };
        let options = asked.options.into_iter().enumerate().map(option);
        let options = options.collect_view();
        let which = (many > 1).then(|| {
            let says = tr!(
                "chatA-input.ask.questionCount",
                index = place + 1,
                total = many
            );
            view! { <small>{says}</small> }
        });
        view! {
            <fieldset class="po-choices">
                <legend>{which}{asked.header.map(|it| view! { <b>{it}</b>" " })}<bdi>{asked.question}</bdi></legend>
                {options}
            </fieldset>
        }
    };
    let all = it.asks.into_iter().enumerate().map(one);
    all.collect_view()
}

/// A question in what was said. The one that waits is where one writes, and nowhere else.
#[component]
pub fn Asks(it: Memo<Option<Question>>, heard: Heard) -> impl IntoView {
    let waits = Memo::new(move |_| {
        let (it, asked) = (it.read(), heard.asked.read());
        let call = asked.as_ref().map(|it| &it.call);
        call.is_some() && it.as_ref().map(|it| &it.call) == call
    });
    let said = move || {
        let it = it.get().filter(|_| !waits.get())?;
        let stands = match (it.answer.clone(), it.expired) {
            (Some(answer), _) => view! {
                <p class=format!("po-status {}", Tone::Success.class())>{icon(Tone::Success.icon())}{tr!("chatA-input.ask.answered")}" "{answer}</p>
            }
            .into_any(),
            (None, true) => view! { <p class="po-hint">{tr!("chatA-input.ask.expired")}</p> }.into_any(),
            _ => ().into_any(),
        };
        Some(view! { <div class="po-asks">{choices(it, None)}{stands}</div> })
    };
    view! { {said} }
}

/// The question that waits, in the place of where one writes: what one was writing is there again once it is answered.
#[component]
pub fn Waits(it: Question, heard: Heard, talk: Talk) -> impl IntoView {
    let chosen = RwSignal::new(vec![BTreeSet::<usize>::new(); it.asks.len()]);
    let typed = RwSignal::new(String::new());
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));
    let asked = StoredValue::new(it.clone());
    let says = Memo::new(move |_| asked.with_value(|it| answer(it, &chosen.read(), &typed.read())));
    let sends = move || {
        let says = says.get_untracked();
        if says.is_empty() || busy.get_untracked() {
            return;
        }
        wrong.set(None);
        busy.set(true);
        let (call, synthetic) = asked.with_value(|it| (it.call.clone(), it.synthetic));
        if !synthetic {
            let ask = Ask::InputResponse {
                id: &call,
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
            let with = Reply {
                content: &says,
                ..Reply::default()
            };
            if let Err(why) = api::change(Method::POST, &at, Some(&with)).await {
                wrong.try_set(Some(why.said()));
                busy.try_set(false);
            }
        });
    };
    let turn = Turn::of(heard);
    let does = Memo::new(move |_| {
        if !says.read().is_empty() || !turn.works.get() {
            Does::Sends
        } else if turn.ends.get() {
            Does::Ends
        } else {
            Does::Stops
        }
    });
    let off = Signal::derive(move || busy.get() || says.read().is_empty());
    let keys = move |event: web_sys::KeyboardEvent| {
        if event.key() == "Enter" && !event.shift_key() && !event.is_composing() && !is_touched() {
            event.prevent_default();
            sends();
        }
    };
    view! {
        <form class="po-composer po-composer--asks" on:submit=move |event| { event.prevent_default(); sends(); }>
            <p class="po-asks-title" role="status">{icon(icondata_lu::LuMessageCircleQuestion)}{tr!("chatA-input.ask.composerTitle")}
                <small>{tr!("chatA-input.ask.composerHint")}</small></p>
            <div class="po-asks-choices">{choices(it, Some(chosen))}</div>
            <textarea rows="1" dir=move || (!typed.read().is_empty()).then_some("auto") aria-label=tr!("front.chat.ownWords")
                placeholder=tr!("chatA-input.ask.placeholder") prop:value=typed readonly=busy on:keydown=keys
                on:input=move |event| { wrong.set(None); typed.set(event_target_value(&event)); }></textarea>
            {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
            <div class="po-composer-line"><Go does=does off=off turn=Some(turn) /></div>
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
