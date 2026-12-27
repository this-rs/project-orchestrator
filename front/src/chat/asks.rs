//! A question to whoever reads, with its answers.

use std::collections::BTreeSet;

use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::conversations::{Ask, Reply};

use super::at;
use super::heard::Heard;
use crate::api;
use crate::talk::line::Talk;
use crate::talk::transcript::{Asked, Question};
use crate::tr;
use crate::ui::{TextArea, Tone, icon};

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
pub fn Asks(
    it: Memo<Option<Question>>,
    heard: Heard,
    talk: Talk,
    mirror: Memo<bool>,
) -> impl IntoView {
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
