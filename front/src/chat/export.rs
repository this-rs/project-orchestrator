//! A conversation in Markdown, to keep it or to show it: who said what, what was called, and what came of it.

use po_contract::conversations::ConversationSeen;

use super::engine::efforts;
use super::title;
use crate::moment::{Moment, in_full};
use crate::talk::fault;
use crate::talk::message::Message;
use crate::talk::transcript::{Call, Piece, Transcript, Turn, Voice, Word};
use crate::tr;

/// What is longer is cut: the whole of it is in the conversation.
const LONGEST_INPUT: usize = 2_000;
const LONGEST_RESULT: usize = 3_000;

fn cut(text: &str, most: usize) -> String {
    match text.char_indices().nth(most) {
        Some((at, _)) => format!("{}\n[…]", &text[..at]),
        None => text.to_string(),
    }
}

/// Between marks that nothing in it closes.
fn fenced(text: &str) -> String {
    let longest = text.split(|c| c != '`').map(str::len).max().unwrap_or(0);
    let marks = "`".repeat(longest.max(2) + 1);
    format!("{marks}\n{text}\n{marks}")
}

fn call(it: &Call) -> String {
    let input = match &it.input {
        serde_json::Value::Null => String::new(),
        input => serde_json::to_string_pretty(input).unwrap_or_default(),
    };
    let mut all = vec![format!(
        "**{}**\n{}",
        it.tool,
        fenced(&cut(&input, LONGEST_INPUT))
    )];
    if let Some(result) = &it.result {
        all.push(fenced(&cut(result, LONGEST_RESULT)));
    }
    let inside = it.inside.iter().filter_map(|it| piece(it));
    all.extend(inside.map(|it| format!("> {}", it.replace('\n', "\n> "))));
    all.join("\n\n")
}

fn piece(it: &Piece) -> Option<String> {
    let quoted = |text: &str| Some(format!("> {}", text.replace('\n', "\n> ")));
    match it {
        Piece::Text { said, .. } => (!said.trim().is_empty()).then(|| said.trim().to_string()),
        Piece::Thought(said) => Some(format!(
            "<details>\n<summary>{}</summary>\n\n{said}\n</details>",
            tr!("front.chat.thought")
        )),
        Piece::Call(it) => Some(call(it)),
        Piece::Permission(it) => quoted(&format!("{} : {}", tr!("front.chat.permission"), it.tool)),
        Piece::Question(it) => {
            let asked: Vec<_> = it.asks.iter().map(|it| it.question.clone()).collect();
            let answer = it.answer.iter().map(|it| format!("→ {it}"));
            quoted(
                &asked
                    .into_iter()
                    .chain(answer)
                    .collect::<Vec<_>>()
                    .join("\n"),
            )
        }
        // What was done, and not each time that it said so.
        Piece::Beside(it) => {
            let said = it.lines.join("\n");
            let title = it.title(None).map(|it| quoted(&it));
            let said = (!said.trim().is_empty()).then(|| fenced(&cut(&said, LONGEST_RESULT)));
            let all: Vec<String> = [title.flatten(), said].into_iter().flatten().collect();
            (!all.is_empty()).then(|| all.join("\n\n"))
        }
        Piece::Word(it) => match it {
            Word::Wrong(why) | Word::Gone(why) | Word::Notice(why) => quoted(why),
            Word::Fault(it) => {
                let title = fault::named(it, None);
                let says = [title.as_str(), &it.message].map(str::trim);
                let says: Vec<_> = says.into_iter().filter(|it| !it.is_empty()).collect();
                quoted(&says.join("\n"))
            }
            Word::Moved { from, to, .. } => quoted(&format!("{from} → {to}")),
            Word::Outage { .. } | Word::Closed(_) => None,
            Word::Effort { effort, .. } => {
                let level = efforts::name(effort.as_deref());
                quoted(&format!("{} → {level}", tr!("routing.effort.title")))
            }
            Word::Model(model) => quoted(model),
            Word::MaxTurns
            | Word::Compacted { .. }
            | Word::Recovered { .. }
            | Word::Again { .. }
            | Word::Begins { .. } => None,
        },
    }
}

/// What one of them said, without its name: whoever copies it sees who said it.
pub fn said(turn: &Turn) -> String {
    let all = turn
        .pieces
        .iter()
        .filter_map(|it| match (&**it, turn.voice) {
            (Piece::Text { said, .. }, Voice::Person) => Some(Message::of(said).text),
            (it, _) => piece(it),
        });
    all.collect::<Vec<_>>().join("\n\n")
}

fn whole(n: usize, turn: &Turn) -> String {
    let who = match turn.voice {
        Voice::Person => tr!("front.chat.user"),
        Voice::Assistant => tr!("front.chat.assistant"),
    };
    let when = turn.at.map(|ms| format!(" — {}", in_full(&Moment::at(ms))));
    format!(
        "### {}. {who}{}\n\n{}",
        n + 1,
        when.unwrap_or_default(),
        said(turn)
    )
}

pub fn markdown(it: Option<&ConversationSeen>, all: &Transcript) -> String {
    let mut lines = vec![format!(
        "# {}",
        it.map(title)
            .unwrap_or_else(|| tr!("chatA-messages.panel.exportTitle"))
    )];
    if let Some(it) = it {
        let place = it.workspace_slug.as_ref().or(it.project_slug.as_ref());
        let about = [
            Some(it.session.id.to_string()),
            place.cloned(),
            Some(it.model.clone()),
        ];
        let about: Vec<_> = about
            .into_iter()
            .flatten()
            .filter(|it| !it.is_empty())
            .collect();
        lines.push(about.join(" · "));
    }
    lines.push("---".to_string());
    lines.extend(all.turns.iter().enumerate().map(|(n, turn)| whole(n, turn)));
    lines.join("\n\n") + "\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_was_said_does_not_leave_its_frame() {
        assert_eq!(fenced("un"), "```\nun\n```");
        assert_eq!(fenced("```\nun\n```"), "````\n```\nun\n```\n````");
        assert_eq!(cut("é".repeat(4).as_str(), 3), "ééé\n[…]");
        assert_eq!(cut("été", 3), "été");
    }
}
