//! A command: what was typed, what it wrote, and how it ended.

use leptos::prelude::*;
use serde_json::Value;

use super::super::call as named;
use super::{Text, alone, said};
use crate::talk::transcript::Went;
use crate::tr;

/// What a terminal does with what it is told, and that nobody reads: its colours, and the lines that it writes over.
fn plain(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut all = text.chars().peekable();
    while let Some(it) = all.next() {
        match it {
            '\u{1b}' => match all.next() {
                // `ESC [ … letter`
                Some('[') => {
                    all.by_ref().find(|it| ('\u{40}'..='\u{7e}').contains(it));
                }
                // `ESC ] … BEL`, or `ESC \`: a title, a link.
                Some(']') => {
                    while let Some(it) = all.next() {
                        if it == '\u{7}' || (it == '\u{1b}' && all.next_if_eq(&'\\').is_some()) {
                            break;
                        }
                    }
                }
                _ => {}
            },
            '\r' if all.peek() == Some(&'\n') => {}
            // It goes back to the start of the line, to write over it.
            '\r' => {
                let line = out.rfind('\n').map_or(0, |it| it + 1);
                out.truncate(line);
            }
            '\u{8}' => {
                if !out.ends_with('\n') {
                    out.pop();
                }
            }
            it => out.push(it),
        }
    }
    out
}

/// How it ended, as it says it. One that failed without a word of it ended with 1.
pub fn code(result: &str, wrong: bool) -> Option<i64> {
    let mut lines = result.lines().map(str::trim);
    let said = lines.find_map(|line| {
        let line = line.to_ascii_lowercase();
        let rest = line.strip_prefix("exit code")?;
        rest.trim_start_matches([':', ' ']).parse().ok()
    });
    said.or(wrong.then_some(1))
}

pub fn drawn(input: &Value, result: Option<&str>, went: Went) -> AnyView {
    let command = named::command(input).unwrap_or_default();
    let command = command.trim().to_string();
    let empty = command
        .is_empty()
        .then(|| tr!("chatA-tools.bash.emptyCommand"));
    let wrong = went == Went::Wrong;
    // One that was left to itself is not over: what it gave says that it began.
    let beside = input.get("run_in_background").and_then(Value::as_bool) == Some(true);
    let code = result
        .and_then(|it| code(it, wrong))
        .or((went == Went::Well && !beside).then_some(0));
    let ended = code.map(|code| {
        let class = if code == 0 {
            "po-tag-s po-tag-s--good"
        } else {
            "po-tag-s po-tag-s--bad"
        };
        view! { <span class=class>"exit "{code}</span> }
    });
    let wait = input
        .get("timeout")
        .and_then(Value::as_u64)
        .map(|ms| match ms {
            ..1_000 => format!("{ms} ms"),
            ms => format!("{} s", ms / 1_000),
        });
    let folder = [said(input, "cwd"), said(input, "workdir")];
    let folder = folder
        .into_iter()
        .find(|it| !it.is_empty())
        .map(str::to_string);
    // How it ended is said beside what was typed.
    let output = result.map(plain).map(|it| {
        let it = alone(&it);
        let (first, rest) = it.split_once('\n').unwrap_or((it, ""));
        let is_the_end = first
            .trim()
            .to_ascii_lowercase()
            .strip_prefix("exit code")
            .is_some();
        let said = if is_the_end && ended.is_some() {
            rest
        } else {
            it
        };
        said.trim_end().to_string()
    });
    let output = match output {
        Some(it) if !it.trim().is_empty() => view! { <Text said=it wrong=wrong /> }.into_any(),
        Some(_) => view! { <p class="po-tool-wait">{tr!("chatA-tools.bash.noOutput")}</p> }.into_any(),
        None if went == Went::Runs => view! {
            <p class="po-tool-wait"><i class="po-dot po-dot--works"></i>{tr!("chatA-tools.bash.running")}</p>
        }
        .into_any(),
        None if went == Went::Cut => view! { <p class="po-tool-wait">{tr!("siteChat.toolCall.cancelled")}</p> }.into_any(),
        None => ().into_any(),
    };
    // What it is told that nothing else says: a sandbox that is left, another machine.
    let rest = named::rest(input, &["timeout", "run_in_background", "cwd", "workdir"]);
    view! {
        <div class="po-term" class:po-term--wrong=wrong>
            <div class="po-term-typed" dir="ltr">
                <code tabindex="0"><b aria-hidden="true">"$ "</b>{command}{empty}</code>
                <p>
                    {folder.map(|it| view! { <span class="po-tag-s">{it}</span> })}
                    {wait.map(|it| view! { <span class="po-tag-s" title="timeout">"≤ "{it}</span> })}
                    {beside.then(|| view! { <span class="po-tag-s po-tag-s--beside" title="run_in_background">"BG"</span> })}
                    {ended}
                </p>
            </div>
            {output}
        </div>
        {(!rest.is_empty()).then(|| view! { <Text said=rest kind="json" /> })}
    }
    .into_any()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_only_a_terminal_reads_is_not_shown() {
        assert_eq!(
            plain("\u{1b}[31mrouge\u{1b}[0m et \u{1b}[1;32mvert"),
            "rouge et vert"
        );
        assert_eq!(plain("a\n10 %\r50 %\r100 %\nfin\r\n"), "a\n100 %\nfin\n");
        assert_eq!(
            plain("\u{1b}]8;;http://x\u{1b}\\lien\u{1b}]8;;\u{7}"),
            "lien"
        );
        assert_eq!(plain("ab\u{8}c \u{1b}"), "ac ");
    }

    #[test]
    fn how_it_ended_is_what_it_says() {
        assert_eq!(code("Exit code 2\nerror: x", true), Some(2));
        assert_eq!(code("a\nexit code: 0", false), Some(0));
        assert_eq!(code("error", true), Some(1));
        assert_eq!(code("the exit code is unknown", false), None);
    }
}
