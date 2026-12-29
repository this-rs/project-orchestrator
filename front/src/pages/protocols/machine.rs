//! The states of a protocol and how it goes from one to the next, as a diagram that the server draws; and where a run went
//! through it.

use std::collections::{HashMap, HashSet, VecDeque};

use po_contract::protocols::{
    ProtocolWhole, RunSeen, RunStatus, StateSeen, StateType, TransitionSeen,
};
use uuid::Uuid;

/// What a transition waits for is written on it, up to there.
const MOST: usize = 40;

/// Some words, in the quotes of Mermaid: they are words there, whatever they say.
fn quoted(text: &str) -> String {
    let mut out = String::new();
    for letter in text.chars() {
        match letter {
            '"' | '#' | '<' | '>' | '&' | '`' | '\\' | ';' => {
                out.push_str(&format!("#{};", u32::from(letter)));
            }
            letter if letter.is_whitespace() || letter.is_control() => out.push(' '),
            letter => out.push(letter),
        }
    }
    out
}

fn short(text: &str) -> String {
    match text.char_indices().nth(MOST) {
        Some((end, _)) => format!("{}…", text[..end].trim_end()),
        None => text.to_string(),
    }
}

/// The states as one goes through them, from the start; then those that nothing leads to.
pub fn in_order(states: &[StateSeen], transitions: &[TransitionSeen]) -> Vec<StateSeen> {
    let mut leads: HashMap<Uuid, Vec<Uuid>> = HashMap::new();
    for it in transitions {
        leads.entry(it.from_state).or_default().push(it.to_state);
    }
    let known: HashMap<Uuid, &StateSeen> = states.iter().map(|it| (it.id, it)).collect();
    let starts = states.iter().filter(|it| it.state_type == StateType::Start);
    let mut next: VecDeque<Uuid> = starts.map(|it| it.id).collect();
    let mut seen = HashSet::new();
    let mut all = Vec::new();
    while let Some(id) = next.pop_front() {
        let Some(state) = known.get(&id).filter(|_| seen.insert(id)) else {
            continue;
        };
        all.push((*state).clone());
        next.extend(leads.get(&id).into_iter().flatten());
    }
    let apart = states.iter().filter(|it| !seen.contains(&it.id));
    all.extend(apart.cloned());
    all
}

/// The diagram, in the words of Mermaid. With a run, where it went and where it is.
pub fn diagram(it: &ProtocolWhole, run: Option<&RunSeen>) -> String {
    let states = in_order(&it.states, &it.transitions);
    let rank: HashMap<Uuid, usize> = states
        .iter()
        .enumerate()
        .map(|(n, it)| (it.id, n))
        .collect();
    let mut out = String::from("flowchart TD\n");
    let mut line = |says: String| {
        out.push_str(&says);
        out.push('\n');
    };
    for (n, state) in states.iter().enumerate() {
        let name = quoted(&state.name);
        // A state that is a protocol itself is a box in a box.
        let (open, close) = match state.state_type {
            _ if state.sub_protocol_id.is_some() => ("[[", "]]"),
            StateType::Start | StateType::Terminal => ("([", "])"),
            StateType::Generator => ("{{", "}}"),
            StateType::Intermediate => ("(", ")"),
        };
        line(format!("s{n}{open}\"{name}\"{close}"));
    }
    // A link to a state that is not there is not drawn, and has no rank among those that are.
    let ends = |it: &TransitionSeen| Some((*rank.get(&it.from_state)?, *rank.get(&it.to_state)?));
    let drawn: Vec<_> = it
        .transitions
        .iter()
        .filter_map(|it| Some((it, ends(it)?)))
        .collect();
    for (it, (from, to)) in &drawn {
        let when = it.guard.as_deref().filter(|guard| !guard.trim().is_empty());
        let says = match when {
            Some(guard) => format!("{} [{}]", short(&it.trigger), short(guard)),
            None => short(&it.trigger),
        };
        line(format!("s{from} -->|\"{}\"| s{to}", quoted(&says)));
    }
    line("classDef first stroke:#38bdf8".into());
    line("classDef last stroke:#34d399".into());
    line("classDef holds stroke:#a78bfa".into());
    for (n, state) in states.iter().enumerate() {
        let class = match state.state_type {
            _ if state.sub_protocol_id.is_some() => "holds",
            StateType::Start => "first",
            StateType::Terminal => "last",
            StateType::Generator | StateType::Intermediate => continue,
        };
        line(format!("class s{n} {class}"));
    }
    let Some(run) = run else { return out };
    line("classDef gone fill:#14352a,stroke:#34d399".into());
    let here = match run.status {
        RunStatus::Running => "fill:#1e3a5f,stroke:#38bdf8,stroke-width:3px",
        RunStatus::Completed => "fill:#14532d,stroke:#34d399,stroke-width:3px",
        RunStatus::Failed => "fill:#4c1d24,stroke:#f87171,stroke-width:3px",
        RunStatus::Cancelled => "fill:#262a38,stroke:#959cad,stroke-width:3px",
    };
    line(format!("classDef here {here}"));
    let gone: HashSet<usize> = run
        .states_visited
        .iter()
        .filter(|visit| visit.state_id != run.current_state)
        .filter_map(|visit| rank.get(&visit.state_id).copied())
        .collect();
    let mut gone: Vec<usize> = gone.into_iter().collect();
    gone.sort_unstable();
    for n in gone {
        line(format!("class s{n} gone"));
    }
    if let Some(n) = rank.get(&run.current_state) {
        line(format!("class s{n} here"));
    }
    for n in taken(&drawn, run) {
        line(format!("linkStyle {n} stroke:#34d399,stroke-width:2px"));
    }
    out
}

/// The transitions that a run took, by their place among those that are drawn.
fn taken(drawn: &[(&TransitionSeen, (usize, usize))], run: &RunSeen) -> Vec<usize> {
    let steps: HashSet<(Uuid, Uuid, &str)> = run
        .states_visited
        .windows(2)
        .filter_map(|two| {
            let made_by = two[1].trigger.as_deref()?;
            Some((two[0].state_id, two[1].state_id, made_by))
        })
        .collect();
    let is_taken =
        |it: &TransitionSeen| steps.contains(&(it.from_state, it.to_state, &*it.trigger));
    let ranks = drawn.iter().enumerate();
    ranks
        .filter(|(_, (it, _))| is_taken(it))
        .map(|(n, _)| n)
        .collect()
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use serde_json::json;

    fn id(n: u128) -> Uuid {
        Uuid::from_u128(n)
    }

    /// `build` → `test` → `ship`, and back from `test` to `build`; `lost` is led to by nothing.
    pub fn release() -> ProtocolWhole {
        serde_json::from_value(json!({
            "id": id(100), "project_id": null, "name": "release", "description": "",
            "created_at": "2026-12-01T00:00:00Z", "updated_at": null,
            "protocol_category": "business", "trigger_mode": "manual", "trigger_config": null,
            "skill_id": null, "last_triggered_at": null,
            "states": [
                {"id": id(4), "name": "lost", "state_type": "intermediate"},
                {"id": id(3), "name": "ship", "state_type": "terminal"},
                {"id": id(1), "name": "build", "state_type": "start"},
                {"id": id(2), "name": "test \"all\"", "state_type": "intermediate", "sub_protocol_id": id(200)},
            ],
            "transitions": [
                {"id": id(12), "from_state": id(2), "to_state": id(3), "trigger": "green", "guard": "nothing is red"},
                {"id": id(11), "from_state": id(1), "to_state": id(2), "trigger": "built", "guard": null},
                {"id": id(13), "from_state": id(2), "to_state": id(1), "trigger": "red", "guard": null},
                {"id": id(14), "from_state": id(2), "to_state": id(9), "trigger": "nowhere", "guard": null},
            ],
        }))
        .unwrap()
    }

    fn run(path: &[(u128, Option<&str>)], status: &str) -> RunSeen {
        let visits: Vec<_> = path
            .iter()
            .map(|(state, by)| {
                json!({"state_id": id(*state), "state_name": "x", "entered_at": "2026-12-01T00:00:00Z", "trigger": by})
            })
            .collect();
        serde_json::from_value(json!({
            "id": id(300), "protocol_id": id(100), "current_state": id(path.last().unwrap().0), "states_visited": visits,
            "status": status, "started_at": "2026-12-01T00:00:00Z", "triggered_by": "manual",
        }))
        .unwrap()
    }

    #[test]
    fn the_states_are_said_as_one_goes_through_them() {
        let it = release();
        let names: Vec<_> = in_order(&it.states, &it.transitions)
            .into_iter()
            .map(|it| it.name)
            .collect();
        assert_eq!(names, ["build", "test \"all\"", "ship", "lost"]);
    }

    #[test]
    fn each_state_and_each_transition_is_drawn_once() {
        let drawn = diagram(&release(), None);
        let lines: Vec<&str> = drawn.lines().collect();
        assert_eq!(
            &lines[..8],
            [
                "flowchart TD",
                "s0([\"build\"])",
                "s1[[\"test #34;all#34;\"]]",
                "s2([\"ship\"])",
                "s3(\"lost\")",
                "s1 -->|\"green [nothing is red]\"| s2",
                "s0 -->|\"built\"| s1",
                "s1 -->|\"red\"| s0",
            ]
        );
        assert!(!drawn.contains("nowhere"), "it leads to no state");
        assert!(drawn.contains("class s1 holds"));
        assert!(!drawn.contains("here"), "there is no run");
    }

    #[test]
    fn a_run_shows_where_it_went_and_where_it_is() {
        let path = [(1, None), (2, Some("built")), (1, Some("red"))];
        let drawn = diagram(&release(), Some(&run(&path, "running")));
        assert!(drawn.contains("class s1 gone"));
        assert!(drawn.contains("class s0 here") && !drawn.contains("class s0 gone"));
        assert!(drawn.contains("linkStyle 1 ") && drawn.contains("linkStyle 2 "));
        assert!(!drawn.contains("linkStyle 0 "), "it did not ship");
    }

    #[test]
    fn what_a_state_is_called_is_never_read_as_a_diagram() {
        assert_eq!(quoted("a\n\"] --> b"), "a #34;] --#62; b");
        assert_eq!(quoted("#1;"), "#35;1#59;");
    }

    #[test]
    fn a_long_condition_is_cut() {
        let long = "é".repeat(MOST + 1);
        assert_eq!(short(&long).chars().count(), MOST + 1);
        assert_eq!(short("short"), "short");
    }
}
