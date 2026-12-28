//! What runs beside the turns: a command that was left to itself, a monitor, a sub-agent, a workflow.
//!
//! An engine tells it as it can: where it is, what it printed, what it said, what it called. Several of these make one thing,
//! and what it is comes from what it says of itself, not from the name that is on what it says: an engine puts `Workflow`
//! on all of them.

use std::collections::BTreeMap;
use std::sync::Arc;

use po_contract::conversations::{BesideTool, Statement};
use serde_json::{Map, Value};

use super::transcript::{Call, Piece, Went};

/// So many lines of it, and so many of its calls, are kept: the last ones.
const KEPT: usize = 200;
/// And so many of the moments that it told.
const MOMENTS: usize = 20;
/// It said nothing for so long, and nobody knows that it runs: it does not.
const QUIET_MS: i64 = 5 * 60_000;
/// And for so long after it said itself that it does: what ran it is gone.
const GONE_MS: i64 = 60 * 60_000;

type Fields = Map<String, Value>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    Workflow,
    Agent,
    Shell,
    Monitor,
    /// What an agent says once its turn is over.
    Said,
    /// What the engine says of itself: nobody works.
    Notice,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum State {
    Runs,
    Waits,
    Failed,
    Done,
    Cancelled,
    /// It runs no more, and nobody said how it went.
    Ended,
}

impl State {
    fn of(word: &str) -> Option<Self> {
        Some(match word.trim().to_ascii_lowercase().as_str() {
            "start" | "started" | "running" | "in_progress" | "in-progress" | "active"
            | "working" | "executing" | "progress" => Self::Runs,
            "pending" | "queued" | "waiting" | "scheduled" | "todo" | "blocked" => Self::Waits,
            "done" | "completed" | "complete" | "success" | "succeeded" | "finished" | "end"
            | "ended" => Self::Done,
            "failed" | "failure" | "error" | "errored" | "killed" | "timeout" | "timed_out" => {
                Self::Failed
            }
            "cancelled" | "canceled" | "stopped" | "aborted" | "skipped" => Self::Cancelled,
            _ => return None,
        })
    }

    pub fn is_open(self) -> bool {
        matches!(self, Self::Runs | Self::Waits)
    }
}

/// One of the agents of a workflow.
#[derive(Debug, Clone, PartialEq)]
pub struct Worker {
    pub name: String,
    pub state: State,
    /// What it does, or its last tool.
    pub does: Option<String>,
}

/// A moment of it.
#[derive(Debug, Clone, PartialEq)]
pub struct Moment {
    pub at: Option<i64>,
    /// `task_started`…, or who said it.
    pub what: String,
    pub said: String,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Spent {
    pub tokens: Option<u64>,
    pub calls: Option<u64>,
    pub ms: Option<i64>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Beside {
    /// The call that started it, when it is known.
    pub id: Option<String>,
    pub source: String,
    /// How many times it said something, and the last ones.
    pub many: usize,
    pub moments: Vec<Moment>,
    /// What it printed, and how many lines are not kept.
    pub lines: Vec<String>,
    pub before: usize,
    /// What an agent said and called.
    pub pieces: Vec<Arc<Piece>>,
    /// How many times it called each tool.
    pub used: BTreeMap<String, usize>,
    /// All that was said of it: the last word on each thing.
    pub data: Fields,
    is_over: bool,
    pub began: Option<i64>,
    pub last: Option<i64>,
}

/// One thing that was told.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Told {
    pub id: Option<String>,
    /// What its engine calls it, when no call is known.
    pub task: Option<String>,
    source: String,
    stage: Option<String>,
    said: String,
    data: Fields,
    tool: Option<BesideTool>,
    at: Option<i64>,
}

fn text<'a>(data: &'a Fields, name: &str) -> Option<&'a str> {
    let said = data.get(name).and_then(Value::as_str);
    said.filter(|it| !it.trim().is_empty())
}

/// `<task-notification><status>done</status>…</task-notification>`: what is in each.
fn tagged(said: &str) -> Option<Fields> {
    fn all(said: &str) -> Vec<(&str, &str)> {
        let (mut all, mut rest) = (Vec::new(), said);
        while let Some((_, after)) = rest.split_once('<') {
            let Some((name, after)) = after.split_once('>') else {
                break;
            };
            let is_a_name = |it: char| it.is_ascii_alphanumeric() || it == '-' || it == '_';
            let end = format!("</{name}>");
            match after.split_once(end.as_str()) {
                Some((inside, after)) if !name.is_empty() && name.chars().all(is_a_name) => {
                    all.push((name, inside.trim()));
                    rest = after;
                }
                _ => rest = after,
            }
        }
        all
    }
    let mut found = all(said);
    if let [(_, inside)] = found[..]
        && inside.starts_with('<')
    {
        found = all(inside);
    }
    let one = |(name, said): (&str, &str)| {
        let name = name.to_ascii_lowercase().replace('-', "_");
        (name, Value::from(said))
    };
    let found: Fields = found.into_iter().map(one).collect();
    (!found.is_empty()).then_some(found)
}

/// Who speaks, and not what runs: an engine names it so when an agent says something after its turn.
fn is_a_role(source: &str) -> bool {
    matches!(source, "assistant" | "user" | "tool" | "tool_result")
}

impl Told {
    pub fn of(said: &Statement, at: Option<i64>) -> Option<Self> {
        let staged = |stage: &str, data: &Fields| {
            let mut data = data.clone();
            // What changed since the last time.
            if let Some(Value::Object(now)) = data.remove("patch") {
                data.extend(now);
            }
            Self {
                id: text(&data, "tool_use_id").map(str::to_string),
                task: text(&data, "task_id").map(str::to_string),
                source: "Workflow".into(),
                stage: Some(stage.into()),
                data,
                at,
                ..Self::default()
            }
        };
        match said {
            Statement::Workflow { subtype, data } => {
                let data = data.as_object().cloned().unwrap_or_default();
                Some(staged(subtype, &data))
            }
            Statement::BackgroundOutput {
                source,
                content,
                correlation_id,
                tool,
            } => {
                let content = content.trim_end().trim_start_matches(['\r', '\n']);
                // Between two turns, an engine says where it is as it says all the rest: in a text.
                if let Some(stage) = source.strip_prefix("system:")
                    && stage.starts_with("task_")
                    && let Ok(Value::Object(data)) = serde_json::from_str(content)
                {
                    return Some(staged(stage, &data));
                }
                let data = content.starts_with('<').then(|| tagged(content)).flatten();
                let told = Self {
                    id: correlation_id.clone(),
                    source: source.clone(),
                    said: match data {
                        Some(_) => String::new(),
                        None => content.to_string(),
                    },
                    data: data.unwrap_or_default(),
                    tool: tool.clone(),
                    at,
                    ..Self::default()
                };
                Some(told)
            }
            _ => None,
        }
    }

    /// Whether it goes with what was said before, when nobody says which one it is.
    pub fn goes_with(&self, beside: &Beside) -> bool {
        beside.id.is_none() && beside.source == self.source
    }
}

impl Beside {
    pub fn new(id: Option<String>) -> Self {
        Self {
            id,
            ..Self::default()
        }
    }

    pub fn takes(&mut self, told: Told) {
        self.many += 1;
        self.began = self.began.or(told.at);
        self.last = told.at.or(self.last);
        if self.source.is_empty() || !is_a_role(&told.source) {
            self.source.clone_from(&told.source);
        }
        self.is_over |= told.stage.as_deref() == Some("task_notification");
        self.moments.push(Moment {
            at: told.at,
            what: told.stage.clone().unwrap_or_else(|| told.source.clone()),
            said: match &told.tool {
                Some(tool) => tool.name.clone(),
                None => match told.said.is_empty() {
                    true => says(&told.data),
                    false => first(&told.said).to_string(),
                },
            },
        });
        let more = self.moments.len().saturating_sub(MOMENTS);
        self.moments.drain(..more);
        self.data.extend(told.data);
        match told.tool {
            Some(tool) => self.calls(tool, told.source == "tool", told.at),
            None if is_a_role(&told.source) => self.speaks(&told.said, told.at),
            None if !told.said.is_empty() => {
                self.lines.extend(told.said.lines().map(str::to_string));
                let more = self.lines.len().saturating_sub(KEPT);
                self.lines.drain(..more);
                self.before += more;
            }
            None => {}
        }
        let more = self.pieces.len().saturating_sub(KEPT);
        self.pieces.drain(..more);
    }

    /// What an agent said once its turn was over: a text, where its calls are named (`[tool_use: Read]`), and what they gave.
    fn speaks(&mut self, said: &str, at: Option<i64>) {
        let (mut words, mut gave) = (Vec::new(), None::<Vec<&str>>);
        for line in said.lines() {
            let called = line.trim().strip_prefix("[tool_use:");
            if let Some(name) = called.and_then(|it| it.strip_suffix(']')) {
                self.says(&mut words);
                self.gives(&mut gave, at);
                let name = name.trim().to_string();
                let tool = BesideTool {
                    name,
                    input: None,
                    is_error: false,
                    result_head: None,
                };
                self.calls(tool, true, at);
            } else if let Some(given) = line.trim_start().strip_prefix("[tool_result]") {
                self.says(&mut words);
                self.gives(&mut gave, at);
                gave = Some(vec![given.trim_start()]);
            } else if let Some(gave) = &mut gave {
                gave.push(line);
            } else if !line.starts_with("[thinking]") {
                words.push(line);
            }
        }
        self.says(&mut words);
        self.gives(&mut gave, at);
    }

    fn says(&mut self, words: &mut Vec<&str>) {
        let said = std::mem::take(words).join("\n");
        if !said.trim().is_empty() {
            let said = said.trim().to_string();
            let piece = Piece::Text { said, draft: false };
            self.pieces.push(Arc::new(piece));
        }
    }

    fn gives(&mut self, gave: &mut Option<Vec<&str>>, at: Option<i64>) {
        if let Some(gave) = gave.take() {
            let tool = BesideTool {
                name: String::new(),
                input: None,
                is_error: false,
                result_head: Some(gave.join("\n")),
            };
            self.calls(tool, false, at);
        }
    }

    /// A call that is made, or the end of one: the last that has no answer yet, and this name when it has one.
    fn calls(&mut self, tool: BesideTool, is_made: bool, at: Option<i64>) {
        if is_made {
            *self.used.entry(tool.name.clone()).or_default() += 1;
            let call = Call {
                id: format!("{}-{}", self.id.as_deref().unwrap_or("beside"), self.many),
                tool: tool.name,
                input: tool.input.unwrap_or_default(),
                began: at,
                ..Call::default()
            };
            return self.pieces.push(Arc::new(Piece::Call(call)));
        }
        let made = self
            .pieces
            .iter_mut()
            .rev()
            .find_map(|it| match Arc::make_mut(it) {
                Piece::Call(call) => {
                    let is_it = tool.name.is_empty() || call.tool.eq_ignore_ascii_case(&tool.name);
                    (call.went == Went::Runs && is_it).then_some(call)
                }
                _ => None,
            });
        if let Some(call) = made {
            call.went = match tool.is_error {
                true => Went::Wrong,
                false => Went::Well,
            };
            call.ended = at;
            call.result = tool.result_head;
        }
    }

    fn says_it_is(&self, call: Option<&Call>) -> Option<Kind> {
        let kind = text(&self.data, "task_type")?.to_ascii_lowercase();
        let has = |any: &[&str]| any.iter().any(|it| kind.contains(it));
        if has(&["agent"]) {
            Some(Kind::Agent)
        } else if has(&["workflow", "fan"]) {
            Some(Kind::Workflow)
        } else if has(&["bash", "shell", "command", "exec"]) {
            let watches = call.is_some_and(|it| it.tool.eq_ignore_ascii_case("monitor"));
            Some(if watches { Kind::Monitor } else { Kind::Shell })
        } else if has(&["monitor", "watch"]) {
            Some(Kind::Monitor)
        } else {
            None
        }
    }

    pub fn kind(&self, call: Option<&Call>) -> Kind {
        if self.source.starts_with("system:") {
            return Kind::Notice;
        }
        if let Some(kind) = self.says_it_is(call) {
            return kind;
        }
        if self
            .data
            .get("workflow_progress")
            .is_some_and(Value::is_array)
            || text(&self.data, "workflow_name").is_some()
        {
            return Kind::Workflow;
        }
        let names = [Some(self.source.as_str()), call.map(|it| it.tool.as_str())];
        let is = |any: &[&str]| {
            let mut names = names.iter().flatten();
            names.any(|name| any.iter().any(|it| name.eq_ignore_ascii_case(it)))
        };
        if is(&["monitor"]) {
            Kind::Monitor
        } else if is(&["bash", "bashoutput", "shell", "killbash"]) || self.typed().is_some() {
            Kind::Shell
        } else if is(&["task", "agent", "subagent", "sub-agent"])
            || text(&self.data, "subagent_type").is_some()
        {
            Kind::Agent
        } else if call.is_some_and(|it| it.tool.eq_ignore_ascii_case("workflow")) {
            Kind::Workflow
        } else if is_a_role(&self.source) {
            Kind::Said
        } else {
            Kind::Other
        }
    }

    fn typed(&self) -> Option<&str> {
        text(&self.data, "command").or_else(|| text(&self.data, "cmd"))
    }

    pub fn workers(&self) -> Vec<Worker> {
        let all = self.data.get("workflow_progress").and_then(Value::as_array);
        let one = |(rank, it): (usize, &Value)| {
            let none = Fields::new();
            let it = it.as_object().unwrap_or(&none);
            let any = |names: &[&str]| names.iter().find_map(|name| text(it, name));
            let name = any(&["name", "label", "description", "agent", "subagent_type"]);
            let state = any(&["state"]).and_then(State::of);
            let does = any(&["last_tool_name", "tool", "message", "summary"]);
            Worker {
                name: name.map_or_else(|| format!("Agent {}", rank + 1), str::to_string),
                state: state
                    .or_else(|| any(&["status"]).and_then(State::of))
                    .unwrap_or(State::Runs),
                does: does.map(str::to_string),
            }
        };
        let all = all.map(Vec::as_slice).unwrap_or_default();
        all.iter().enumerate().map(one).collect()
    }

    /// What it says comes first, then what the server says of those that it follows (`known`), then how long ago it spoke.
    pub fn state(&self, call: Option<&Call>, known: Option<bool>, now: i64) -> State {
        let quiet = |since: i64| self.last.is_some_and(|last| now - last > since);
        let believed = |state: State| match state.is_open() && quiet(GONE_MS) {
            true => State::Ended,
            false => state,
        };
        if let Some(state) = text(&self.data, "status").and_then(State::of) {
            return believed(state);
        }
        if self.is_over {
            return State::Done;
        }
        if let Some(state) = together(&self.workers()) {
            return believed(state);
        }
        match call.map(|it| it.went) {
            Some(Went::Wrong) => return State::Failed,
            Some(Went::Cut) => return State::Cancelled,
            _ => {}
        }
        // The server follows commands and monitors, and nothing else.
        if matches!(self.kind(call), Kind::Shell | Kind::Monitor)
            && let Some(runs) = known
        {
            return if runs { State::Runs } else { State::Ended };
        }
        if call.is_some_and(|it| it.went == Went::Runs) {
            return State::Runs;
        }
        match quiet(QUIET_MS) {
            true => State::Ended,
            false => State::Runs,
        }
    }

    /// What it runs.
    pub fn command(&self, call: Option<&Call>) -> Option<String> {
        let typed = || {
            let call = call?;
            let is_one = ["bash", "monitor"]
                .iter()
                .any(|it| call.tool.eq_ignore_ascii_case(it));
            is_one
                .then(|| call.input.get("command")?.as_str())
                .flatten()
        };
        // An engine gives a command that was left to itself as its description, whole.
        let described = || {
            let is_one = self.kind(call) == Kind::Shell;
            is_one.then(|| text(&self.data, "description")).flatten()
        };
        let command = self.typed().or_else(typed).or_else(described)?;
        Some(command.trim().to_string())
    }

    /// What it is, in one line. None: nobody said.
    pub fn title(&self, call: Option<&Call>) -> Option<String> {
        let kind = self.kind(call);
        let asked = |name: &str| {
            call.and_then(|it| it.input.get(name))
                .and_then(Value::as_str)
        };
        let described = || text(&self.data, "description").or_else(|| asked("description"));
        let command = self.command(call);
        let title = match kind {
            Kind::Workflow => text(&self.data, "workflow_name")
                .or_else(|| asked("workflow_name"))
                .or_else(described),
            Kind::Shell => self.about(call).or(command.as_deref()),
            Kind::Monitor => described().or(command.as_deref()),
            Kind::Agent => described().or_else(|| self.of_type(call)),
            Kind::Notice => self.source.strip_prefix("system:"),
            Kind::Said => self.pieces.iter().find_map(|it| match &**it {
                Piece::Text { said, .. } => Some(said.as_str()),
                _ => None,
            }),
            Kind::Other => described()
                .or_else(|| text(&self.data, "summary"))
                .or(Some(self.source.as_str())),
        };
        title
            .map(first)
            .filter(|it| !it.is_empty())
            .map(str::to_string)
    }

    /// What a command does, in the words of its engine, which gives them at its end, or of who typed it.
    fn about<'a>(&'a self, call: Option<&'a Call>) -> Option<&'a str> {
        let command = self.command(call);
        let command = command.as_deref().unwrap_or_default();
        let asked = call
            .and_then(|it| it.input.get("description"))
            .and_then(Value::as_str);
        let said = [text(&self.data, "summary"), asked];
        let is_new = |it: &&str| it.trim() != command && it.trim() != first(command);
        said.into_iter().flatten().find(is_new)
    }

    pub fn of_type<'a>(&'a self, call: Option<&'a Call>) -> Option<&'a str> {
        let asked = || call?.input.get("subagent_type")?.as_str();
        text(&self.data, "subagent_type").or_else(asked)
    }

    /// What it answers at its end. A command only says again what it does.
    pub fn result(&self, call: Option<&Call>) -> Option<&str> {
        let is_one = !matches!(self.kind(call), Kind::Shell | Kind::Monitor);
        let said =
            is_one.then(|| text(&self.data, "result").or_else(|| text(&self.data, "summary")));
        said.flatten().map(str::trim)
    }

    pub fn field(&self, names: &[&str]) -> Option<String> {
        names.iter().find_map(|name| match self.data.get(*name)? {
            Value::String(said) if !said.trim().is_empty() => Some(said.clone()),
            Value::Number(said) => Some(said.to_string()),
            _ => None,
        })
    }

    pub fn spent(&self) -> Spent {
        let used = self.data.get("usage");
        let of = |name: &str| used.and_then(|it| it.get(name)).and_then(Value::as_u64);
        Spent {
            tokens: of("total_tokens"),
            calls: of("tool_uses"),
            ms: of("duration_ms").map(|it| it as i64),
        }
    }

    /// How long it took, as it says it, or as it was seen.
    pub fn took(&self) -> Option<i64> {
        let seen = || Some(self.last? - self.began?).filter(|it| *it > 0);
        self.spent().ms.or_else(seen)
    }

    /// The call that it makes now.
    pub fn does(&self) -> Option<&Call> {
        self.pieces.iter().rev().find_map(|it| match &**it {
            Piece::Call(call) if call.went == Went::Runs => Some(call),
            _ => None,
        })
    }
}

/// One that is under way, or that was when it was last heard of.
#[derive(Debug, Clone, PartialEq)]
pub struct Under {
    /// The call that started it, or what its engine calls it.
    pub id: String,
    pub kind: Kind,
    pub title: Option<String>,
    pub began: Option<i64>,
    /// Its agents that are done, and all of them.
    pub far: Option<(usize, usize)>,
    /// Nobody believes that it runs after this time, unless it says something again.
    pub until: Option<i64>,
}

impl Under {
    /// What is said of it while it runs. A command and a monitor are followed by the server, and are not said here.
    pub fn of(id: &str, call: Option<&Call>, beside: &Beside) -> Option<Self> {
        let kind = beside.kind(call);
        if !matches!(kind, Kind::Workflow | Kind::Agent) {
            return None;
        }
        // As if it had just been said: how long ago it was is looked at later.
        let state = beside.state(call, None, beside.last.unwrap_or_default());
        if !state.is_open() {
            return None;
        }
        let workers = beside.workers();
        let done = workers.iter().filter(|it| !it.state.is_open()).count();
        let says_so = text(&beside.data, "status").is_some() || !workers.is_empty();
        let after = if says_so { GONE_MS } else { QUIET_MS };
        Some(Self {
            id: id.to_string(),
            kind,
            title: beside.title(call),
            began: call.and_then(|it| it.began).or(beside.began),
            far: (!workers.is_empty()).then_some((done, workers.len())),
            until: beside.last.map(|it| it + after),
        })
    }
}

/// How far those of a workflow are, together.
fn together(all: &[Worker]) -> Option<State> {
    let any = |state: State| all.iter().any(|it| it.state == state);
    let every = |state: State| all.iter().all(|it| it.state == state);
    if all.is_empty() {
        None
    } else if every(State::Waits) {
        Some(State::Waits)
    } else if any(State::Runs) || any(State::Waits) {
        Some(State::Runs)
    } else if any(State::Failed) {
        Some(State::Failed)
    } else if every(State::Cancelled) {
        Some(State::Cancelled)
    } else {
        Some(State::Done)
    }
}

pub fn first(said: &str) -> &str {
    let mut lines = said.lines().map(str::trim);
    lines.find(|it| !it.is_empty()).unwrap_or_default()
}

/// What nobody reads: what an engine needs to find its own.
const OF_THE_ENGINE: [&str; 11] = [
    "type",
    "subtype",
    "uuid",
    "session_id",
    "workflow_progress",
    "usage",
    "data",
    "tool_use_id",
    "parent_tool_use_id",
    "received_at",
    "skip_transcript",
];

/// What it says of itself that is short enough: names, and what they are.
pub fn facts(data: &Fields) -> Vec<(String, String)> {
    let one = |said: &Value| match said {
        Value::String(it) if !it.trim().is_empty() => Some(it.trim().to_string()),
        Value::Number(it) => Some(it.to_string()),
        Value::Bool(it) => Some(it.to_string()),
        _ => None,
    };
    let mut all = Vec::new();
    for (name, said) in data {
        if OF_THE_ENGINE.contains(&name.as_str()) {
            continue;
        }
        match said {
            Value::Array(list) => {
                let list: Vec<String> = list.iter().filter_map(one).collect();
                all.extend((!list.is_empty()).then(|| (name.clone(), list.join(", "))));
            }
            Value::Object(inside) => {
                let inside = inside
                    .iter()
                    .filter_map(|(it, said)| Some((it, one(said)?)));
                all.extend(inside.map(|(it, said)| (format!("{name}.{it}"), said)));
            }
            said => all.extend(one(said).map(|it| (name.clone(), it))),
        }
    }
    all
}

fn says(data: &Fields) -> String {
    let known = ["last_tool_name", "summary", "description"];
    let said = known.iter().find_map(|name| text(data, name));
    said.map(first).unwrap_or_default().to_string()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn told(all: &[Value]) -> Beside {
        let mut beside = Beside::new(Some("c".into()));
        for (rank, said) in all.iter().enumerate() {
            let said: Statement = serde_json::from_value(said.clone()).unwrap();
            beside.takes(Told::of(&said, Some(rank as i64 * 1_000)).unwrap());
        }
        beside
    }

    fn stage(subtype: &str, data: Value) -> Value {
        json!({"type": "workflow", "subtype": subtype, "data": data})
    }

    fn output(source: &str, content: &str) -> Value {
        json!({"type": "background_output", "source": source, "content": content, "correlation_id": "c", "received_at": "x"})
    }

    #[test]
    fn a_command_is_not_a_workflow() {
        let script = "cd front\ncargo test";
        let started = json!({"task_id": "t", "tool_use_id": "c", "task_type": "local_bash", "description": script});
        let mut all = vec![stage("task_started", started)];
        let beside = told(&all);
        assert_eq!(beside.kind(None), Kind::Shell);
        assert_eq!(beside.title(None).as_deref(), Some("cd front"));
        assert_eq!(beside.command(None).as_deref(), Some(script));
        assert_eq!(beside.state(None, None, 0), State::Runs);
        // The server follows them.
        assert_eq!(beside.state(None, Some(false), 0), State::Ended);
        assert_eq!(beside.state(None, Some(true), 1_000_000), State::Runs);
        assert_eq!(beside.state(None, None, 1_000_000), State::Ended);

        // Its end is told between two turns, as a text.
        let end = json!({"task_id": "t", "tool_use_id": "c", "status": "failed", "summary": "Test the front", "output_file": "/tmp/t"});
        all.push(output("system:task_notification", &end.to_string()));
        let beside = told(&all);
        assert_eq!(beside.state(None, Some(true), 0), State::Failed);
        assert_eq!(beside.title(None).as_deref(), Some("Test the front"));
        assert_eq!(beside.result(None), None, "it is not an answer");
        assert_eq!(beside.took(), Some(1_000));
        // What changed is all that is told.
        let patch = json!({"task_id": "t", "patch": {"status": "killed"}});
        assert_eq!(
            told(&[stage("task_updated", patch)]).state(None, None, 0),
            State::Failed
        );
    }

    #[test]
    fn a_workflow_is_as_far_as_its_agents() {
        let with = |states: &[&str]| {
            let all: Vec<Value> = states
                .iter()
                .map(|it| json!({"label": "one", "state": it, "last_tool_name": "Read"}))
                .collect();
            told(&[stage(
                "task_progress",
                json!({"workflow_name": "Review", "workflow_progress": all}),
            )])
        };
        let beside = with(&["done", "start", "queued"]);
        assert_eq!(beside.kind(None), Kind::Workflow);
        assert_eq!(beside.title(None).as_deref(), Some("Review"));
        assert_eq!(beside.workers()[0].does.as_deref(), Some("Read"));
        let state = |states: &[&str]| with(states).state(None, None, 1_000_000);
        // What said that it goes on, and then nothing for an hour, does not.
        assert_eq!(state(&["done", "start", "queued"]), State::Runs);
        let gone = beside.state(None, None, GONE_MS * 2);
        assert_eq!(gone, State::Ended);
        let under = Under::of("c", None, &beside).unwrap();
        assert_eq!((under.far, under.until), (Some((1, 3)), Some(GONE_MS)));
        assert_eq!(Under::of("c", None, &with(&["done"])), None);
        assert_eq!(state(&["queued", "queued"]), State::Waits);
        assert_eq!(state(&["done", "failed"]), State::Failed);
        assert_eq!(state(&["done", "done"]), State::Done);
    }

    #[test]
    fn what_an_agent_does_after_its_turn_is_drawn_as_during_it() {
        let call = |id: &str| Call {
            id: id.into(),
            tool: "Agent".into(),
            input: json!({"description": "Look", "subagent_type": "Explore"}),
            went: Went::Well,
            ..Call::default()
        };
        let mut all = vec![
            output("assistant", "I look.\n[tool_use: Read]"),
            output("tool_result", "[tool_result] 1 a\n2 b"),
            output("assistant", "[thinking] so\n[tool_use: Grep]"),
        ];
        let beside = told(&all);
        let agent = call("c");
        assert_eq!(beside.kind(Some(&agent)), Kind::Agent);
        assert_eq!(beside.title(Some(&agent)).as_deref(), Some("Look"));
        assert_eq!(beside.kind(None), Kind::Said);
        assert_eq!(beside.pieces.len(), 3);
        let Piece::Call(read) = &*beside.pieces[1] else {
            panic!("{beside:?}");
        };
        assert_eq!(
            (read.went, read.result.as_deref()),
            (Went::Well, Some("1 a\n2 b"))
        );
        assert_eq!(beside.does().unwrap().tool, "Grep");
        // An engine that says its calls apart gives their input too.
        all.push(json!({"type": "background_output", "source": "tool_result", "content": "", "tool": {"name": "Grep", "is_error": true, "result_head": "no"}}));
        all.push(json!({"type": "background_output", "source": "tool", "content": "", "tool": {"name": "Read", "input": {"file_path": "a"}}}));
        let beside = told(&all);
        let Piece::Call(read) = &*beside.pieces[3] else {
            panic!("{beside:?}");
        };
        assert_eq!(read.input["file_path"], "a");
        assert_eq!(beside.used["Read"], 2);
        assert_eq!(beside.does().unwrap().tool, "Read");
        let end = json!({"tool_use_id": "c", "status": "completed", "summary": "Two."});
        all.push(stage("task_notification", end));
        assert_eq!(told(&all).result(Some(&agent)), Some("Two."));
    }

    #[test]
    fn what_is_printed_stays_as_it_is() {
        let line = r#"{"level": "info"}"#;
        let many: Vec<Value> = (0..KEPT + 5).map(|_| output("Monitor", line)).collect();
        let beside = told(&many);
        assert_eq!((beside.lines.len(), beside.before), (KEPT, 5));
        assert_eq!(beside.lines[0], line);
        assert_eq!((beside.many, beside.moments.len()), (KEPT + 5, MOMENTS));
        assert_eq!(beside.kind(None), Kind::Monitor);
        // Unless it is a word of the engine.
        let end =
            "<task-notification><task-id>t</task-id><status>completed</status></task-notification>";
        let beside = told(&[output("Bash", end)]);
        assert_eq!(beside.data["task_id"], "t");
        assert_eq!(beside.state(None, Some(true), 0), State::Done);
        assert!(beside.lines.is_empty());
        assert_eq!(tagged("<a> b"), None);
        assert_eq!(
            told(&[output("system:status", "{}")]).kind(None),
            Kind::Notice
        );
    }

    #[test]
    fn what_it_says_of_itself_is_read_without_its_form() {
        let data = json!({"uuid": "u", "status": "done", "files": ["a", "b"], "at": {"line": 3}, "deep": [{"a": 1}], "none": null});
        let facts = facts(data.as_object().unwrap());
        let facts: Vec<String> = facts.into_iter().map(|(a, b)| format!("{a}={b}")).collect();
        // In the order of whoever said it.
        assert_eq!(facts, ["status=done", "files=a, b", "at.line=3"]);
    }
}
