//! When everything happened: what was asked, called and waited for, each from its start to its end, and how it is laid out
//! along one line of time.
//!
//! It is read from the events, and not from the turns: they say when. Long silences are cut from the line, and what went on
//! at the same time is on rows of its own, one over the other. Nothing here knows a browser.

use std::collections::HashMap;

use po_contract::conversations::{HistoryEvent, Statement};
use serde_json::Value;

use super::message::Message;

/// So much of what a call was given, or gave back, is kept to be looked at.
const KEPT: usize = 4_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    /// From a question to the last thing that was done for it.
    Turn,
    Call,
    Agent,
    /// It waited for somebody.
    Wait,
    /// Something that is said of the conversation.
    Word,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Runs,
    Waits,
    Done,
    Wrong,
    /// It was stopped, or refused.
    Cut,
    /// Nothing says how it ended.
    Unknown,
}

/// What it is called. What is said in the language of whoever reads is not said here.
#[derive(Debug, Clone, PartialEq)]
pub enum Label {
    /// The first line of what was asked.
    Asked(String),
    /// A tool, and what tells this call from another one.
    Tool(String, String),
    Permission(String),
    Question(String),
    Wrong(String),
    Model(String),
    Effort(String),
    /// From an engine to another one.
    Moved(String, String),
    Compacted,
    Outage(String),
    Closed,
}

/// What the engine says of the run of a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ran {
    /// Nothing: its start is when it was called.
    Unsaid,
    /// It is drawn from when it really started.
    Seen,
    /// It ended, and the engine did not see it start.
    Unseen,
    Refused,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub id: String,
    pub kind: Kind,
    pub state: State,
    pub label: Label,
    /// Milliseconds since the epoch.
    pub from: i64,
    /// None: it goes on.
    pub to: Option<i64>,
    /// What caused it: an agent, or the turn.
    pub parent: Option<String>,
    /// The call that it is, or that it is about: it is in the conversation.
    pub call: Option<String>,
    pub ran: Ran,
    pub model: Option<String>,
    pub engine: Option<String>,
    pub given: Option<String>,
    pub gave: Option<String>,
}

impl Span {
    pub fn is_open(&self) -> bool {
        self.to.is_none() && matches!(self.state, State::Runs | State::Waits)
    }

    /// Where it ends when one looks at `now`. A clock that is behind the server's does not turn it round.
    pub fn end(&self, now: i64) -> i64 {
        match self.to {
            Some(to) => to.max(self.from),
            None if self.is_open() => now.max(self.from),
            None => self.from,
        }
    }
}

fn first_line(text: &str) -> String {
    let line = text.lines().map(str::trim).find(|it| !it.is_empty());
    line.unwrap_or_default().chars().take(120).collect()
}

fn kept(text: &str) -> Option<String> {
    let text = text.trim();
    (!text.is_empty()).then(|| match text.char_indices().nth(KEPT) {
        Some((at, _)) => format!("{}…", &text[..at]),
        None => text.to_string(),
    })
}

/// What tells a call from another one of the same tool.
fn gist(input: &Value) -> String {
    let says = [
        "description",
        "command",
        "file_path",
        "path",
        "pattern",
        "query",
        "url",
        "title",
        "action",
        "prompt",
    ];
    let said = says.iter().find_map(|name| input.get(name)?.as_str());
    said.map(first_line).unwrap_or_default()
}

fn given(input: &Value) -> Option<String> {
    match input {
        Value::Null => None,
        Value::Object(all) if all.is_empty() => None,
        it => kept(&serde_json::to_string_pretty(it).unwrap_or_default()),
    }
}

/// The words of a result: a text, or the texts of its parts.
fn words(result: &Value) -> Option<String> {
    match result {
        Value::String(it) => kept(it),
        Value::Array(all) => {
            let texts = all.iter().filter_map(|it| it.get("text")?.as_str());
            kept(&texts.collect::<Vec<_>>().join("\n"))
        }
        Value::Null => None,
        it => kept(&it.to_string()),
    }
}

/// The same event, without the words that nothing here shows: all of a long conversation is kept that way.
pub fn light(mut said: HistoryEvent) -> HistoryEvent {
    let shorter = |it: &mut Value| {
        if let Value::String(text) = it
            && text.len() > KEPT
        {
            *text = kept(text).unwrap_or_default();
        }
    };
    match &mut said.event {
        Statement::AssistantText { content, .. } | Statement::Thinking { content, .. } => {
            *content = String::new();
        }
        Statement::ToolResult { result, .. } => {
            *result = words(result).map_or(Value::Null, Value::String);
        }
        Statement::ToolUse { input, .. } | Statement::ToolUseInputResolved { input, .. } => {
            if let Value::Object(all) = input {
                all.values_mut().for_each(shorter);
            }
        }
        _ => {}
    }
    said
}

/// Reads events, in the order in which they were said.
#[derive(Default)]
struct Reader {
    spans: Vec<Span>,
    /// Where each is, by its id.
    known: HashMap<String, usize>,
    turn: Option<usize>,
    /// When the last thing was said.
    last: i64,
    model: Option<String>,
    engine: Option<String>,
    compacts: Option<usize>,
    /// The question that the next message answers.
    asks: Option<usize>,
}

impl Reader {
    fn puts(&mut self, id: String, kind: Kind, state: State, label: Label) -> &mut Span {
        let parent = self.turn.map(|it| self.spans[it].id.clone());
        let at = self.spans.len();
        self.known.insert(id.clone(), at);
        self.spans.push(Span {
            id,
            kind,
            state,
            label,
            from: self.last,
            to: None,
            parent: parent.filter(|_| kind != Kind::Turn),
            call: None,
            ran: Ran::Unsaid,
            model: self.model.clone(),
            engine: self.engine.clone(),
            given: None,
            gave: None,
        });
        &mut self.spans[at]
    }

    /// Something that happened at once.
    fn says(&mut self, id: String, state: State, label: Label) {
        let last = self.last;
        self.puts(id, Kind::Word, state, label).to = Some(last);
    }

    fn one(&mut self, id: &str) -> Option<&mut Span> {
        let at = *self.known.get(id)?;
        self.spans.get_mut(at)
    }

    fn ends(&mut self, id: &str, state: State) {
        let last = self.last;
        if let Some(it) = self.one(id).filter(|it| it.to.is_none()) {
            (it.to, it.state) = (Some(last), state);
        }
    }

    /// Its last thing is its end, and what it left open will not be answered.
    fn ends_turn(&mut self, state: State) {
        let last = self.last;
        let Some(at) = self.turn else { return };
        if self.spans[at].to.is_none() {
            (self.spans[at].to, self.spans[at].state) = (Some(last), state);
        }
        for it in &mut self.spans[at + 1..] {
            if it.to.is_none() && it.kind != Kind::Word {
                it.to = matches!(it.state, State::Waits).then_some(last);
                it.state = State::Unknown;
            }
        }
    }

    fn hears(&mut self, said: &HistoryEvent, rank: usize) {
        if let Some(at) = said.created_at {
            self.last = self.last.max((at * 1_000.0) as i64);
        }
        // The same event has the same name, read again or told.
        let name = |what: &str| match said.seq {
            0 => format!("{what}:+{rank}"),
            seq => format!("{what}:{seq}"),
        };
        match &said.event {
            Statement::UserMessage { content } => {
                if let Some(at) = self.asks.take() {
                    (self.spans[at].to, self.spans[at].state) = (Some(self.last), State::Done);
                }
                self.ends_turn(State::Done);
                let text = Message::of(content).text;
                self.turn = None;
                let turn = self.puts(
                    name("turn"),
                    Kind::Turn,
                    State::Runs,
                    Label::Asked(first_line(&text)),
                );
                turn.given = kept(&text);
                self.turn = Some(self.spans.len() - 1);
            }
            Statement::ToolUse {
                id,
                tool,
                input,
                parent_tool_use_id: by,
                ..
            } if !self.known.contains_key(id) => {
                let is_agent = ["task", "agent"]
                    .iter()
                    .any(|it| tool.eq_ignore_ascii_case(it));
                let kind = if is_agent { Kind::Agent } else { Kind::Call };
                let by = by.clone().filter(|it| self.known.contains_key(it));
                let label = Label::Tool(tool.clone(), gist(input));
                let span = self.puts(id.clone(), kind, State::Runs, label);
                span.call = Some(id.clone());
                span.given = given(input);
                if by.is_some() {
                    span.parent = by;
                }
            }
            Statement::ToolUseInputResolved { id, input } => {
                if let Some(it) = self.one(id) {
                    if let Label::Tool(_, says) = &mut it.label {
                        *says = gist(input);
                    }
                    it.given = given(input);
                }
            }
            Statement::ToolResult {
                id,
                result,
                is_error,
            } => {
                let state = if *is_error { State::Wrong } else { State::Done };
                self.ends(id, state);
                let last = self.last;
                let asks = format!("asks:{id}");
                if let Some(it) = self.one(&asks).filter(|it| it.to.is_none()) {
                    (it.to, it.state) = (Some(last), State::Done);
                }
                if let Some(it) = self.one(id) {
                    it.gave = words(result);
                    // A call that somebody refused has an answer too, and did not fail.
                    if it.ran != Ran::Refused {
                        it.state = state;
                    }
                }
            }
            Statement::ToolCancelled { id } => self.ends(id, State::Cut),
            Statement::ToolTiming {
                id,
                run_started_at,
                ended_at,
            } => {
                let ms = |at: f64| (at * 1_000.0) as i64;
                if let Some(it) = self.one(id).filter(|it| it.ran != Ran::Refused) {
                    it.ran = match run_started_at {
                        Some(from) => {
                            it.from = ms(*from);
                            Ran::Seen
                        }
                        None => Ran::Unseen,
                    };
                    it.to = Some(ms(*ended_at).max(it.from));
                    if it.state == State::Runs {
                        it.state = State::Done;
                    }
                }
            }
            Statement::PermissionRequest {
                id,
                tool,
                input,
                tool_use_id,
                ..
            } => {
                let call = tool_use_id.clone();
                let by = call.clone().and_then(|it| self.one(&it)?.parent.clone());
                let label = Label::Permission(tool.clone());
                let span = self.puts(format!("permit:{id}"), Kind::Wait, State::Waits, label);
                span.given = given(input);
                span.call = call;
                if by.is_some() {
                    span.parent = by;
                }
            }
            Statement::PermissionDecision { id, allow, .. } => {
                let state = if *allow { State::Done } else { State::Cut };
                let id = format!("permit:{id}");
                self.ends(&id, state);
                let call = self.one(&id).and_then(|it| it.call.clone());
                if let Some(it) = call
                    .filter(|_| !allow)
                    .and_then(|it| self.one(&it).map(|_| it))
                {
                    self.ends(&it, State::Cut);
                    if let Some(it) = self.one(&it) {
                        it.ran = Ran::Refused;
                    }
                }
            }
            Statement::AskUserQuestion {
                tool_call_id,
                questions,
                synthetic,
                ..
            } => {
                let first = questions.get(0).and_then(|it| it.get("question")?.as_str());
                let label = Label::Question(first_line(first.unwrap_or_default()));
                let id = match tool_call_id.is_empty() {
                    true => name("asks"),
                    false => format!("asks:{tool_call_id}"),
                };
                if self.known.contains_key(&id) {
                    return;
                }
                let span = self.puts(id, Kind::Wait, State::Waits, label);
                span.call = Some(tool_call_id.clone()).filter(|it| !it.is_empty());
                if synthetic.unwrap_or_default() {
                    self.asks = Some(self.spans.len() - 1);
                }
            }
            Statement::Result {
                is_error, model, ..
            } => {
                // A question that has no call of its own is still there after its turn.
                let asks = self.asks.map(|at| self.spans[at].clone());
                self.ends_turn(if *is_error { State::Wrong } else { State::Done });
                if let Some((at, it)) = self.asks.zip(asks) {
                    self.spans[at] = it;
                }
                if let (Some(at), Some(_)) = (self.turn, model) {
                    self.spans[at].model = model.clone();
                }
            }
            Statement::SystemInit {
                model, provider, ..
            } => {
                if model.is_some() {
                    self.model = model.clone();
                }
                if let Some(it) = provider {
                    self.engine = Some(it.id.clone());
                }
                // It was asked before its program said what it is.
                if let Some(at) = self.turn {
                    let turn = &mut self.spans[at];
                    turn.model = turn.model.take().or(self.model.clone());
                    turn.engine = turn.engine.take().or(self.engine.clone());
                }
            }
            Statement::ModelChanged { model } => {
                self.model = Some(model.clone());
                self.says(name("model"), State::Done, Label::Model(model.clone()));
            }
            Statement::EffortChanged {
                effort: Some(it), ..
            } => self.says(name("effort"), State::Done, Label::Effort(it.clone())),
            Statement::ProviderSwitched {
                from_provider: from,
                to_provider: to,
                ..
            }
            | Statement::ConversationRelayed {
                from_provider: from,
                to_provider: to,
                ..
            } => {
                self.engine = Some(to.clone());
                let label = Label::Moved(from.clone(), to.clone());
                self.says(name("moved"), State::Done, label);
            }
            Statement::CompactionStarted => {
                self.puts(name("compacts"), Kind::Word, State::Runs, Label::Compacted);
                self.compacts = Some(self.spans.len() - 1);
            }
            Statement::CompactBoundary { .. } => match self.compacts.take() {
                Some(at) => {
                    (self.spans[at].to, self.spans[at].state) = (Some(self.last), State::Done);
                }
                None => self.says(name("compacts"), State::Done, Label::Compacted),
            },
            Statement::ProviderOutage {
                provider_id,
                phase,
                cause,
                ..
            } => {
                let id = format!("outage:{provider_id}");
                match phase.as_str() {
                    "up" => {
                        self.ends(&id, State::Wrong);
                        self.known.remove(&id);
                    }
                    _ if self.known.contains_key(&id) => {}
                    _ => {
                        let label = Label::Outage(provider_id.clone());
                        let gave = cause.clone();
                        self.puts(id, Kind::Word, State::Wrong, label).gave = gave;
                    }
                }
            }
            Statement::Error { message, .. } | Statement::SessionError { message, .. } => {
                let label = Label::Wrong(first_line(message));
                self.says(name("wrong"), State::Wrong, label);
                if let Some(it) = self.spans.last_mut() {
                    it.gave = kept(message);
                }
            }
            Statement::SessionClosed { .. } => {
                self.says(name("closed"), State::Done, Label::Closed);
            }
            _ => {}
        }
    }
}

/// All that these events say of the time. `works`: the last turn goes on.
pub fn spans<'a>(events: impl Iterator<Item = &'a HistoryEvent>, works: bool) -> Vec<Span> {
    let mut reader = Reader::default();
    for (rank, said) in events.enumerate() {
        reader.hears(said, rank);
    }
    if !works {
        // What asks is still there; the rest of what is open will not go on.
        let waits = |it: &Span| it.state == State::Waits && it.kind == Kind::Wait;
        let last = reader.last;
        for it in reader.spans.iter_mut().filter(|it| it.to.is_none()) {
            if it.kind == Kind::Turn {
                (it.to, it.state) = (Some(last), State::Done);
            } else if !waits(it) {
                it.state = match it.state {
                    State::Runs => State::Unknown,
                    other => other,
                };
            }
        }
    }
    // Two outages of the same engine have the same name.
    let mut names: HashMap<String, usize> = HashMap::new();
    for it in &mut reader.spans {
        let n = names.entry(it.id.clone()).or_default();
        *n += 1;
        if *n > 1 {
            it.id = format!("{}#{n}", it.id);
        }
    }
    reader.spans.retain(|it| it.from > 0);
    reader.spans
}

// ============================================================================
// The line of time
// ============================================================================

/// A silence that is longer than this is cut, and is then worth that much, in milliseconds.
const SILENCE: i64 = 30_000;
const CUT: f64 = 4_000.0;
/// The line is never shorter than this: one instant is not a bar over all of it.
const SHORTEST: f64 = 1_000.0;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Stretch {
    from: i64,
    to: i64,
    at: f64,
}

/// A silence that was cut, where it is on the line and how long it was.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gap {
    pub at: f64,
    pub width: f64,
    pub ms: i64,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Axis {
    all: Vec<Stretch>,
    pub total: f64,
}

impl Axis {
    pub fn of(times: impl Iterator<Item = (i64, i64)>) -> Self {
        let mut times: Vec<_> = times.map(|(from, to)| (from, to.max(from))).collect();
        times.sort_unstable();
        let mut all: Vec<Stretch> = Vec::new();
        for (from, to) in times {
            match all.last_mut() {
                Some(last) if from - last.to <= SILENCE => last.to = last.to.max(to),
                _ => all.push(Stretch { from, to, at: 0.0 }),
            }
        }
        let mut at = 0.0;
        for it in &mut all {
            it.at = at;
            at += (it.to - it.from) as f64 + CUT;
        }
        Self {
            total: (at - CUT).max(SHORTEST),
            all,
        }
    }

    pub fn first(&self) -> i64 {
        self.all.first().map_or(0, |it| it.from)
    }

    pub fn gaps(&self) -> impl Iterator<Item = Gap> + '_ {
        self.all.windows(2).map(|two| Gap {
            at: two[1].at - CUT,
            width: CUT,
            ms: two[1].from - two[0].to,
        })
    }

    /// Where a time is on the line.
    pub fn at(&self, time: i64) -> f64 {
        let rank = self.all.partition_point(|it| it.from <= time);
        let Some(here) = rank.checked_sub(1).map(|it| self.all[it]) else {
            return 0.0;
        };
        if time <= here.to {
            return here.at + (time - here.from) as f64;
        }
        let end = here.at + (here.to - here.from) as f64;
        match self.all.get(rank) {
            Some(next) => end + (time - here.to) as f64 / (next.from - here.to) as f64 * CUT,
            None => end,
        }
    }

    /// What time it is there.
    pub fn time(&self, at: f64) -> i64 {
        let rank = self.all.partition_point(|it| it.at <= at);
        let Some(here) = rank.checked_sub(1).map(|it| self.all[it]) else {
            return self.first();
        };
        let long = (here.to - here.from) as f64;
        let past = at - here.at - long;
        match self.all.get(rank) {
            Some(next) if past > 0.0 => {
                here.to + (past / CUT * (next.from - here.to) as f64).round() as i64
            }
            _ => here.from + (at - here.at).round() as i64,
        }
    }
}

/// The part of the line that one looks at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View {
    pub from: f64,
    pub to: f64,
}

/// Nothing is looked at closer than this, in milliseconds.
const CLOSEST: f64 = 20.0;

impl View {
    pub fn all(total: f64) -> Self {
        Self {
            from: 0.0,
            to: total,
        }
    }

    pub fn width(self) -> f64 {
        self.to - self.from
    }

    pub fn is_all(self, total: f64) -> bool {
        self.from <= 0.5 && self.to >= total - 0.5
    }

    fn within(self, total: f64) -> Self {
        let width = self.width().clamp(CLOSEST.min(total), total);
        let from = self.from.clamp(0.0, total - width);
        Self {
            from,
            to: from + width,
        }
    }

    /// Closer, around what is at `share` of it, which stays where it is.
    pub fn zoomed(self, by: f64, share: f64, total: f64) -> Self {
        let width = (self.width() / by).clamp(CLOSEST.min(total), total);
        let from = self.from + share.clamp(0.0, 1.0) * (self.width() - width);
        Self {
            from,
            to: from + width,
        }
        .within(total)
    }

    /// Later by so much of its width.
    pub fn moved(self, share: f64, total: f64) -> Self {
        let by = self.width() * share;
        Self {
            from: self.from + by,
            to: self.to + by,
        }
        .within(total)
    }

    /// All of this, with some room around.
    pub fn around(from: f64, to: f64, total: f64) -> Self {
        let room = (to - from).max(CLOSEST) * 0.08;
        Self {
            from: from - room,
            to: to.max(from + CLOSEST) + room,
        }
        .within(total)
    }

    /// As wide, with this in it.
    pub fn with(self, from: f64, to: f64, total: f64) -> Self {
        if to >= self.from && from <= self.to {
            return self;
        }
        let middle = match to - from > self.width() {
            true => from + self.width() / 2.0,
            false => (from + to) / 2.0,
        };
        self.centred(middle, total)
    }

    pub fn centred(self, at: f64, total: f64) -> Self {
        let half = self.width() / 2.0;
        Self {
            from: at - half,
            to: at + half,
        }
        .within(total)
    }

    /// Two fingers: what was under each stays under it. The places are shares of the width.
    pub fn pinched(self, was: (f64, f64), now: (f64, f64), total: f64) -> Self {
        let order = |(a, b): (f64, f64)| if a <= b { (a, b) } else { (b, a) };
        let (was, now) = (order(was), order(now));
        let (before, after) = (was.1 - was.0, now.1 - now.0);
        if before < 0.01 || after < 0.01 {
            return self.moved((was.0 + was.1 - now.0 - now.1) / 2.0, total);
        }
        let width = (self.width() * before / after).clamp(CLOSEST.min(total), total);
        let from = self.from + was.0 * self.width() - now.0 * width;
        Self {
            from,
            to: from + width,
        }
        .within(total)
    }

    /// As wide, at the end.
    pub fn at_the_end(self, total: f64) -> Self {
        Self {
            from: total - self.width(),
            to: total,
        }
        .within(total)
    }

    /// Where it is in what one looks at, from 0 to 1. It can be out of it.
    pub fn share(self, at: f64) -> f64 {
        (at - self.from) / self.width()
    }
}

/// A time that is written over the line: where it is, and how long after the start.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tick {
    pub share: f64,
    pub since: i64,
}

/// Round times, so far one from the other that they can be read: `room` is what one of them takes, as a share of the width.
pub fn ticks(axis: &Axis, view: View, room: f64) -> (i64, Vec<Tick>) {
    const ROUND: [i64; 26] = [
        1, 2, 5, 10, 20, 50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 15_000, 30_000, 60_000,
        120_000, 300_000, 600_000, 900_000, 1_800_000, 3_600_000, 7_200_000, 14_400_000,
        43_200_000, 86_400_000,
    ];
    let least = view.width() * room;
    let step = ROUND.into_iter().find(|it| *it as f64 >= least);
    let step = step.unwrap_or(ROUND[ROUND.len() - 1]);
    let first = axis.first();
    let mut all: Vec<Tick> = Vec::new();
    for it in &axis.all {
        let end = it.at + (it.to - it.from) as f64;
        if end < view.from || it.at > view.to {
            continue;
        }
        let from = it.from + (view.from - it.at).max(0.0) as i64;
        let to = it.from + (view.to.min(end) - it.at) as i64;
        let next = (from - first).div_euclid(step) * step + first;
        let round = (0..400).map(|n| next + n * step);
        let round = round.skip_while(|at| *at < from).take_while(|at| *at <= to);
        // Where a silence ends, one says when it is.
        let starts = (it.at >= view.from).then_some(it.from);
        for at in starts.into_iter().chain(round) {
            let share = view.share(it.at + (at - it.from) as f64);
            if all
                .last()
                .is_none_or(|last| share - last.share >= room * 0.8)
            {
                all.push(Tick {
                    share,
                    since: at - first,
                });
            }
        }
    }
    (step, all)
}

// ============================================================================
// The rows
// ============================================================================

/// What a row is of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Family {
    Turns,
    Calls,
    Agents,
    /// The calls of one agent: its rank among the spans.
    Of(usize),
    Waits,
    Words,
}

/// One line of bars, none over another.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub family: Family,
    /// Its rank in its family, and how many there are.
    pub rank: usize,
    pub many: usize,
    /// The ranks of its spans, in the order of time.
    pub spans: Vec<usize>,
}

/// What went on at the same time is on rows of its own, and nothing else is: two rows say that two things went together.
pub fn rows(spans: &[Span], now: i64) -> Vec<Row> {
    let ranks: HashMap<&str, usize> = spans
        .iter()
        .enumerate()
        .map(|(n, it)| (&*it.id, n))
        .collect();
    let agent = |it: &Span| {
        let by = *ranks.get(it.parent.as_deref()?)?;
        (spans[by].kind == Kind::Agent).then_some(by)
    };
    let mut families: Vec<(Family, Vec<usize>)> = Vec::new();
    for (rank, it) in spans.iter().enumerate() {
        let family = match it.kind {
            Kind::Turn => Family::Turns,
            Kind::Call => agent(it).map_or(Family::Calls, Family::Of),
            Kind::Agent => Family::Agents,
            Kind::Wait => Family::Waits,
            Kind::Word => Family::Words,
        };
        match families.iter_mut().find(|(known, _)| *known == family) {
            Some((_, all)) => all.push(rank),
            None => families.push((family, vec![rank])),
        }
    }
    families.sort_by_key(|(family, _)| match family {
        Family::Turns => (0, 0),
        Family::Calls => (1, 0),
        Family::Agents => (2, 0),
        Family::Of(by) => (3, *by),
        Family::Waits => (4, 0),
        Family::Words => (5, 0),
    });
    let mut out = Vec::new();
    for (family, mut all) in families {
        all.sort_by_key(|it| spans[*it].from);
        let mut packed: Vec<(i64, Vec<usize>)> = Vec::new();
        for rank in all {
            let it = &spans[rank];
            // One that goes on takes its row until its end, which nobody knows.
            let end = match it.is_open() {
                true => i64::MAX,
                false => it.end(now).max(it.from + 1),
            };
            match packed.iter_mut().find(|(to, _)| *to <= it.from) {
                Some((to, row)) => {
                    *to = end;
                    row.push(rank);
                }
                None => packed.push((end, vec![rank])),
            }
        }
        let many = packed.len();
        out.extend(
            packed
                .into_iter()
                .enumerate()
                .map(|(rank, (_, spans))| Row {
                    family,
                    rank,
                    many,
                    spans,
                }),
        );
    }
    out
}

/// One of the tree: what it caused comes after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Branch {
    pub span: usize,
    pub depth: usize,
    /// So many come from it, however far.
    pub under: usize,
}

pub fn tree(spans: &[Span]) -> Vec<Branch> {
    fn put(span: usize, depth: usize, its: &[Vec<usize>], out: &mut Vec<Branch>) {
        let here = out.len();
        out.push(Branch {
            span,
            depth,
            under: 0,
        });
        for one in &its[span] {
            put(*one, depth + 1, its, out);
        }
        out[here].under = out.len() - here - 1;
    }
    let ranks: HashMap<&str, usize> = spans
        .iter()
        .enumerate()
        .map(|(n, it)| (&*it.id, n))
        .collect();
    let mut its = vec![Vec::new(); spans.len()];
    let mut first = Vec::new();
    for (rank, it) in spans.iter().enumerate() {
        let by = it.parent.as_deref().and_then(|it| ranks.get(it));
        // What caused it came before it: nothing goes round.
        match by.filter(|by| **by < rank) {
            Some(by) => its[*by].push(rank),
            None => first.push(rank),
        }
    }
    // A conversation that one opened is known after the rest.
    its.iter_mut()
        .for_each(|all| all.sort_by_key(|it| spans[*it].from));
    let mut out = Vec::with_capacity(spans.len());
    for one in first {
        put(one, 0, &its, &mut out);
    }
    out
}

/// What is drawn of a row: a bar, or several that are too small to be told apart.
#[derive(Debug, Clone, PartialEq)]
pub struct Bar {
    /// Shares of the width that one looks at.
    pub from: f64,
    pub to: f64,
    /// The first of them, and how many there are.
    pub span: usize,
    pub many: usize,
}

/// Marks that are one take so many times the width of a mark at most: how many there are is said along the line.
const TOGETHER: f64 = 5.0;

/// The bars of a row that are in `view`. `least`: under this share of the width, a bar is a mark, and marks that touch are one.
pub fn bars(
    row: &[usize],
    spans: &[Span],
    axis: &Axis,
    view: View,
    now: i64,
    least: f64,
) -> Vec<Bar> {
    let mut all: Vec<Bar> = Vec::new();
    let mut last_is_small = false;
    for rank in row {
        let it = &spans[*rank];
        let (from, to) = (
            view.share(axis.at(it.from)),
            view.share(axis.at(it.end(now))),
        );
        if to < 0.0 || from > 1.0 {
            continue;
        }
        let is_small = to - from < least;
        match all.last_mut() {
            Some(last)
                if is_small
                    && last_is_small
                    && from - last.to < least
                    && to - last.from <= least * TOGETHER =>
            {
                last.to = last.to.max(to);
                last.many += 1;
            }
            _ => {
                last_is_small = is_small;
                all.push(Bar {
                    from,
                    to,
                    span: *rank,
                    many: 1,
                });
            }
        }
    }
    all
}

/// How many calls went on at once, in `parts` equal parts of the line.
pub fn at_once(spans: &[Span], axis: &Axis, now: i64, parts: usize) -> Vec<usize> {
    let mut all = vec![0; parts];
    let calls = spans
        .iter()
        .filter(|it| matches!(it.kind, Kind::Call | Kind::Agent));
    let part = |at: f64| ((at / axis.total * parts as f64) as usize).min(parts - 1);
    for it in calls {
        for one in &mut all[part(axis.at(it.from))..=part(axis.at(it.end(now)))] {
            *one += 1;
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn read(all: &[Value], works: bool) -> Vec<Span> {
        let all: Vec<HistoryEvent> = all
            .iter()
            .enumerate()
            .map(|(n, it)| {
                let mut it = it.clone();
                it["seq"] = json!(n + 1);
                serde_json::from_value(it).unwrap()
            })
            .collect();
        spans(all.iter(), works)
    }

    fn told() -> Vec<Value> {
        vec![
            json!({"type": "user_message", "content": "Bonjour\nplus bas", "created_at": 100.0}),
            json!({"type": "system_init", "model": "m", "created_at": 100.5}),
            json!({"type": "tool_use", "id": "a", "tool": "Agent", "input": {"description": "Relire"}, "created_at": 101.0}),
            json!({"type": "tool_use", "id": "b", "tool": "Read", "input": {"file_path": "/x"}, "parent_tool_use_id": "a", "created_at": 102.0}),
            json!({"type": "tool_use", "id": "c", "tool": "Bash", "input": {"command": "rm"}, "created_at": 102.0}),
            json!({"type": "permission_request", "id": "p", "tool": "Bash", "input": {}, "tool_use_id": "c", "created_at": 102.0}),
            json!({"type": "tool_result", "id": "b", "result": "ok", "created_at": 103.0}),
            json!({"type": "permission_decision", "id": "p", "allow": false, "created_at": 110.0}),
            json!({"type": "tool_result", "id": "c", "result": "refused", "is_error": true, "created_at": 110.0}),
            json!({"type": "tool_result", "id": "a", "result": [{"type": "text", "text": "Lu."}], "created_at": 112.0}),
            json!({"type": "tool_timing", "id": "a", "run_started_at": 101.5, "ended_at": 111.0, "created_at": 112.0}),
            json!({"type": "result", "subtype": "success", "duration_ms": 1, "created_at": 113.0}),
            json!({"type": "user_message", "content": "Encore", "created_at": 500.0}),
            json!({"type": "tool_use", "id": "d", "tool": "Bash", "input": {}, "created_at": 501.0}),
        ]
    }

    #[test]
    fn everything_has_its_start_and_its_end() {
        let all = read(&told(), true);
        let of = |id: &str| all.iter().find(|it| it.id == id).unwrap();
        let turn = of("turn:1");
        assert_eq!(turn.label, Label::Asked("Bonjour".into()));
        assert_eq!(
            (turn.from, turn.to, turn.state),
            (100_000, Some(113_000), State::Done)
        );
        assert_eq!(turn.model.as_deref(), Some("m"));
        let agent = of("a");
        assert_eq!(
            (agent.from, agent.to, agent.ran),
            (101_500, Some(111_000), Ran::Seen)
        );
        assert_eq!(
            (agent.kind, agent.gave.as_deref()),
            (Kind::Agent, Some("Lu."))
        );
        assert_eq!(of("b").parent.as_deref(), Some("a"));
        // Refused, it did not run, and it did not fail.
        assert_eq!((of("c").state, of("c").ran), (State::Cut, Ran::Refused));
        let waits = of("permit:p");
        assert_eq!(
            (waits.from, waits.to, waits.kind),
            (102_000, Some(110_000), Kind::Wait)
        );
        assert_eq!((of("d").state, of("d").to), (State::Runs, None));
        assert_eq!(of("turn:13").state, State::Runs);
        // Nothing goes on any more: nobody knows how it ended.
        let over = read(&told(), false);
        let last = over.last().unwrap();
        assert_eq!((last.state, last.end(900_000)), (State::Unknown, 501_000));
    }

    #[test]
    fn a_question_waits_for_the_next_message() {
        let mut all = vec![
            json!({"type": "user_message", "content": "a", "created_at": 1.0}),
            json!({"type": "ask_user_question", "id": "q", "questions": [{"question": "Lequel ?"}], "synthetic": true, "created_at": 2.0}),
            json!({"type": "result", "created_at": 3.0}),
        ];
        let waits = read(&all, false);
        assert_eq!((waits[1].state, waits[1].to), (State::Waits, None));
        all.push(json!({"type": "user_message", "content": "le premier", "created_at": 60.0}));
        let said = read(&all, false);
        assert_eq!((said[1].state, said[1].to), (State::Done, Some(60_000)));
    }

    #[test]
    fn what_is_said_of_it_is_there_too() {
        let all = read(
            &[
                json!({"type": "compaction_started", "trigger": "auto", "created_at": 1.0}),
                json!({"type": "compact_boundary", "created_at": 4.0}),
                json!({"type": "provider_outage", "provider_id": "x", "phase": "down", "cause": "429", "created_at": 5.0}),
                json!({"type": "provider_outage", "provider_id": "x", "phase": "up", "created_at": 9.0}),
                json!({"type": "provider_outage", "provider_id": "x", "phase": "down", "created_at": 20.0}),
                json!({"type": "error", "message": "non", "created_at": 21.0}),
            ],
            false,
        );
        let said: Vec<_> = all
            .iter()
            .map(|it| (it.id.as_str(), it.from, it.to))
            .collect();
        assert_eq!(
            said,
            [
                ("compacts:1", 1_000, Some(4_000)),
                ("outage:x", 5_000, Some(9_000)),
                ("outage:x#2", 20_000, None),
                ("wrong:6", 21_000, Some(21_000)),
            ]
        );
    }

    #[test]
    fn a_long_silence_is_cut() {
        let axis = Axis::of([(0, 1_000), (900, 2_000), (100_000, 101_000)].into_iter());
        assert_eq!(axis.total, 7_000.0);
        assert_eq!(
            (axis.at(500), axis.at(2_000), axis.at(100_500)),
            (500.0, 2_000.0, 6_500.0)
        );
        // In the middle of the silence.
        assert_eq!((axis.at(51_000), axis.time(4_000.0)), (4_000.0, 51_000));
        for time in [0, 1_500, 100_200] {
            assert_eq!(axis.time(axis.at(time)), time);
        }
        let gaps: Vec<_> = axis.gaps().collect();
        assert_eq!((gaps.len(), gaps[0].at, gaps[0].ms), (1, 2_000.0, 98_000));
        assert_eq!(Axis::of([(5, 5)].into_iter()).total, SHORTEST);
        assert_eq!(Axis::of(std::iter::empty()).at(3), 0.0);
    }

    #[test]
    fn one_looks_closer_and_stays_on_the_line() {
        let all = View::all(1_000.0);
        let near = all.zoomed(2.0, 0.25, 1_000.0);
        assert_eq!((near.from, near.to), (125.0, 625.0));
        // What was under the pointer is still there.
        assert_eq!(near.share(250.0), 0.25);
        assert_eq!(near.moved(9.0, 1_000.0).to, 1_000.0);
        assert!(near.zoomed(0.001, 0.5, 1_000.0).is_all(1_000.0));
        assert_eq!(all.zoomed(1e9, 0.5, 1_000.0).width(), CLOSEST);
        assert_eq!(near.with(700.0, 900.0, 1_000.0).width(), near.width());
        assert_eq!(near.with(200.0, 210.0, 1_000.0), near);
        let pinched = all.pinched((0.4, 0.6), (0.2, 0.8), 1_000.0);
        assert!(
            (pinched.share(400.0) - 0.2).abs() < 1e-9 && (pinched.share(600.0) - 0.8).abs() < 1e-9
        );
        let (step, marks) = ticks(
            &Axis::of([(0, 10_000)].into_iter()),
            View::all(10_000.0),
            0.2,
        );
        assert_eq!((step, marks.len(), marks[1].since), (2_000, 6, 2_000));
    }

    #[test]
    fn what_goes_on_at_once_is_on_rows_of_its_own() {
        let all = read(&told(), true);
        let rows = rows(&all, 600_000);
        let said: Vec<_> = rows
            .iter()
            .map(|it| (it.family, it.rank, it.many, it.spans.len()))
            .collect();
        let agent = all.iter().position(|it| it.id == "a").unwrap();
        assert_eq!(
            said,
            [
                (Family::Turns, 0, 1, 2),
                (Family::Calls, 0, 1, 2),
                (Family::Agents, 0, 1, 1),
                (Family::Of(agent), 0, 1, 1),
                (Family::Waits, 0, 1, 1),
            ]
        );
        let tree = tree(&all);
        assert_eq!((tree[0].depth, tree[0].under), (0, 4));
        assert_eq!((tree[1].span, tree[1].depth, tree[1].under), (agent, 1, 1));
        assert_eq!(tree[2].depth, 2);
    }

    #[test]
    fn bars_that_cannot_be_told_apart_are_one() {
        let mut said = vec![json!({"type": "user_message", "content": "a", "created_at": 1.0})];
        for n in 0..50 {
            let at = 1.0 + f64::from(n) * 0.01;
            said.push(json!({"type": "tool_use", "id": format!("c{n}"), "tool": "Read", "input": {}, "created_at": at}));
            said.push(json!({"type": "tool_result", "id": format!("c{n}"), "result": "", "created_at": at + 0.005}));
        }
        said.push(json!({"type": "tool_use", "id": "long", "tool": "Bash", "input": {}, "created_at": 5.0}));
        said.push(json!({"type": "tool_result", "id": "long", "result": "", "created_at": 21.0}));
        let all = read(&said, false);
        let axis = Axis::of(all.iter().map(|it| (it.from, it.end(0))));
        let rows = rows(&all, 0);
        let calls = rows.iter().find(|it| it.family == Family::Calls).unwrap();
        let drawn = bars(&calls.spans, &all, &axis, View::all(axis.total), 0, 0.01);
        assert!(drawn.len() <= 5, "{}", drawn.len());
        assert_eq!(drawn.iter().map(|it| it.many).sum::<usize>(), 51);
        assert_eq!(drawn.last().unwrap().many, 1);
        // Closer, each is there.
        let near = View {
            from: 0.0,
            to: 500.0,
        };
        let drawn = bars(&calls.spans, &all, &axis, near, 0, 0.005);
        assert!(drawn.iter().all(|it| it.many == 1) && drawn.len() == 50);
        let once = at_once(&all, &axis, 0, 10);
        assert_eq!((once[9], once[0] >= 50), (1, true));
    }

    #[test]
    fn what_is_kept_light_says_the_same() {
        let long = "x".repeat(3 * KEPT);
        let all = [
            json!({"type": "user_message", "content": "a", "created_at": 10.0, "seq": 1}),
            json!({"type": "tool_use", "id": "x", "tool": "Write", "input": {"file_path": "/a", "content": long}, "created_at": 11.0, "seq": 2}),
            json!({"type": "tool_result", "id": "x", "result": [{"type": "text", "text": long}], "created_at": 12.0, "seq": 3}),
            json!({"type": "assistant_text", "content": long, "created_at": 19.0, "seq": 4}),
        ];
        let all: Vec<HistoryEvent> = all
            .into_iter()
            .map(|it| serde_json::from_value(it).unwrap())
            .collect();
        let lighter: Vec<HistoryEvent> = all.iter().cloned().map(light).collect();
        let whole = spans(all.iter(), false);
        assert_eq!(whole.len(), 2);
        assert_eq!(whole[0].to, Some(19_000));
        let light = spans(lighter.iter(), false);
        assert_eq!(light[1].gave, whole[1].gave);
        assert_eq!(
            (light[0].to, &light[1].label),
            (whole[0].to, &whole[1].label)
        );
        // All of it has the length of what is shown, or little more.
        assert!(format!("{lighter:?}").len() < 3 * KEPT);
    }
}
