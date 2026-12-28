//! What was said, put in order: who spoke, what was called and what came of it.
//!
//! Every event says what changed ([`Transcript::hear`]): a page draws that turn again, and not the others. Nothing here
//! knows a browser.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use po_contract::conversations::{
    BesideTask, Consent, HistoryEvent, Reference, Statement, Usage, Waiting,
};
use po_contract::engines::{Capabilities, Fault};
use serde_json::Value;

use super::beside::{Beside, Kind, Told, Under, first};
use super::fault;

/// Who speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Voice {
    Person,
    Assistant,
}

/// What one says until the other does.
#[derive(Debug, Clone)]
pub struct Turn {
    /// Its name for as long as it is shown: the rank of what began it, or a number of its own when it has none yet.
    pub key: i64,
    pub voice: Voice,
    /// Milliseconds since the epoch.
    pub at: Option<i64>,
    pub pieces: Vec<Arc<Piece>>,
    /// The things that its texts name, and that the server read.
    pub known: Vec<Reference>,
    pub end: Option<End>,
}

impl Turn {
    /// Engine setup and transfer announcements can arrive between two turns.
    /// Keep these rows on screen without attributing them to a speaker.
    /// The same turn can still receive a reply while the stream is open.
    pub fn speaker(&self) -> Option<Voice> {
        if self.voice == Voice::Assistant
            && self.end.is_none()
            && !self.pieces.is_empty()
            && self.pieces.iter().all(|piece| {
                matches!(
                    &**piece,
                    Piece::Word(
                        Word::Begins { .. }
                            | Word::Moved { .. }
                            | Word::Model(_)
                            | Word::Effort { .. }
                    )
                )
            })
        {
            None
        } else {
            Some(self.voice)
        }
    }
}

/// What a turn cost, once it is over.
#[derive(Debug, Clone, PartialEq)]
pub struct End {
    pub ms: u64,
    /// What it read, and what it wrote. None: nobody counted.
    pub tokens: Option<(u64, u64)>,
    pub usd: Option<f64>,
    pub model: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Piece {
    /// `draft`: its words are still coming.
    Text {
        said: String,
        draft: bool,
    },
    Thought(String),
    Call(Call),
    Permission(Permission),
    Question(Question),
    /// What runs beside the turn, when the call that started it is not here.
    Beside(Arc<Beside>),
    Word(Word),
}

/// What is said of the conversation, and not in it.
#[derive(Debug, Clone, PartialEq)]
pub enum Word {
    Wrong(String),
    /// What its engine ran into: there is something to do about it.
    Fault(Box<Fault>),
    /// What its engine says while it goes on, and that somebody has to see to.
    Notice(String),
    /// It went on with another engine. The other conversation is where it did, when it is not this one.
    Moved {
        from: String,
        to: String,
        /// What was told again, and what had no room.
        told: Option<(u64, u64)>,
        by_itself: bool,
        there: Option<String>,
    },
    /// An engine answers nobody any more, or does again: for how long it did not.
    Outage {
        engine: String,
        is_back: bool,
        cause: Option<String>,
        lasted: Option<u64>,
    },
    /// The server closed what it ran on, and why. The next message opens it again.
    Closed(String),
    /// The program that worked is gone. The next message starts another one.
    Gone(String),
    MaxTurns,
    Model(String),
    /// How hard its model thinks from there on: what was asked when it is something else, who asked, and why.
    Effort {
        effort: Option<String>,
        requested: Option<String>,
        source: Option<String>,
        reason: Option<String>,
    },
    /// What it can call from here on: its tools, and the servers that lend some, each with whether it answers.
    Begins {
        model: Option<String>,
        tools: usize,
        servers: Vec<(String, bool)>,
    },
    /// What was said was made shorter: how long it was, and who asked for it.
    Compacted {
        before: Option<u64>,
        by: Option<String>,
    },
    /// What it was about was told again after that, or could not be.
    Recovered {
        tokens: u32,
        ms: u64,
        well: bool,
    },
    Again {
        attempt: u32,
        of: u32,
        why: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Went {
    #[default]
    Runs,
    /// It did not begin: somebody has to allow it.
    Asked,
    Well,
    Wrong,
    /// Nobody will answer for it: it was stopped, or its turn ended before it did.
    Cut,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Call {
    pub id: String,
    pub tool: String,
    pub input: Value,
    pub category: Option<String>,
    pub went: Went,
    /// Milliseconds since the epoch.
    pub began: Option<i64>,
    pub ended: Option<i64>,
    pub result: Option<String>,
    /// The rank of its result, among all that is kept.
    pub rank: Option<i64>,
    /// What the sub-agent that it started says and does.
    pub inside: Vec<Arc<Piece>>,
    /// What it does after its result, when it goes on beside the turn.
    pub beside: Option<Arc<Beside>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Permission {
    pub id: String,
    pub tool: String,
    pub input: Value,
    pub category: Option<String>,
    /// It can be given for good.
    pub always: bool,
    /// It is about a place of the network, and not about a tool.
    pub consent: Option<Consent>,
    /// What was given covers from now on, when it is more than this time.
    pub rule: Option<String>,
    pub stands: Stands,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Stands {
    /// Somebody can answer.
    Open,
    Allowed(Option<String>),
    Denied,
    /// Its turn ended without an answer.
    Expired,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Question {
    /// The call that asks.
    pub call: String,
    pub asks: Vec<Asked>,
    /// The answer is the next message.
    pub synthetic: bool,
    pub answer: Option<String>,
    pub expired: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Asked {
    pub header: Option<String>,
    pub question: String,
    /// What can be chosen, and what each means.
    pub options: Vec<(String, Option<String>)>,
    pub several: bool,
}

/// Where a call is: its turn, its piece, and its rank in that piece when a sub-agent made it.
#[derive(Debug, Clone, Copy)]
struct Place {
    turn: usize,
    piece: usize,
    inside: Option<usize>,
}

/// What the conversation runs on, as it last said it itself.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Standing {
    /// What its tools may do.
    pub mode: Option<String>,
    pub model: Option<String>,
    /// How hard its model thinks. `Some(None)`: it said that it does not know.
    pub effort: Option<Option<String>>,
    pub capabilities: Option<Capabilities>,
    /// The engine, once it changed.
    pub engine: Option<String>,
    /// What it goes without.
    pub lacks: Vec<String>,
}

/// Why a turn that is under way says nothing.
#[derive(Debug, Clone, PartialEq)]
pub enum Why {
    /// The key of its engine is in the safe, and nobody opened it. It goes on by itself once somebody did.
    Safe,
    /// Its model did not answer, and is asked again.
    Model {
        again: Option<Again>,
        /// In the words of the server, when it did not count.
        says: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Again {
    pub attempt: u64,
    pub of: u64,
    pub in_ms: i64,
}

/// An engine that answers nobody, since it was last said.
#[derive(Debug, Clone, PartialEq)]
pub struct Outage {
    pub engine: String,
    pub cause: Option<String>,
    pub failures: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Hold {
    pub why: Why,
    /// The first time that it was said, and not the last one.
    pub since: Option<i64>,
}

#[derive(Debug, Default)]
pub struct Transcript {
    pub turns: Vec<Turn>,
    pub standing: Standing,
    /// Something is under way.
    pub works: bool,
    pub waiting: Vec<Waiting>,
    hold: Option<Hold>,
    /// What was said is being made shorter.
    pub compacts: bool,
    /// The engines that are gone, the first one first.
    pub outages: Vec<Outage>,
    /// The commands and the monitors that run, as the server follows them. None: it did not say.
    pub runs: Option<Vec<BesideTask>>,
    calls: HashMap<String, Place>,
    /// Those whose call is not here, by its name: their turn, and their piece.
    alone: HashMap<String, (usize, usize)>,
    /// The call that started each of those that an engine names by itself.
    started: HashMap<String, String>,
    /// The calls that go on beside the turn.
    go_on: BTreeSet<String>,
    /// What is kept of the turn under way, and how many times: who joins it is told all of it once more.
    kept: HashMap<String, usize>,
    /// The last stored result can still be in the snapshot until the engine goes idle.
    kept_end: Option<Box<Statement>>,
    unnamed: i64,
    /// Another turn that what was said changes: that of the question that a message answers.
    also: Option<usize>,
}

fn ms(seconds: Option<f64>) -> Option<i64> {
    seconds.map(|it| (it * 1000.0).round() as i64)
}

/// Whether the turn says something, or is over: nothing holds it any more.
fn goes_on(said: &Statement) -> bool {
    matches!(
        said,
        Statement::UserMessage { .. }
            | Statement::AssistantText { .. }
            | Statement::StreamDelta { .. }
            | Statement::PartialText { .. }
            | Statement::Thinking { .. }
            | Statement::ToolUse { .. }
            | Statement::Result { .. }
            | Statement::Error { .. }
            | Statement::SessionError { .. }
            | Statement::StreamingStatus {
                is_streaming: false
            }
    )
}

/// What a call gave: a text, or the texts of its blocks, or whatever it is.
fn plain(result: &Value) -> String {
    let text = |it: &Value| {
        it.get("text")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| it.as_str().map(str::to_string))
    };
    match result {
        Value::Null => String::new(),
        Value::String(said) => said.clone(),
        Value::Array(blocks) if !blocks.is_empty() => {
            let texts: Option<Vec<String>> = blocks.iter().map(text).collect();
            match texts {
                Some(texts) => texts.join("\n"),
                None => serde_json::to_string_pretty(result).unwrap_or_default(),
            }
        }
        _ => serde_json::to_string_pretty(result).unwrap_or_default(),
    }
}

fn asked(questions: &Value) -> Vec<Asked> {
    let all = questions.as_array().map(Vec::as_slice).unwrap_or_default();
    let said = |it: &Value, name: &str| {
        let said = it.get(name).and_then(Value::as_str).map(str::trim);
        said.filter(|it| !it.is_empty()).map(str::to_string)
    };
    let one = |it: &Value| {
        let options = it.get("options").and_then(Value::as_array);
        let option = |it: &Value| match it.as_str() {
            Some(label) => Some((label.to_string(), None)),
            None => Some((said(it, "label")?, said(it, "description"))),
        };
        Some(Asked {
            header: said(it, "header"),
            question: said(it, "question")?,
            options: options
                .map(|all| all.iter().filter_map(option).collect())
                .unwrap_or_default(),
            several: it.get("multiSelect").and_then(Value::as_bool) == Some(true),
        })
    };
    all.iter().filter_map(one).collect()
}

/// The server stores an interrupted result in a neutral form, even when the
/// live engine reports an error (chat::manager::stored_interrupted_result).
/// Compare the same representation without changing the displayed event.
fn same_result(stored: &Statement, incoming: &Statement) -> bool {
    if stored == incoming {
        return true;
    }
    let Statement::Result { stop_reason, .. } = incoming else {
        return false;
    };
    if stop_reason.as_deref() != Some("interrupted") {
        return false;
    }
    let mut normalized = incoming.clone();
    if let Statement::Result {
        subtype,
        is_error,
        error_message,
        error_code,
        result_text,
        ..
    } = &mut normalized
    {
        *subtype = "interrupted".into();
        *is_error = false;
        *error_message = None;
        *error_code = None;
        if result_text.as_ref().is_some_and(|s| s.trim().is_empty()) {
            *result_text = None;
        }
    }
    stored == &normalized
}

/// What tells one event of a turn from another, for those that can be told twice.
fn mark(said: &Statement) -> Option<String> {
    Some(match said {
        Statement::UserMessage { content } => format!("user {content}"),
        Statement::AssistantText { content, .. } => format!("text {content}"),
        Statement::Thinking { content, .. } => format!("thought {content}"),
        Statement::ToolUse { id, .. } => format!("call {id}"),
        Statement::ToolUseInputResolved { id, .. } => format!("input {id}"),
        Statement::ToolResult { id, .. } => format!("result {id}"),
        Statement::ToolCancelled { id } => format!("cancelled {id}"),
        Statement::ToolTiming { id, .. } => format!("timing {id}"),
        Statement::PermissionRequest { id, .. } => format!("permission {id}"),
        Statement::PermissionDecision { id, .. } => format!("decision {id}"),
        Statement::AskUserQuestion { id, .. } => format!("question {id}"),
        Statement::Error { message, .. } => format!("error {message}"),
        Statement::ModelChanged { model } => format!("model {model}"),
        Statement::EffortChanged {
            effort, requested, ..
        } => format!("effort {effort:?} {requested:?}"),
        Statement::Workflow { subtype, data } => format!("stage {subtype} {data}"),
        Statement::BackgroundOutput {
            source,
            content,
            correlation_id,
            ..
        } => format!("beside {source} {correlation_id:?} {content}"),
        _ => return None,
    })
}

/// Keeps what is told now, as short as it can be: the words that came, but not one by one, and the last of what only says
/// how things are.
pub fn remembers(told: &mut Vec<HistoryEvent>, said: HistoryEvent) {
    let is_a_draft = |it: &HistoryEvent| {
        matches!(
            it.event,
            Statement::StreamDelta { .. } | Statement::PartialText { .. }
        )
    };
    match &said.event {
        Statement::StreamDelta {
            text,
            parent_tool_use_id: None,
        } => {
            if let Some(Statement::StreamDelta { text: before, .. }) =
                told.last_mut().map(|it| &mut it.event)
            {
                return before.push_str(text);
            }
        }
        Statement::StreamDelta { .. }
        | Statement::SecretRequest { .. }
        | Statement::SecretRequestResolved { .. }
        | Statement::Other => return,
        // It says how many times it was asked: only the last one is of use.
        Statement::ProviderNotice { kind, .. } if kind == MODEL_RETRY => told.retain(
            |it| !matches!(&it.event, Statement::ProviderNotice { kind, .. } if kind == MODEL_RETRY),
        ),
        Statement::AssistantText {
            parent_tool_use_id: None,
            ..
        } => told.retain(|it| !is_a_draft(it)),
        Statement::StreamingStatus { .. } => {
            told.retain(|it| !matches!(it.event, Statement::StreamingStatus { .. }));
        }
        Statement::PendingQueue { .. } => {
            told.retain(|it| !matches!(it.event, Statement::PendingQueue { .. }));
        }
        Statement::ActiveTasksUpdate { .. } => {
            told.retain(|it| !matches!(it.event, Statement::ActiveTasksUpdate { .. }));
        }
        Statement::PermissionModeChanged { .. } => {
            told.retain(|it| !matches!(it.event, Statement::PermissionModeChanged { .. }));
        }
        _ => {}
    }
    told.push(said);
}

const MODEL_RETRY: &str = "model_retry";

impl Transcript {
    /// What is kept, from its first event on.
    pub fn of<'a>(events: impl IntoIterator<Item = &'a HistoryEvent>) -> Self {
        let mut made = Self::default();
        for event in events {
            let _ = made.hear(event);
        }
        made
    }

    /// Takes what is said, and gives the turns that are not the same any more.
    pub fn hear(&mut self, said: &HistoryEvent) -> impl Iterator<Item = usize> + use<> {
        let turn = self.takes(said);
        [self.also.take(), turn].into_iter().flatten()
    }

    /// It says it each time that its program starts: it is worth a word the first time, and when it is not the same any more.
    fn begins(
        &mut self,
        said: &HistoryEvent,
        model: &Option<String>,
        tools: &[String],
        servers: &[Value],
    ) -> Option<usize> {
        let server = |it: &Value| {
            let name = it.get("name").and_then(Value::as_str).or(it.as_str())?;
            let status = it.get("status").and_then(Value::as_str);
            Some((name.to_string(), status.is_none_or(|it| it == "connected")))
        };
        let word = Word::Begins {
            model: model.clone(),
            tools: tools.len(),
            servers: servers.iter().filter_map(server).collect(),
        };
        let all = self
            .turns
            .iter()
            .rev()
            .flat_map(|it| it.pieces.iter().rev());
        let last = all.into_iter().find_map(|it| match &**it {
            Piece::Word(word @ Word::Begins { .. }) => Some(word),
            _ => None,
        });
        if last == Some(&word) || (tools.is_empty() && servers.is_empty()) {
            return None;
        }
        let (rank, turn) = match self.turns.last() {
            Some(turn) if turn.voice == Voice::Assistant => (self.turns.len() - 1, turn),
            _ => return Some(self.adds(said, None, Piece::Word(word))),
        };
        // A program can say that it starts after its first call, or once its answer is over. It is the start of this turn,
        // and no other one.
        let is_first = |it: &Arc<Piece>| matches!(**it, Piece::Word(Word::Begins { .. }));
        let pieces = match turn.pieces.iter().any(is_first) {
            true => turn.pieces.len(),
            false => 0,
        };
        self.turns[rank]
            .pieces
            .insert(pieces, Arc::new(Piece::Word(word)));
        let calls = self.calls.values_mut();
        let calls = calls.map(|it| (it.turn, &mut it.piece));
        let alone = self.alone.values_mut();
        let alone = alone.map(|(turn, piece)| (*turn, piece));
        for (turn, piece) in calls.chain(alone) {
            if turn == rank && *piece >= pieces {
                *piece += 1;
            }
        }
        Some(rank)
    }

    /// What went wrong: what there is to do about it, when it is known.
    fn wrong(&self, code: Option<&str>, says: String) -> Word {
        let fault = code.and_then(|code| {
            fault::known(Fault {
                code: code.to_string(),
                message: says.clone(),
                provider_id: self.standing.engine.clone(),
                ..Fault::default()
            })
        });
        match fault {
            Some(it) => Word::Fault(Box::new(it)),
            None => Word::Wrong(says),
        }
    }

    /// What the turn under way waits for, when it said it.
    pub fn held(&self) -> Option<&Hold> {
        self.hold.as_ref().filter(|_| self.works)
    }

    /// An engine says something of itself. What it waits for lasts from the first time that it says it.
    fn holds(&mut self, at: Option<i64>, kind: &str, is_locked: bool, says: &str, data: &Value) {
        let why = match kind {
            _ if is_locked => Why::Safe,
            MODEL_RETRY => {
                let count = |name: &str| data.get(name).and_then(Value::as_u64);
                let again = || {
                    Some(Again {
                        attempt: count("attempt")?,
                        of: count("max_attempts")?,
                        in_ms: i64::try_from(count("delay_ms")?).ok()?,
                    })
                };
                Why::Model {
                    again: again(),
                    says: says.to_string(),
                }
            }
            "model_recovered" => return self.hold = None,
            _ => return,
        };
        let same = |it: &&Hold| std::mem::discriminant(&it.why) == std::mem::discriminant(&why);
        let since = self.hold.as_ref().filter(same).and_then(|it| it.since);
        self.hold = Some(Hold {
            why,
            since: since.or(at),
        });
    }

    fn takes(&mut self, said: &HistoryEvent) -> Option<usize> {
        if goes_on(&said.event) {
            self.hold = None;
            self.compacts = false;
        }
        if matches!(said.event, Statement::CompactBoundary { .. }) {
            self.compacts = false;
        }
        // The socket takes its snapshot before its last read of stored events. That
        // read can already contain the end of the very turn about to be replayed.
        // Keep only this turn's marks, even when two turns say the same words.
        if matches!(said.event, Statement::ReplayComplete)
            || (said.seq > 0
                && (matches!(said.event, Statement::UserMessage { .. })
                    || (self.kept_end.is_some() && goes_on(&said.event))))
        {
            self.kept.clear();
            self.kept_end = None;
        }
        if let Some(mark) = mark(&said.event) {
            if said.seq > 0 {
                *self.kept.entry(mark).or_default() += 1;
            } else if said.replaying
                && let Some(left) = self.kept.get_mut(&mark)
                && *left > 0
            {
                *left -= 1;
                return None;
            }
        }
        let at = ms(said.created_at);
        match &said.event {
            Statement::UserMessage { content } => {
                if said.seq == 0 {
                    self.kept.clear();
                    self.kept_end = None;
                }
                self.also = self.answers(content);
                let piece = Piece::Text {
                    said: content.clone(),
                    draft: false,
                };
                let key = self.name(said.seq);
                self.turns.push(Turn {
                    key,
                    voice: Voice::Person,
                    at,
                    pieces: vec![Arc::new(piece)],
                    known: Vec::new(),
                    end: None,
                });
                Some(self.turns.len() - 1)
            }
            Statement::RefsResolved { refs } => self.knows(Voice::Person, refs),
            Statement::CitesResolved { refs } => self.knows(Voice::Assistant, refs),
            Statement::StreamDelta {
                text,
                parent_tool_use_id: None,
            } => {
                let turn = self.speaks(said);
                let pieces = &mut self.turns[turn].pieces;
                match pieces.last_mut().map(Arc::make_mut) {
                    Some(Piece::Text { said, draft: true }) => said.push_str(text),
                    _ => pieces.push(Arc::new(Piece::Text {
                        said: text.clone(),
                        draft: true,
                    })),
                }
                Some(turn)
            }
            // A sub-agent is shown by what it does, and by what it says once it has said it.
            Statement::StreamDelta { .. } => None,
            Statement::PartialText { content } => {
                let turn = self.speaks(said);
                self.turns[turn].pieces.push(Arc::new(Piece::Text {
                    said: content.clone(),
                    draft: true,
                }));
                Some(turn)
            }
            Statement::AssistantText {
                content,
                parent_tool_use_id,
            } => {
                if content.is_empty() {
                    return None;
                }
                let whole = Piece::Text {
                    said: content.clone(),
                    draft: false,
                };
                if parent_tool_use_id.is_some() {
                    return Some(self.adds(said, parent_tool_use_id.as_deref(), whole));
                }
                let turn = self.speaks(said);
                let pieces = &mut self.turns[turn].pieces;
                // The draft that it ends: the first one that begins as it does, or the first one.
                let draft = |it: &Arc<Piece>| match &**it {
                    Piece::Text { said, draft: true } => Some(said.trim_end().to_string()),
                    _ => None,
                };
                let same = pieces.iter().position(|it| {
                    draft(it).is_some_and(|it| {
                        content.starts_with(&it) || it.starts_with(content.as_str())
                    })
                });
                match same.or_else(|| pieces.iter().position(|it| draft(it).is_some())) {
                    Some(place) => pieces[place] = Arc::new(whole),
                    None => pieces.push(Arc::new(whole)),
                }
                Some(turn)
            }
            Statement::Thinking {
                content,
                parent_tool_use_id,
            } => {
                if content.trim().is_empty() {
                    return None;
                }
                let thought = Piece::Thought(content.clone());
                Some(self.adds(said, parent_tool_use_id.as_deref(), thought))
            }
            Statement::ToolUse {
                id,
                tool,
                input,
                category,
                parent_tool_use_id,
            } => {
                if let Some(place) = self.calls.get(id).copied() {
                    // Announced a second time, with what it is called with.
                    if !input.as_object().is_some_and(serde_json::Map::is_empty) {
                        self.call(id, |call| call.input = input.clone());
                    }
                    return Some(place.turn);
                }
                let call = Piece::Call(Call {
                    id: id.clone(),
                    tool: tool.clone(),
                    input: input.clone(),
                    category: category.clone(),
                    went: Went::Runs,
                    began: at,
                    ended: None,
                    result: None,
                    rank: None,
                    inside: Vec::new(),
                    beside: None,
                });
                Some(self.adds(said, parent_tool_use_id.as_deref(), call))
            }
            Statement::ToolUseInputResolved { id, input } => {
                self.call(id, |call| call.input = input.clone())
            }
            Statement::ToolResult {
                id,
                result,
                is_error,
            } => {
                let result = plain(result);
                let answered = self.question(id, |it| {
                    // The receipt of an engine that has no question of its own is not an answer.
                    if !it.synthetic {
                        it.answer = Some(result.clone());
                    }
                });
                let went = if *is_error { Went::Wrong } else { Went::Well };
                let called = self.call(id, |call| {
                    (call.went, call.result) = (went, Some(result.clone()));
                    call.rank = Some(said.seq).filter(|it| *it > 0);
                    call.ended = call.ended.or(at);
                });
                called.or(answered)
            }
            Statement::ToolCancelled { id } => self.call(id, |call| {
                call.went = Went::Cut;
                call.ended = call.ended.or(at);
            }),
            Statement::ToolTiming {
                id,
                run_started_at,
                ended_at,
            } => self.call(id, |call| {
                call.began = ms(*run_started_at).or(call.began);
                call.ended = ms(Some(*ended_at));
            }),
            Statement::PermissionRequest {
                id,
                tool,
                input,
                category,
                always,
                consent,
                ..
            } => {
                let asks = Piece::Permission(Permission {
                    id: id.clone(),
                    tool: tool.clone(),
                    input: input.clone(),
                    category: category.clone(),
                    always: *always == Some(true),
                    consent: consent.clone(),
                    rule: None,
                    stands: Stands::Open,
                });
                Some(self.adds(said, None, asks))
            }
            Statement::PermissionDecision {
                id,
                allow,
                scope,
                rule,
            } => self.each(|piece| match piece {
                Piece::Permission(it) if it.id == *id => {
                    it.rule = rule.clone();
                    it.stands = match allow {
                        true => Stands::Allowed(scope.clone()),
                        false => Stands::Denied,
                    };
                    true
                }
                _ => false,
            }),
            Statement::AskUserQuestion {
                id,
                tool_call_id,
                questions,
                synthetic,
            } => {
                let asks = asked(questions);
                if asks.is_empty() {
                    return None;
                }
                let call = match tool_call_id.is_empty() {
                    true => id.clone(),
                    false => tool_call_id.clone(),
                };
                let question = Piece::Question(Question {
                    call: call.clone(),
                    asks,
                    synthetic: *synthetic == Some(true),
                    answer: None,
                    expired: false,
                });
                // The call that asks is the question itself.
                if let Some(Place {
                    turn,
                    piece,
                    inside: None,
                }) = self.calls.get(&call).copied()
                {
                    self.turns[turn].pieces[piece] = Arc::new(question);
                    return Some(turn);
                }
                Some(self.adds(said, None, question))
            }
            Statement::Result {
                duration_ms,
                cost_usd,
                subtype,
                result_text,
                model,
                stop_reason,
                error_message,
                error_code,
                usage,
                ..
            } => {
                if said.seq > 0 {
                    self.kept_end = Some(Box::new(said.event.clone()));
                } else {
                    self.kept.clear();
                    let kept = self.kept_end.take();
                    if said.replaying
                        && kept
                            .as_deref()
                            .is_some_and(|it| same_result(it, &said.event))
                    {
                        return None;
                    }
                }
                let turn = self.speaks(said);
                let stopped = stop_reason.as_deref() == Some("interrupted");
                self.ends(turn, at);
                let word = match subtype.as_str() {
                    "error_max_turns" => Some(Word::MaxTurns),
                    "error_during_execution"
                        if !stopped && stop_reason.as_deref() != Some("completed") =>
                    {
                        let why = error_message.clone().or_else(|| result_text.clone());
                        Some(self.wrong(error_code.as_deref(), why.unwrap_or_default()))
                    }
                    _ => None,
                };
                let it = &mut self.turns[turn];
                it.end = Some(End {
                    ms: *duration_ms,
                    tokens: usage.as_ref().and_then(Usage::both),
                    usd: *cost_usd,
                    model: model.clone(),
                });
                it.pieces.extend(word.map(|it| Arc::new(Piece::Word(it))));
                Some(turn)
            }
            Statement::StreamingStatus { is_streaming } => {
                self.works = *is_streaming;
                None
            }
            Statement::PendingQueue { messages } => {
                self.waiting.clone_from(messages);
                None
            }
            Statement::Error { message, code, .. } => {
                let word = self.wrong(code.as_deref(), message.clone());
                Some(self.adds(said, None, Piece::Word(word)))
            }
            Statement::SessionClosed { reason } => {
                let why = reason.clone().unwrap_or_else(|| "closed".into());
                let turn = self.adds(said, None, Piece::Word(Word::Closed(why)));
                self.ends(turn, at);
                self.works = false;
                Some(turn)
            }
            Statement::ProviderSwitched {
                from_provider,
                to_provider,
                relayed_entries,
                omitted_entries,
                ..
            } => {
                self.standing.engine = Some(to_provider.clone());
                let word = Word::Moved {
                    from: from_provider.clone(),
                    to: to_provider.clone(),
                    told: relayed_entries.map(|it| (it, omitted_entries.unwrap_or_default())),
                    by_itself: false,
                    there: None,
                };
                Some(self.adds(said, None, Piece::Word(word)))
            }
            Statement::ConversationRelayed {
                to_session_id,
                from_provider,
                to_provider,
                relayed_entries,
                omitted_entries,
                moved_by,
            } => {
                let word = Word::Moved {
                    from: from_provider.clone(),
                    to: to_provider.clone(),
                    told: Some((*relayed_entries, *omitted_entries)),
                    by_itself: moved_by.as_deref() == Some("auto"),
                    there: Some(to_session_id.clone()),
                };
                Some(self.adds(said, None, Piece::Word(word)))
            }
            Statement::ProviderOutage {
                provider_id,
                phase,
                cause,
                failures,
                duration_ms,
            } => {
                let is_back = phase == "up";
                self.outages.retain(|it| it.engine != *provider_id);
                if !is_back {
                    self.outages.push(Outage {
                        engine: provider_id.clone(),
                        cause: cause.clone(),
                        failures: *failures,
                    });
                }
                let word = Word::Outage {
                    engine: provider_id.clone(),
                    is_back,
                    cause: cause.clone(),
                    lasted: *duration_ms,
                };
                Some(self.adds(said, None, Piece::Word(word)))
            }
            Statement::SessionError { message, .. } => {
                let turn = self.adds(said, None, Piece::Word(Word::Gone(message.clone())));
                self.ends(turn, at);
                self.works = false;
                Some(turn)
            }
            Statement::SystemInit {
                model,
                tools,
                mcp_servers,
                permission_mode,
                policy_mode,
                capabilities,
                degraded_features,
                ..
            } => {
                let now = &mut self.standing;
                if let Some(lacks) = degraded_features {
                    now.lacks.clone_from(lacks);
                }
                let mode = policy_mode.as_ref().or(permission_mode.as_ref());
                now.mode = mode.or(now.mode.as_ref()).cloned();
                now.model = model.as_ref().or(now.model.as_ref()).cloned();
                now.capabilities = capabilities.as_ref().or(now.capabilities.as_ref()).cloned();
                self.begins(said, model, tools, mcp_servers)
            }
            Statement::PermissionModeChanged { mode, policy_mode } => {
                self.standing.mode = Some(policy_mode.as_ref().unwrap_or(mode).clone());
                None
            }
            Statement::EffortChanged {
                effort,
                requested,
                source,
                reason,
            } => {
                self.standing.effort = Some(effort.clone());
                let word = Word::Effort {
                    effort: effort.clone(),
                    requested: requested.clone().filter(|it| Some(it) != effort.as_ref()),
                    source: source.clone(),
                    reason: reason.clone(),
                };
                Some(self.adds(said, None, Piece::Word(word)))
            }
            Statement::ModelChanged { model } => {
                self.standing.model = Some(model.clone());
                Some(self.adds(said, None, Piece::Word(Word::Model(model.clone()))))
            }
            Statement::CompactionStarted => {
                // One that is read again long after is over, whether its end was read or not.
                self.compacts = !said.replaying && said.seq == 0;
                None
            }
            Statement::CompactBoundary {
                pre_tokens,
                trigger,
            } => {
                let word = Word::Compacted {
                    before: *pre_tokens,
                    by: trigger.clone(),
                };
                Some(self.adds(said, None, Piece::Word(word)))
            }
            Statement::CompactionRecovery {
                hint_tokens,
                build_latency_ms,
                recovery_success,
            } => {
                let word = Word::Recovered {
                    tokens: *hint_tokens,
                    ms: *build_latency_ms,
                    well: *recovery_success,
                };
                Some(self.adds(said, None, Piece::Word(word)))
            }
            Statement::Retrying {
                attempt,
                max_attempts,
                error_message,
            } => Some(self.adds(
                said,
                None,
                Piece::Word(Word::Again {
                    attempt: *attempt,
                    of: *max_attempts,
                    why: error_message.clone(),
                }),
            )),
            Statement::BackgroundOutput { .. } | Statement::Workflow { .. } => {
                let told = Told::of(&said.event, at)?;
                Some(self.goes_on_beside(said, told))
            }
            Statement::ActiveTasksUpdate { tasks } => {
                self.runs = Some(tasks.clone());
                None
            }
            Statement::ProviderNotice {
                kind,
                code,
                message,
                severity,
                data,
            } => {
                const LOCKED: &str = "credentials_locked";
                let is_locked = severity == "action_required"
                    && (kind == LOCKED || code.as_deref() == Some(LOCKED));
                let data = data.as_ref().unwrap_or(&Value::Null);
                self.holds(at, kind, is_locked, message, data);
                if severity != "action_required" {
                    return None;
                }
                let says = match is_locked {
                    true => fault::title(LOCKED).unwrap_or_default(),
                    false => message.clone(),
                };
                // It is said each time that the turn asks: once is enough to know why it waited.
                let word = Word::Notice(says);
                let turn = self.turns.last();
                let is_there = turn.is_some_and(|it| {
                    let words = it.pieces.iter();
                    words
                        .rev()
                        .any(|it| matches!(&**it, Piece::Word(it) if *it == word))
                });
                (!is_there).then(|| self.adds(said, None, Piece::Word(word)))
            }
            // The safe says which ones wait: they are read there.
            Statement::SecretRequest { .. }
            | Statement::SecretRequestResolved { .. }
            | Statement::AuthOk
            | Statement::AuthError
            | Statement::ReplayComplete
            | Statement::EventsLagged
            | Statement::Other => None,
        }
    }

    /// What runs beside is with the call that started it. Without it, all that is said of one thing is together, where it was
    /// said first.
    fn goes_on_beside(&mut self, said: &HistoryEvent, told: Told) -> usize {
        if let (Some(id), Some(task)) = (&told.id, &told.task) {
            self.started.insert(task.clone(), id.clone());
        }
        let started = || self.started.get(told.task.as_ref()?).cloned();
        let id = told.id.clone().or_else(started).or(told.task.clone());
        if let Some(id) = &id
            && self.calls.contains_key(id)
        {
            self.go_on.insert(id.clone());
            let turn = self.call(id, |call| {
                let new = || Arc::new(Beside::new(Some(id.clone())));
                Arc::make_mut(call.beside.get_or_insert_with(new)).takes(told);
            });
            // A question is in the place of its call.
            return turn.unwrap_or_else(|| self.calls[id].turn);
        }
        let last = self.turns.last();
        let last = last.filter(|it| it.voice == Voice::Assistant);
        let is_theirs = last.is_some();
        let place = match &id {
            Some(id) => self.alone.get(id).copied(),
            None => last.and_then(|turn| {
                let is_it = |it: &Arc<Piece>| match &**it {
                    Piece::Beside(it) => told.goes_with(it),
                    _ => false,
                };
                let piece = turn.pieces.iter().rposition(is_it)?;
                Some((self.turns.len() - 1, piece))
            }),
        };
        let (turn, piece) = place.unwrap_or_else(|| {
            // It is said after the end of the turn, most of the time: it does not begin another one.
            let turn = match is_theirs {
                true => self.turns.len() - 1,
                false => self.speaks(said),
            };
            let pieces = &mut self.turns[turn].pieces;
            pieces.push(Arc::new(Piece::Beside(Arc::new(Beside::new(id.clone())))));
            let place = (turn, pieces.len() - 1);
            if let Some(id) = id {
                self.alone.insert(id, place);
            }
            place
        });
        if let Piece::Beside(it) = Arc::make_mut(&mut self.turns[turn].pieces[piece]) {
            Arc::make_mut(it).takes(told);
        }
        turn
    }

    fn called(&self, id: &str) -> Option<&Call> {
        let Place {
            turn,
            piece,
            inside,
        } = *self.calls.get(id)?;
        let Piece::Call(it) = &**self.turns.get(turn)?.pieces.get(piece)? else {
            return None;
        };
        match inside {
            None => Some(it),
            Some(rank) => match &**it.inside.get(rank)? {
                Piece::Call(it) => Some(it),
                _ => None,
            },
        }
    }

    /// What it does, in the words of whoever called it.
    pub fn name_of(&self, id: &str) -> Option<String> {
        let said = self.called(id)?.input.get("description")?.as_str()?;
        Some(first(said).to_string()).filter(|it| !it.is_empty())
    }

    /// The turn where it is.
    pub fn turn_of(&self, id: &str) -> Option<i64> {
        let place = self.calls.get(id).map(|it| it.turn);
        let turn = place.or_else(|| Some(self.alone.get(id)?.0))?;
        Some(self.turns.get(turn)?.key)
    }

    /// The agents and the workflows that go on, as far as what was said tells it.
    pub fn under_way(&self) -> Vec<Under> {
        let beside = self.go_on.iter().filter_map(|id| {
            let call = self.called(id)?;
            Under::of(id, Some(call), call.beside.as_ref()?)
        });
        let alone = self.alone.iter().filter_map(|(id, (turn, piece))| {
            match &**self.turns.get(*turn)?.pieces.get(*piece)? {
                Piece::Beside(it) => Under::of(id, None, it),
                _ => None,
            }
        });
        // One that the turn waits for says nothing before its end.
        let last = self.turns.last().filter(|_| self.works);
        let waited = last.into_iter().flat_map(|it| &it.pieces).filter_map(|it| {
            let Piece::Call(call) = &**it else {
                return None;
            };
            let is_one = ["task", "agent"]
                .iter()
                .any(|it| call.tool.eq_ignore_ascii_case(it));
            if !is_one || call.went != Went::Runs || call.beside.is_some() {
                return None;
            }
            let said = |name: &str| call.input.get(name)?.as_str().map(first);
            let title = said("description").or_else(|| said("subagent_type"));
            Some(Under {
                id: call.id.clone(),
                kind: Kind::Agent,
                title: title.or_else(|| said("prompt")).map(str::to_string),
                began: call.began,
                far: None,
                until: None,
            })
        });
        let mut all: Vec<Under> = beside.chain(alone).chain(waited).collect();
        all.sort_by(|a, b| (a.began, &a.id).cmp(&(b.began, &b.id)));
        all
    }

    fn name(&mut self, seq: i64) -> i64 {
        if seq > 0 {
            return seq;
        }
        self.unnamed -= 1;
        self.unnamed
    }

    /// The turn of the assistant that is under way: another one begins when there is none.
    fn speaks(&mut self, said: &HistoryEvent) -> usize {
        let goes_on = self.turns.last();
        let goes_on = goes_on.is_some_and(|it| it.voice == Voice::Assistant && it.end.is_none());
        if !goes_on {
            let turn = Turn {
                key: self.name(said.seq),
                voice: Voice::Assistant,
                at: ms(said.created_at),
                pieces: Vec::new(),
                known: Vec::new(),
                end: None,
            };
            self.turns.push(turn);
        }
        self.turns.len() - 1
    }

    /// Adds a piece to the turn, or to the call whose sub-agent speaks.
    fn adds(&mut self, said: &HistoryEvent, of: Option<&str>, piece: Piece) -> usize {
        let call = match &piece {
            Piece::Call(call) => Some(call.id.clone()),
            _ => None,
        };
        let parent = of.and_then(|of| self.calls.get(of).copied());
        let place = match parent {
            // That of a sub-agent of a sub-agent goes with those of the first one.
            Some(parent) => {
                let pieces = &mut self.turns[parent.turn].pieces;
                let Piece::Call(it) = Arc::make_mut(&mut pieces[parent.piece]) else {
                    return parent.turn;
                };
                it.inside.push(Arc::new(piece));
                Place {
                    inside: Some(it.inside.len() - 1),
                    ..parent
                }
            }
            None => {
                let turn = self.speaks(said);
                let pieces = &mut self.turns[turn].pieces;
                pieces.push(Arc::new(piece));
                Place {
                    turn,
                    piece: pieces.len() - 1,
                    inside: None,
                }
            }
        };
        if let Some(call) = call {
            self.calls.insert(call, place);
        }
        place.turn
    }

    fn call(&mut self, id: &str, change: impl FnOnce(&mut Call)) -> Option<usize> {
        let Place {
            turn,
            piece,
            inside,
        } = *self.calls.get(id)?;
        let Piece::Call(it) = Arc::make_mut(self.turns.get_mut(turn)?.pieces.get_mut(piece)?)
        else {
            return None;
        };
        match inside {
            None => change(it),
            Some(rank) => match Arc::make_mut(it.inside.get_mut(rank)?) {
                Piece::Call(it) => change(it),
                _ => return None,
            },
        }
        Some(turn)
    }

    /// It is said after the turn that names them, once.
    fn knows(&mut self, voice: Voice, refs: &[Reference]) -> Option<usize> {
        let turn = self.turns.iter().rposition(|it| it.voice == voice)?;
        let known = &mut self.turns[turn].known;
        for it in refs {
            if !known.contains(it) {
                known.push(it.clone());
            }
        }
        Some(turn)
    }

    /// The question that somebody can answer now: it is never far from the end.
    pub fn asked(&self) -> Option<&Question> {
        let last = self.turns.iter().rev().take(3);
        let mut pieces = last.flat_map(|turn| turn.pieces.iter().rev());
        pieces.find_map(|piece| match &**piece {
            Piece::Question(it) => (it.answer.is_none() && !it.expired).then_some(it),
            _ => None,
        })
    }

    fn question(&mut self, call: &str, change: impl Fn(&mut Question)) -> Option<usize> {
        self.each(|piece| match piece {
            Piece::Question(it) if it.call == call && it.answer.is_none() => {
                change(it);
                true
            }
            _ => false,
        })
    }

    /// The last piece that `change` knows as its own.
    fn each(&mut self, mut change: impl FnMut(&mut Piece) -> bool) -> Option<usize> {
        for (rank, turn) in self.turns.iter_mut().enumerate().rev() {
            for piece in turn.pieces.iter_mut().rev() {
                let mut now = (**piece).clone();
                if matches!(now, Piece::Permission(_) | Piece::Question(_)) && change(&mut now) {
                    *piece = Arc::new(now);
                    return Some(rank);
                }
            }
        }
        None
    }

    /// The answer to a question that its engine does not have is this message.
    fn answers(&mut self, message: &str) -> Option<usize> {
        self.each(|piece| match piece {
            Piece::Question(it) if it.synthetic && it.answer.is_none() => {
                it.answer = Some(message.to_string());
                true
            }
            _ => false,
        })
    }

    /// Nothing of a turn that is over still waits.
    fn ends(&mut self, turn: usize, at: Option<i64>) {
        fn cut(piece: &mut Arc<Piece>, at: Option<i64>) {
            let waits = match &**piece {
                Piece::Text { draft, .. } => *draft,
                Piece::Call(it) => it.went == Went::Runs || !it.inside.is_empty(),
                Piece::Permission(it) => it.stands == Stands::Open,
                Piece::Question(it) => it.answer.is_none() && !it.synthetic,
                _ => false,
            };
            if !waits {
                return;
            }
            match Arc::make_mut(piece) {
                Piece::Text { draft, .. } => *draft = false,
                Piece::Call(it) => {
                    if it.went == Went::Runs {
                        it.went = Went::Cut;
                        it.ended = it.ended.or(at);
                    }
                    for piece in &mut it.inside {
                        cut(piece, at);
                    }
                }
                Piece::Permission(it) => it.stands = Stands::Expired,
                Piece::Question(it) => it.expired = true,
                _ => {}
            }
        }
        for piece in &mut self.turns[turn].pieces {
            cut(piece, at);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn event(mut said: Value, seq: i64) -> HistoryEvent {
        said["seq"] = json!(seq);
        serde_json::from_value(said).unwrap()
    }

    /// Those that are kept, in order.
    fn kept(all: &[Value]) -> Vec<HistoryEvent> {
        let ranked = all.iter().cloned().zip(1..);
        ranked.map(|(said, seq)| event(said, seq)).collect()
    }

    fn told(said: Value) -> HistoryEvent {
        event(said, 0)
    }

    fn again(mut said: Value) -> HistoryEvent {
        said["replaying"] = json!(true);
        event(said, 0)
    }

    fn texts(it: &Transcript) -> Vec<Vec<String>> {
        let text = |piece: &Arc<Piece>| match &**piece {
            Piece::Text { said, draft } => format!("{said}{}", if *draft { "…" } else { "" }),
            Piece::Thought(said) => format!("({said})"),
            Piece::Call(it) => format!("{} {:?} {}", it.tool, it.went, it.inside.len()),
            Piece::Permission(it) => format!("{:?}", it.stands),
            Piece::Question(it) => format!("? {:?} {}", it.answer, it.expired),
            Piece::Beside(it) => format!("beside {}", it.many),
            Piece::Word(it) => format!("{it:?}"),
        };
        let turn = |it: &Turn| it.pieces.iter().map(text).collect();
        it.turns.iter().map(turn).collect()
    }

    fn changed(it: &mut Transcript, said: Value) -> Vec<usize> {
        it.hear(&told(said)).collect()
    }

    fn user(said: &str) -> Value {
        json!({"type": "user_message", "content": said})
    }
    fn says(said: &str) -> Value {
        json!({"type": "assistant_text", "content": said})
    }
    fn delta(said: &str) -> Value {
        json!({"type": "stream_delta", "text": said})
    }
    fn call(id: &str) -> Value {
        json!({"type": "tool_use", "id": id, "tool": "Bash", "input": {}})
    }
    fn result(id: &str) -> Value {
        json!({"type": "tool_result", "id": id, "result": "ok"})
    }
    fn end() -> Value {
        json!({"type": "result", "session_id": "s", "duration_ms": 1200, "subtype": "success"})
    }

    #[test]
    fn the_engine_announcement_is_visible_but_does_not_add_a_reply() {
        let init = json!({"type":"system_init", "tools":["read"], "model":"local"});
        for index in 0..=3 {
            let mut events = vec![user("question"), says("answer"), end()];
            events.insert(index, init.clone());
            let transcript = Transcript::of(&kept(&events));
            assert_eq!(
                transcript
                    .turns
                    .iter()
                    .filter_map(Turn::speaker)
                    .collect::<Vec<_>>(),
                [Voice::Person, Voice::Assistant]
            );
            assert_eq!(
                transcript
                    .turns
                    .iter()
                    .flat_map(|it| &it.pieces)
                    .filter(|piece| {
                        matches!(&***piece, Piece::Word(Word::Begins { tools: 1, .. }))
                    })
                    .count(),
                1
            );
        }
        let mut live = Transcript::of(&kept(&[user("question"), init]));
        assert_eq!(live.turns[1].speaker(), None);
        let key = live.turns[1].key;
        assert_eq!(changed(&mut live, delta("answer")), [1]);
        assert_eq!(live.turns[1].key, key);
        assert_eq!(live.turns[1].speaker(), Some(Voice::Assistant));
        let tool = Transcript::of(&kept(&[user("question"), call("read")]));
        assert_eq!(tool.turns[1].speaker(), Some(Voice::Assistant));
        let switched = json!({"type":"provider_switched","from_provider":"a","to_provider":"b"});
        let moved = Transcript::of(&kept(&[
            user("first"),
            says("one"),
            end(),
            switched,
            user("second"),
            says("two"),
            end(),
        ]));
        assert_eq!(
            moved.turns.iter().map(Turn::speaker).collect::<Vec<_>>(),
            [
                Some(Voice::Person),
                Some(Voice::Assistant),
                None,
                Some(Voice::Person),
                Some(Voice::Assistant)
            ]
        );
        assert!(matches!(
            &*moved.turns[2].pieces[0],
            Piece::Word(Word::Moved { .. })
        ));
        let error = json!({"type":"error", "message":"failure"});
        let failed = Transcript::of(&kept(&[user("question"), error]));
        assert_eq!(failed.turns[1].speaker(), Some(Voice::Assistant));
    }

    #[test]
    fn the_words_that_come_become_the_text_that_is_kept() {
        let mut it = Transcript::default();
        for said in [user("hello"), delta("Let me "), delta("look."), call("a")] {
            let _ = it.hear(&told(said));
        }
        assert_eq!(texts(&it)[1], ["Let me look.…", "Bash Runs 0"]);
        // The whole text comes after the call that it announced.
        assert_eq!(changed(&mut it, says("Let me look.")), [1]);
        for said in [result("a"), delta("Done"), says("Done."), end()] {
            let _ = it.hear(&told(said));
        }
        assert_eq!(
            texts(&it),
            [vec!["hello"], vec!["Let me look.", "Bash Well 0", "Done."]]
        );
        assert_eq!(it.turns[1].end.as_ref().unwrap().ms, 1200);
        // The same words again, later in the turn, are said again.
        let _ = it.hear(&told(says("Done.")));
        assert_eq!(texts(&it)[2], ["Done."]);
    }

    #[test]
    fn who_joins_a_turn_is_not_told_twice_what_is_kept_of_it() {
        // Kept as it happens by one engine, at the end of the turn by the other: both give the same thing.
        let of_the_turn = [says("Look:"), call("a"), result("a")];
        for already in 0..=of_the_turn.len() {
            let mut all = vec![user("before"), says("Look:"), end(), user("go")];
            all.extend(of_the_turn[..already].iter().cloned());
            let mut it = Transcript::of(&kept(&all));
            for said in &of_the_turn {
                let _ = it.hear(&again(said.clone()));
            }
            let _ = it.hear(&again(json!({"type": "partial_text", "content": "And no"})));
            let _ = it.hear(&told(delta("w.")));
            let last = texts(&it).pop().unwrap();
            assert_eq!(
                last,
                ["Look:", "Bash Well 0", "And now.…"],
                "{already} were kept"
            );
            assert_eq!(it.turns.len(), 4);
        }
    }

    #[test]
    fn a_snapshot_can_overlap_the_last_stored_result() {
        let turn = [user("go"), says("one"), end()];
        for stored in 1..=3 {
            // The engine can drop the prompt from the snapshot once it starts streaming.
            for start in 0..=1 {
                for stop in 2..=3 {
                    let mut it = Transcript::of(&kept(&turn[..stored]));
                    for event in &turn[start..stop] {
                        let _ = it.hear(&again(event.clone()));
                    }
                    let _ = it.hear(&told(
                        json!({"type":"streaming_status","is_streaming":true}),
                    ));
                    let _ = it.hear(&told(json!({"type":"replay_complete"})));
                    if stored < 3 && stop < 3 {
                        let _ = it.hear(&told(end()));
                    }
                    assert!(it.works);
                    let _ = it.hear(&told(
                        json!({"type":"streaming_status","is_streaming":false}),
                    ));
                    assert!(!it.works);
                    assert_eq!(
                        texts(&it),
                        [vec!["go"], vec!["one"]],
                        "{stored} stored, snapshot {start}..{stop}"
                    );
                    assert!(it.turns[1].end.is_some());
                }
            }
        }
    }

    #[test]
    fn a_new_turn_can_repeat_the_same_prompt_reply_and_result() {
        let turn = [user("go"), says("one"), end()];
        for stored in 0..=turn.len() {
            let mut events = turn.to_vec();
            events.extend_from_slice(&turn[..stored]);
            let mut it = Transcript::of(&kept(&events));
            if stored == 0 {
                let _ = it.hear(&told(json!({"type":"replay_complete"})));
                for event in &turn {
                    let _ = it.hear(&told(event.clone()));
                }
            } else {
                for event in &turn[1..] {
                    let _ = it.hear(&again(event.clone()));
                }
            }
            assert_eq!(
                texts(&it),
                [vec!["go"], vec!["one"], vec!["go"], vec!["one"]]
            );
            assert!(it.turns[1].end.is_some() && it.turns[3].end.is_some());
        }
    }

    #[test]
    fn only_a_replayed_interruption_can_match_its_neutral_stored_form() {
        let saved = json!({"type":"result", "subtype":"interrupted", "stop_reason":"interrupted", "duration_ms":42});
        let live = json!({"type":"result", "subtype":"error_during_execution", "is_error":true,
            "result_text":" ", "error_message":"cancelled", "stop_reason":"interrupted", "duration_ms":42});
        let history = kept(&[user("go"), says("one"), saved]);
        let mut it = Transcript::of(&history);
        assert_eq!(it.hear(&again(live.clone())).count(), 0);
        assert_eq!(it.turns.len(), 2);
        let mut it = Transcript::of(&history);
        assert_eq!(it.hear(&told(live)).collect::<Vec<_>>(), [2]);
        assert_eq!(it.turns.len(), 3);
    }

    #[test]
    fn two_failures_of_the_same_duration_can_say_different_things() {
        let error = |message: &str| json!({"type":"result","subtype":"error_during_execution","duration_ms":100,"is_error":true,"error_message":message});
        let mut it = Transcript::of(&kept(&[user("go"), error("first")]));
        assert_eq!(it.hear(&again(error("second"))).collect::<Vec<_>>(), [2]);
        assert_eq!(texts(&it)[2], ["Wrong(\"second\")"]);
        let mut same = Transcript::of(&kept(&[user("go"), error("first")]));
        assert_eq!(same.hear(&again(error("first"))).count(), 0);
        assert_eq!(same.turns.len(), 2);
    }

    #[test]
    fn what_a_turn_leaves_open_is_closed_with_it() {
        let permission = json!({"type": "permission_request", "id": "p", "tool": "Bash", "input": {"command": "ls"}, "always": true});
        let question = json!({"type": "ask_user_question", "id": "q", "tool_call_id": "c", "input": {},
            "questions": [{"question": "Which?", "options": [{"label": "A"}, {"label": "B", "description": "the other"}]}]});
        let stopped = json!({"type": "result", "session_id": "s", "duration_ms": 1, "subtype": "error_during_execution", "stop_reason": "interrupted"});
        let mut it = Transcript::of(&kept(&[
            user("go"),
            call("a"),
            permission.clone(),
            question.clone(),
        ]));
        assert_eq!(texts(&it)[1], ["Bash Runs 0", "Open", "? None false"]);
        let _ = it.hear(&told(stopped));
        assert_eq!(texts(&it)[1], ["Bash Cut 0", "Expired", "? None true"]);
        assert_eq!(it.asked(), None);

        let mut it = Transcript::of(&kept(&[user("go"), permission, question]));
        let _ = it.hear(&told(
            json!({"type": "permission_decision", "id": "p", "allow": true, "scope": "session"}),
        ));
        let _ = it.hear(&told(
            json!({"type": "tool_result", "id": "c", "result": "B"}),
        ));
        let _ = it.hear(&told(end()));
        assert_eq!(
            texts(&it)[1],
            [r#"Allowed(Some("session"))"#, r#"? Some("B") false"#]
        );
    }

    #[test]
    fn a_question_that_its_engine_does_not_have_is_answered_by_the_next_message() {
        let asks = json!({"type": "tool_use", "id": "c", "tool": "AskUserQuestion", "input": {"questions": []}});
        let question = json!({"type": "ask_user_question", "id": "q", "tool_call_id": "c", "input": {}, "synthetic": true,
            "questions": [{"question": "Which?", "options": ["A", "B"], "multiSelect": true}]});
        let receipt = json!({"type": "tool_result", "id": "c", "result": "The question was shown to the user."});
        let mut it = Transcript::of(&kept(&[user("go"), asks, question, receipt, end()]));
        assert_eq!(texts(&it)[1], ["? None false"]);
        assert_eq!(it.asked().map(|it| it.call.as_str()), Some("c"));
        // The turn of the question is not the last one, and it is drawn again too.
        assert_eq!(changed(&mut it, user("A, B")), [1, 2]);
        assert_eq!(texts(&it)[1], [r#"? Some("A, B") false"#]);
        assert_eq!(it.asked(), None);
        let Piece::Question(it) = &*it.turns[1].pieces[0] else {
            panic!()
        };
        assert!(it.asks[0].several);
        assert_eq!(it.asks[0].options[1].0, "B");
    }

    #[test]
    fn what_it_runs_on_is_what_it_said_last() {
        let begins = json!({"type": "system_init", "model": "m", "tools": ["Bash"], "permission_mode": "default", "policy_mode": "ask",
            "capabilities": {"images": false, "tools": true}});
        let mut it = Transcript::of(&kept(&[user("go"), begins]));
        assert_eq!(it.standing.mode.as_deref(), Some("ask"));
        assert_eq!(it.standing.model.as_deref(), Some("m"));
        assert_eq!(it.standing.effort, None);
        let images = it.standing.capabilities.as_ref().and_then(|it| it.images);
        assert_eq!(images, Some(false));
        // The mode says itself where one writes, and not in what was said.
        let mode = json!({"type": "permission_mode_changed", "mode": "plan"});
        assert!(changed(&mut it, mode).is_empty());
        let _ = it.hear(&told(json!({"type": "model_changed", "model": "n"})));
        let effort = json!({"type": "effort_changed", "effort": "high", "requested": "max", "source": "user", "reason": "not_supported"});
        let _ = it.hear(&told(effort));
        let _ = it.hear(&told(
            json!({"type": "effort_changed", "effort": null, "source": "default"}),
        ));
        assert_eq!(it.standing.mode.as_deref(), Some("plan"));
        assert_eq!(it.standing.model.as_deref(), Some("n"));
        assert_eq!(it.standing.effort, Some(None));
        let said = &texts(&it)[1];
        assert!(
            said[2].starts_with("Effort { effort: Some(\"high\"), requested: Some(\"max\")"),
            "{said:?}"
        );
    }

    #[test]
    fn a_program_that_says_late_that_it_starts_begins_no_turn() {
        let starts = |tools: &[&str]| json!({"type": "system_init", "model": "m", "tools": tools});
        let goes =
            || json!({"type": "workflow", "subtype": "task_progress", "data": {"task_id": "t"}});
        let mut it = Transcript::of(&kept(&[
            user("go"),
            call("a"),
            says("Done."),
            goes(),
            end(),
            starts(&["Bash"]),
        ]));
        assert_eq!(it.turns.len(), 2);
        let is_a_start = |it: &Transcript, rank: usize| {
            matches!(&*it.turns[1].pieces[rank], Piece::Word(Word::Begins { .. }))
        };
        assert!(is_a_start(&it, 0) && it.turns[1].end.is_some());
        // Its calls are still found where they are.
        assert_eq!(it.hear(&told(result("a"))).collect::<Vec<_>>(), [1]);
        let _ = it.hear(&told(goes()));
        assert_eq!(texts(&it)[1][1..], ["Bash Well 0", "Done.", "beside 2"]);
        // Another one, since: it comes after.
        let _ = it.hear(&told(starts(&["Bash", "Read"])));
        assert!(is_a_start(&it, 4), "{:?}", texts(&it));
        assert_eq!(it.turns.len(), 2);
        // Or in the middle of its turn.
        let it = Transcript::of(&kept(&[user("go"), call("a"), starts(&["Bash"])]));
        assert!(is_a_start(&it, 0), "{:?}", texts(&it));
    }

    #[test]
    fn what_a_sub_agent_does_is_inside_the_call_that_started_it() {
        let of = |mut said: Value, parent: &str| {
            said["parent_tool_use_id"] = json!(parent);
            said
        };
        let mut it = Transcript::of(&kept(&[
            user("go"),
            call("agent"),
            of(says("I look."), "agent"),
            of(call("inner"), "agent"),
            of(call("deeper"), "inner"),
            result("inner"),
            json!({"type": "background_output", "source": "Monitor", "content": "tick", "correlation_id": "agent"}),
            json!({"type": "background_output", "source": "Monitor", "content": "alone"}),
        ]));
        assert_eq!(texts(&it)[1][0], "Bash Runs 3");
        assert_eq!(it.turns[1].pieces.len(), 2);
        // All that is said of one thing is in one place, whatever is said between.
        let alone = json!({"type": "background_output", "source": "Monitor", "content": "again"});
        let _ = it.hear(&told(alone));
        let Piece::Beside(monitor) = &*it.turns[1].pieces[1] else {
            panic!()
        };
        assert_eq!(monitor.lines, ["alone", "again"]);
        let _ = it.hear(&told(end()));
        let Piece::Call(agent) = &*it.turns[1].pieces[0] else {
            panic!()
        };
        let went = agent.inside.iter().filter_map(|it| match &**it {
            Piece::Call(it) => Some(it.went),
            _ => None,
        });
        assert_eq!(went.collect::<Vec<_>>(), [Went::Well, Went::Cut]);
        assert_eq!(agent.beside.as_ref().unwrap().lines, ["tick"]);
    }

    #[test]
    fn what_goes_on_after_the_turn_stays_with_what_started_it() {
        let stage = |subtype: &str, data: Value| json!({"type": "workflow", "subtype": subtype, "data": data});
        let mut it = Transcript::of(&kept(&[
            user("go"),
            call("bash"),
            result("bash"),
            stage(
                "task_started",
                json!({"task_id": "t", "tool_use_id": "bash", "task_type": "local_bash"}),
            ),
            end(),
        ]));
        // Its engine has another name for it.
        let over = stage(
            "task_updated",
            json!({"task_id": "t", "patch": {"status": "killed"}}),
        );
        assert_eq!(it.hear(&told(over)).collect::<Vec<_>>(), [1]);
        let Piece::Call(bash) = &*it.turns[1].pieces[0] else {
            panic!()
        };
        assert_eq!(bash.beside.as_ref().unwrap().data["status"], "killed");
        // Of those that nobody started here, each has its place, and none begins a turn.
        for id in ["a", "b", "a"] {
            let _ = it.hear(&told(stage("task_progress", json!({"task_id": id}))));
        }
        let alone = it.turns[1].pieces[1..].iter().map(|it| match &**it {
            Piece::Beside(it) => (it.id.as_deref(), it.many),
            _ => panic!(),
        });
        let alone: Vec<_> = alone.collect();
        assert_eq!(alone, [(Some("a"), 2), (Some("b"), 1)]);
        assert_eq!((it.turns.len(), it.runs.as_ref()), (2, None));
        let task =
            json!({"id": "a", "kind": "monitor", "started_at": "2026-12-27T10:00:00Z", "pid": 3});
        let _ = it.hear(&told(
            json!({"type": "active_tasks_update", "tasks": [task]}),
        ));
        assert_eq!(it.runs.as_ref().unwrap()[0].kind, "monitor");
        assert_eq!((it.turn_of("a"), it.turn_of("none")), (Some(2), None));
    }

    #[test]
    fn who_works_is_known_until_its_end() {
        let agent = |id: &str| json!({"type": "tool_use", "id": id, "tool": "Agent", "input": {"description": "Look\nwell"}});
        let mut it = Transcript::of(&kept(&[user("go"), agent("a"), agent("b")]));
        let who = |it: &Transcript| {
            let all = it.under_way().into_iter();
            all.map(|it| (it.id, it.title.unwrap_or_default()))
                .collect::<Vec<_>>()
        };
        let named = |all: &[&str]| {
            all.iter()
                .map(|it| (it.to_string(), "Look".to_string()))
                .collect::<Vec<_>>()
        };
        assert_eq!(who(&it), [], "nothing works");
        let _ = it.hear(&told(
            json!({"type": "streaming_status", "is_streaming": true}),
        ));
        assert_eq!(who(&it), named(&["a", "b"]));
        let _ = it.hear(&told(result("a")));
        assert_eq!(who(&it), named(&["b"]));
        // It gave a receipt, and goes on after the turn.
        let goes = json!({"type": "background_output", "source": "assistant", "content": "I look.", "correlation_id": "a"});
        for said in [
            goes,
            result("b"),
            end(),
            json!({"type": "streaming_status", "is_streaming": false}),
        ] {
            let _ = it.hear(&told(said));
        }
        assert_eq!(who(&it), named(&["a"]));
        let over = json!({"type": "workflow", "subtype": "task_notification", "data": {"tool_use_id": "a"}});
        let _ = it.hear(&told(over));
        assert_eq!(who(&it), []);
    }

    #[test]
    fn a_turn_keeps_its_name_and_says_when_it_changes() {
        let mut it = Transcript::of(&kept(&[user("one"), says("two"), end(), user("three")]));
        assert_eq!(
            it.turns.iter().map(|it| it.key).collect::<Vec<_>>(),
            [1, 2, 4]
        );
        assert_eq!(
            changed(
                &mut it,
                json!({"type": "streaming_status", "is_streaming": true})
            ),
            [0; 0]
        );
        assert!(it.works);
        assert_eq!(changed(&mut it, delta("four")), [3]);
        assert_eq!(
            changed(&mut it, json!({"type": "of_a_newer_server", "x": 1})),
            [0; 0]
        );
        assert!(it.turns[3].key < 0);
        let seen = it.turns[1].pieces[0].clone();
        let _ = it.hear(&told(delta("!")));
        assert!(Arc::ptr_eq(&seen, &it.turns[1].pieces[0]));
    }

    #[test]
    fn what_was_told_is_remembered_and_gives_the_same_turns() {
        let status = |works: bool| json!({"type": "streaming_status", "is_streaming": works});
        let said = [
            status(true),
            user("go"),
            delta("Let "),
            delta("me."),
            says("Let me."),
            call("a"),
            status(true),
            result("a"),
            json!({"type": "pending_queue", "messages": []}),
            delta("Do"),
            delta("ne"),
            json!({"type": "pending_queue", "messages": []}),
        ];
        let (mut whole, mut told) = (Transcript::default(), Vec::new());
        for said in said {
            let _ = whole.hear(&event(said.clone(), 0));
            remembers(&mut told, event(said, 0));
        }
        assert_eq!(told.len(), 7);
        let again = Transcript::of(&told);
        assert_eq!(texts(&again), texts(&whole));
        assert_eq!(texts(&again)[1], ["Let me.", "Bash Well 0", "Done…"]);
        assert!(again.works);
        let keys = |it: &Transcript| it.turns.iter().map(|it| it.key).collect::<Vec<_>>();
        assert_eq!(keys(&again), keys(&whole));
    }

    #[test]
    fn a_turn_that_waits_says_for_what_until_it_goes_on() {
        let status = |works: bool| json!({"type": "streaming_status", "is_streaming": works});
        let notice = |kind: &str, severity: &str, at: i64, data: Value| json!({"type": "provider_notice", "kind": kind, "severity": severity, "message": "…", "data": data, "created_at": at});
        let count = |attempt: u64| json!({"attempt": attempt, "max_attempts": 5, "delay_ms": 2000});
        let retry = |n: u64, at: i64| notice("model_retry", "latency", at, count(n));
        let locked = |at: i64| notice("credentials_locked", "action_required", at, Value::Null);
        let mut it = Transcript::of(&kept(&[user("go")]));
        let _ = changed(&mut it, status(true));
        assert_eq!(it.held(), None);
        // It counts from the first time, however many times it is said.
        for (n, at) in [(1, 10), (2, 14)] {
            assert_eq!(changed(&mut it, retry(n, at)), Vec::<usize>::new());
        }
        let hold = it.held().unwrap();
        assert_eq!(hold.since, Some(10_000));
        assert!(matches!(
            hold.why,
            Why::Model {
                again: Some(Again {
                    attempt: 2,
                    of: 5,
                    ..
                }),
                ..
            }
        ));
        // Something else holds it now: that has a beginning of its own.
        let _ = changed(&mut it, locked(20));
        let _ = changed(&mut it, locked(25));
        let safe = Hold {
            why: Why::Safe,
            since: Some(20_000),
        };
        assert_eq!(it.held(), Some(&safe));
        let _ = changed(&mut it, delta("Here"));
        assert_eq!(it.held(), None);
        let _ = changed(&mut it, locked(30));
        // A turn that is over waits for nothing, and neither does one that is read again long after.
        let _ = changed(&mut it, end());
        assert_eq!(it.held(), None);
        let old = Transcript::of(&kept(&[user("go"), locked(3)]));
        assert_eq!(old.held(), None);
        let _ = changed(&mut it, status(true));
        let _ = changed(&mut it, retry(1, 40));
        let _ = changed(
            &mut it,
            notice("model_recovered", "diagnostic", 41, Value::Null),
        );
        assert_eq!(it.held(), None);
    }

    #[test]
    fn a_result_is_read_whatever_its_form() {
        assert_eq!(plain(&json!("a")), "a");
        assert_eq!(
            plain(&json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])),
            "a\nb"
        );
        assert_eq!(plain(&json!(null)), "");
        assert!(plain(&json!({"a": 1})).contains("\"a\": 1"));
        assert!(plain(&json!([{"type": "image"}])).contains("image"));
    }
}
