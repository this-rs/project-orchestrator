//! How hard the model of a conversation thinks: the person's choice, `auto`, and what the
//! engine confirmed.
//!
//! One [`EffortControl`] per session. Before a turn it says which effort the engine must be
//! given ([`EffortControl::next_turn`]); when the engine answers it says whether the clients
//! must hear about it ([`EffortControl::answered`]). It depends on no router: `auto` works
//! with a single engine and with the model routing off.
//!
//! `auto` is decided when a SEGMENT of the conversation starts and held for all of it. The
//! control therefore has its own [`Segmenter`], fed with the person's messages only: the
//! model router's one also reads the automatic reminders and exists only with a decider.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nexus_claude::agent::{AgentEvent, AgentProvider, ModelInfo, ProviderError};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::agent_runtime::ProviderSource;
use super::provider::cognitive::segment::{Segment, SegmentPolicy, Segmenter, SegmentsSnapshot};
use super::provider::cognitive::signature::{ContextHints, TaskSignature};
use super::provider::cognitive::{observe, topic};
use super::types::ChatEvent;
use crate::neo4j::models::ChatSessionNode;

pub use nexus_claude::agent::ReasoningEffort as EffortLevel;

/// Key (scope `session:<id>`) of the effort `auto` holds for the current segment.
pub(crate) const HELD_KEY: &str = "effort_auto";

/// Below this, a conversation's agent is not set by `auto`.
const CONVERSATION_FLOOR: EffortLevel = EffortLevel::Medium;

/// How long the answer of a provider's catalogue is used before it is asked again.
const CATALOG_TTL: Duration = Duration::from_secs(600);
/// The same when the answer said nothing of the model in force: some catalogues fill up once
/// a session runs.
const CATALOG_RETRY: Duration = Duration::from_secs(60);
/// How long a catalogue may take before the efforts stay unknown.
const CATALOG_TIMEOUT: Duration = Duration::from_secs(5);

/// What the person chose for the conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffortChoice {
    /// PO chooses, segment by segment.
    Auto,
    /// This level, on every turn.
    Level(EffortLevel),
}

impl EffortChoice {
    /// The choice spelled `text`; `None` for anything else.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "auto" => Some(Self::Auto),
            level => EffortLevel::parse(level).map(Self::Level),
        }
    }

    /// Stable wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Level(level) => level.as_str(),
        }
    }

    /// The `effort` a conversation is opened with.
    pub fn of_request(effort: Option<&str>) -> Result<Option<Self>, SessionEffortError> {
        effort
            .map(|text| Self::parse(text).ok_or_else(|| SessionEffortError::invalid(text)))
            .transpose()
    }

    /// What is said of this choice on an engine that has no way to take one.
    pub(crate) fn not_supported(self) -> ChatEvent {
        let (requested, source) = match self {
            Self::Auto => (None, EffortSource::Auto),
            Self::Level(level) => (Some(level), EffortSource::User),
        };
        ChatEvent::EffortChanged {
            effort: None,
            requested,
            source,
            reason: Some(EffortReason::NotSupported.as_str().to_owned()),
        }
    }

    /// The `effort` of a request body: absent or `null` is no choice.
    pub fn from_body(body: &Value) -> Result<Option<Self>, SessionEffortError> {
        let fields = body
            .as_object()
            .ok_or_else(|| SessionEffortError::invalid("expected an object"))?;
        match fields.get("effort") {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(text)) => Self::of_request(Some(text)),
            Some(other) => Err(SessionEffortError::invalid(&other.to_string())),
        }
    }
}

/// Why `PUT /api/chat/sessions/{id}/effort` was refused (nothing was changed).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionEffortError {
    /// No such session.
    NotFound,
    /// Neither a level, nor `auto`, nor `null`.
    Invalid(String),
    /// The model in force is known not to take this level.
    NotSupported {
        /// The level asked.
        level: String,
        /// The levels it takes; empty when it has none.
        supported: Vec<EffortLevel>,
    },
}

impl SessionEffortError {
    /// What was asked is quoted back, shortened.
    fn invalid(got: &str) -> Self {
        Self::Invalid(got.chars().take(40).collect())
    }

    /// Stable machine code of the refusal.
    pub fn code(&self) -> &'static str {
        match self {
            Self::NotFound => "session_not_found",
            Self::Invalid(_) => "invalid_effort",
            Self::NotSupported { .. } => "effort_not_supported",
        }
    }

    /// Body of the 400: `{error, code, retryable: false}`, plus `supported` when the model
    /// does not take the level.
    pub fn to_json(&self) -> Value {
        let mut body = serde_json::json!({
            "error": self.to_string(),
            "code": self.code(),
            "retryable": false,
        });
        if let Self::NotSupported { supported, .. } = self {
            body["supported"] = serde_json::json!(supported);
        }
        body
    }
}

impl std::fmt::Display for SessionEffortError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFound => write!(f, "session not found"),
            Self::Invalid(got) => write!(
                f,
                "'{got}' is not an effort: low, medium, high, xhigh, max, auto or null"
            ),
            Self::NotSupported { level, supported } if supported.is_empty() => write!(
                f,
                "the model of this conversation has no reasoning effort: '{level}' cannot be applied"
            ),
            Self::NotSupported { level, supported } => write!(
                f,
                "the model of this conversation does not take the effort '{level}' (it takes {})",
                supported
                    .iter()
                    .map(|l| l.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }
}

impl std::error::Error for SessionEffortError {}

/// Who decided the effort of a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffortSource {
    /// The person named a level.
    User,
    /// PO, for the segment.
    Auto,
    /// Nobody: the choice was withdrawn.
    Default,
}

impl EffortSource {
    /// Stable wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Auto => "auto",
            Self::Default => "default",
        }
    }
}

/// Why the effort is what it is: the stable codes of `effort_changed`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffortReason {
    SegmentSimple,
    SegmentOrdinary,
    SegmentComplex,
    StalledTurn,
    NotSupported,
}

impl EffortReason {
    /// Stable wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SegmentSimple => "segment_simple",
            Self::SegmentOrdinary => "segment_ordinary",
            Self::SegmentComplex => "segment_complex",
            Self::StalledTurn => "stalled_turn",
            Self::NotSupported => "not_supported",
        }
    }
}

/// The effort of a segment opened by a message of this signature.
///
/// A chat signature runs from 1 to 7 (its intent, plus its length), so the bands follow the
/// base complexity of the classes: 6 is where `TaskClass::Complex` starts.
fn segment_effort(signature: &TaskSignature) -> (EffortLevel, EffortReason) {
    let (level, reason) = match signature.complexity {
        ..=3 => (EffortLevel::Low, EffortReason::SegmentSimple),
        4..=5 => (EffortLevel::Medium, EffortReason::SegmentOrdinary),
        _ => (EffortLevel::High, EffortReason::SegmentComplex),
    };
    (level.max(CONVERSATION_FLOOR), reason)
}

/// Auto is never allowed to *request* low, even as a fallback on a sparse
/// catalogue. A manual low remains valid. Unknown support defers to the engine.
fn clamp(
    wanted: EffortLevel,
    supported: Option<&[EffortLevel]>,
    source: EffortSource,
) -> Option<EffortLevel> {
    let auto = source == EffortSource::Auto;
    let wanted = if auto {
        wanted.max(CONVERSATION_FLOOR)
    } else {
        wanted
    };
    let Some(supported) = supported else {
        return Some(wanted);
    };
    let eligible = supported
        .iter()
        .copied()
        .filter(|level| !auto || *level >= CONVERSATION_FLOOR);
    eligible
        .clone()
        .filter(|level| *level <= wanted)
        .max()
        .or_else(|| eligible.min())
}

pub(crate) fn supports_auto(levels: &[EffortLevel]) -> bool {
    clamp(CONVERSATION_FLOOR, Some(levels), EffortSource::Auto).is_some()
}

/// One step above `level`, `None` at the top. With an unknown model, never above `high`:
/// `xhigh` and `max` exist on some models only.
fn one_step_up(level: EffortLevel, supported: Option<&[EffortLevel]>) -> Option<EffortLevel> {
    supported
        .unwrap_or(&[EffortLevel::Low, EffortLevel::Medium, EffortLevel::High])
        .iter()
        .filter(|candidate| **candidate > level)
        .min()
        .copied()
}

/// The effort `auto` holds for the current segment, as it is stored: a session reopened in
/// the middle of a segment goes on with it.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Held {
    level: EffortLevel,
    reason: EffortReason,
    /// A stalled turn raised it already: once per segment.
    #[serde(default)]
    raised: bool,
    /// The segments still open.
    #[serde(default)]
    segments: Vec<Segment>,
}

/// What the engine was asked for, kept until it answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Asked {
    /// Before the model's own limits. `None`: back to the default.
    wanted: Option<EffortLevel>,
    source: EffortSource,
    reason: Option<EffortReason>,
}

/// What the engine must be told before the turn about to be sent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EffortOrder {
    /// This level (`None`: back to what the session was launched with) for this model.
    /// Sending the same pair again to the same engine is useless.
    Set {
        level: Option<EffortLevel>,
        model: String,
    },
    /// The model has no effort: nothing to send.
    NotSupported,
}

/// What came of an order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffortAnswer {
    /// The level read back from the engine; `None` when it could not be read.
    Applied(Option<EffortLevel>),
    /// The provider explicitly acknowledged a reset (requested: null).
    /// A missing requested field in an older notice is not a reset.
    Restored(Option<EffortLevel>),
    /// The engine or the model takes none.
    NotSupported,
    /// The order did not reach the engine.
    Failed,
}

impl EffortAnswer {
    /// The answer of an engine that did not take the order at once.
    pub fn refused(error: &ProviderError) -> Self {
        match error {
            ProviderError::Unsupported { .. } => Self::NotSupported,
            _ => Self::Failed,
        }
    }

    /// The answer an engine gives in a turn (`provider_notice`), if `event` is one.
    pub fn of(event: &AgentEvent) -> Option<Self> {
        let AgentEvent::ProviderNotice { kind, data } = event else {
            return None;
        };
        match kind.as_str() {
            "reasoning_effort_applied" => {
                let level = data
                    .get("applied")
                    .and_then(Value::as_str)
                    .and_then(EffortLevel::parse);
                Some(if data.get("requested").is_some_and(Value::is_null) {
                    Self::Restored(level)
                } else {
                    Self::Applied(level)
                })
            }
            "reasoning_effort_ignored" => Some(Self::NotSupported),
            _ => None,
        }
    }
}

/// The effort a turn ran at, for its record ([`TurnEffort`]).
const NOT_SET: &str = "not_set";
const UNKNOWN: &str = "unknown";

/// What is kept of one finished turn, on its stored `result` event: what compares the
/// turns that stopped short by effort. Additive, never on the wire.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnEffort {
    /// Level the engine confirmed; `not_set` when nobody asked one, `unknown` when one was
    /// asked and the engine did not confirm any.
    pub effort: String,
    /// `user`, `auto` or `default`.
    pub source: String,
    pub model: String,
    pub tool_calls: i64,
    /// The turn called no tool while a task of the session was in progress, and PO had to
    /// remind it.
    pub stalled: bool,
}

/// The turns of one effort, one source and one model.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EffortStallRow {
    pub effort: String,
    pub source: String,
    pub model: String,
    pub turns: i64,
    pub turns_without_tools: i64,
    pub stalled: i64,
}

/// `GET /api/chat/effort/stalls`: the stall rate of each effort.
#[derive(Debug, Clone, Serialize)]
pub struct StallReport {
    /// What the figures can and cannot say.
    pub note: &'static str,
    pub rows: Vec<StallRate>,
}

/// One row of [`StallReport`].
#[derive(Debug, Clone, Serialize)]
pub struct StallRate {
    #[serde(flatten)]
    pub counts: EffortStallRow,
    /// `stalled / turns`.
    pub stall_rate: f64,
}

impl StallReport {
    pub fn new(rows: Vec<EffortStallRow>) -> Self {
        Self {
            note: "Hypothesis under test, not a finding: a low effort makes agents stop early. \
                   The efforts were not assigned at random (`auto` gives the heavier work the \
                   higher ones), and a turn counts as stalled only when a reminder went out, \
                   which is capped at two in a row. Compare rows of one model, with enough \
                   turns.",
            rows: rows
                .into_iter()
                .map(|counts| StallRate {
                    #[allow(clippy::cast_precision_loss)]
                    stall_rate: if counts.turns > 0 {
                        counts.stalled as f64 / counts.turns as f64
                    } else {
                        0.0
                    },
                    counts,
                })
                .collect(),
        }
    }
}

struct State {
    model: String,
    choice: Option<EffortChoice>,
    /// The choice was withdrawn: the engine must go back to its default.
    withdrawn: bool,
    held: Option<Held>,
    /// What [`HELD_KEY`] has in the store.
    saved: Option<String>,
    segmenter: Segmenter,
    /// Turn id of the next message for the segmenter.
    turn: u32,
    asked: Option<Asked>,
    applied: Option<EffortLevel>,
    /// The last thing the clients were told.
    said: Option<(Option<EffortLevel>, Asked)>,
}

/// The effort of ONE conversation on the engine that runs it now. A conversation reopened,
/// or moved to another engine, gets a new one from what is stored with it.
pub(crate) struct EffortControl {
    provider_id: String,
    provider: Option<Arc<dyn AgentProvider>>,
    /// Knows the models a built-in engine listed by itself (`ProviderSource::known_models`).
    source: Option<Arc<dyn ProviderSource>>,
    catalog: Arc<EffortCatalog>,
    state: Mutex<State>,
}

fn locked<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl EffortControl {
    /// The control of the session `node` describes; `saved` is what [`HELD_KEY`] kept.
    /// `provider` is asked which efforts its models take (`None`: they stay unknown).
    pub(crate) fn new(
        catalog: Arc<EffortCatalog>,
        provider: Option<Arc<dyn AgentProvider>>,
        provider_id: &str,
        node: &ChatSessionNode,
        saved: Option<String>,
    ) -> Self {
        let choice = node.effort.as_deref().and_then(EffortChoice::parse);
        let applied = node.effort_applied.as_deref().and_then(EffortLevel::parse);
        let mut held: Option<Held> = saved
            .as_deref()
            .filter(|_| choice == Some(EffortChoice::Auto))
            .and_then(|json| serde_json::from_str(json).ok());
        let policy = SegmentPolicy::default;
        let snapshot = SegmentsSnapshot {
            segments: held
                .as_mut()
                .map(|h| std::mem::take(&mut h.segments))
                .unwrap_or_default(),
            boundaries: Vec::new(),
        };
        let turn = snapshot
            .segments
            .iter()
            .map(|segment| segment.last_turn.saturating_add(1))
            .max()
            .unwrap_or(0);
        Self {
            provider_id: provider_id.to_owned(),
            provider,
            source: None,
            catalog,
            state: Mutex::new(State {
                model: node.model.clone(),
                choice,
                // Confirmed once and no longer wanted: some engines keep an effort with
                // the conversation, so it is taken back.
                withdrawn: choice.is_none() && applied.is_some(),
                held,
                saved,
                segmenter: Segmenter::resume(policy(), 0, &snapshot)
                    .unwrap_or_else(|_| Segmenter::new(policy(), 0)),
                turn,
                asked: None,
                applied,
                said: None,
            }),
        }
    }

    /// The model in force changed, whoever changed it.
    pub(crate) fn model_changed(&self, model: &str) {
        locked(&self.state).model = model.to_owned();
    }

    /// Also reads the models `source` knows without asking.
    pub(crate) fn with_source(mut self, source: Arc<dyn ProviderSource>) -> Self {
        self.source = Some(source);
        self
    }

    /// What the session says now: the person may have chosen since the last turn, through
    /// this server or another one.
    pub(crate) fn follow(&self, choice: Option<EffortChoice>, model: &str) {
        let mut state = locked(&self.state);
        state.model = model.to_owned();
        if state.choice == choice {
            return;
        }
        state.withdrawn = choice.is_none();
        state.held = None;
        state.choice = choice;
    }

    /// Asks the engine which efforts the model takes, when somebody chose one.
    pub(crate) async fn learn(&self) {
        let model = {
            let state = locked(&self.state);
            if state.choice.is_none() {
                return;
            }
            state.model.clone()
        };
        if let Some(source) = &self.source {
            self.catalog
                .keep(&self.provider_id, &source.known_models(&self.provider_id));
        }
        if let Some(provider) = &self.provider {
            self.catalog
                .learn(&self.provider_id, provider.as_ref(), &model)
                .await;
        }
    }

    /// What to tell the engine before the turn that carries `text`. `None`: nothing, nobody
    /// chose. `from_person`: a message of the person, as opposed to a reminder, a
    /// continuation or a background output, which never open a segment.
    pub(crate) fn next_turn(&self, text: &str, from_person: bool) -> Option<EffortOrder> {
        let mut state = locked(&self.state);
        let asked = match state.choice {
            None if !state.withdrawn => return None,
            None => Asked {
                wanted: None,
                source: EffortSource::Default,
                reason: None,
            },
            Some(EffortChoice::Level(level)) => Asked {
                wanted: Some(level),
                source: EffortSource::User,
                reason: None,
            },
            Some(EffortChoice::Auto) => {
                let (level, reason) = state.auto(text, from_person);
                Asked {
                    wanted: Some(level),
                    source: EffortSource::Auto,
                    reason: Some(reason),
                }
            }
        };
        state.asked = Some(asked);
        let model = state.model.clone();
        drop(state);
        self.order_for(asked, model)
    }

    /// The same turn may be routed or retried on another model. Keep the
    /// original choice and segment, but use the destination's catalogue.
    pub(crate) fn for_model(&self, model: &str) -> Option<EffortOrder> {
        let asked = locked(&self.state).asked?;
        self.order_for(asked, model.to_owned())
    }

    fn order_for(&self, asked: Asked, model: String) -> Option<EffortOrder> {
        let Some(wanted) = asked.wanted else {
            return Some(EffortOrder::Set { level: None, model });
        };
        let supported = self.catalog.supported(&self.provider_id, &model);
        Some(match clamp(wanted, supported.as_deref(), asked.source) {
            Some(level) => EffortOrder::Set {
                level: Some(level),
                model,
            },
            None => EffortOrder::NotSupported,
        })
    }

    /// The efforts the model in force takes, when known.
    pub(crate) fn supported(&self) -> Option<Vec<EffortLevel>> {
        let state = locked(&self.state);
        self.catalog.supported(&self.provider_id, &state.model)
    }

    /// The engine answered. The event to send when the applied effort changed, or is not
    /// the one asked and the clients were not told yet.
    pub(crate) fn answered(&self, answer: EffortAnswer) -> Option<ChatEvent> {
        let mut state = locked(&self.state);
        let mut asked = state.asked?;
        let applied = match answer {
            // With a non-null choice, the reset only removed an old model's
            // sticky override. Its acknowledgement says nothing about the choice.
            EffortAnswer::Restored(_) if asked.wanted.is_some() => return None,
            EffortAnswer::Applied(level) | EffortAnswer::Restored(level) => level,
            EffortAnswer::NotSupported | EffortAnswer::Failed => None,
        };
        let differs = asked.wanted.is_some() && applied != asked.wanted;
        if answer == EffortAnswer::NotSupported || (differs && applied.is_some()) {
            asked.reason = Some(EffortReason::NotSupported);
        }
        // No readback is not a refusal. Auto still knows why it asked for this
        // level; the applied field remains null, never a guess.
        let changed = state.applied != applied;
        state.applied = applied;
        let saying = Some((applied, asked));
        if !changed && (!differs || state.said == saying) {
            return None;
        }
        state.said = saying;
        Some(ChatEvent::EffortChanged {
            effort: applied,
            requested: asked.wanted,
            source: asked.source,
            reason: asked.reason.map(|r| r.as_str().to_owned()),
        })
    }

    /// The turn stalled: `auto` thinks one step harder for the rest of the segment, once.
    /// `true` when it changed something.
    pub(crate) fn stalled(&self) -> bool {
        let mut state = locked(&self.state);
        if state.choice != Some(EffortChoice::Auto) {
            return false;
        }
        let supported = self.catalog.supported(&self.provider_id, &state.model);
        let supported = supported.as_deref();
        let Some(held) = state.held.as_mut().filter(|held| !held.raised) else {
            return false;
        };
        let Some(higher) = clamp(held.level, supported, EffortSource::Auto)
            .and_then(|level| one_step_up(level, supported))
        else {
            return false;
        };
        held.level = higher;
        held.reason = EffortReason::StalledTurn;
        held.raised = true;
        true
    }

    /// What [`HELD_KEY`] must be changed to (`Some(None)`: removed), once; `None` when the
    /// store has it already.
    pub(crate) fn to_save(&self) -> Option<Option<String>> {
        let mut state = locked(&self.state);
        let held = state.held.clone().and_then(|mut held| {
            held.segments = state
                .segmenter
                .segments()
                .into_iter()
                .filter(|segment| !segment.closed)
                .collect();
            serde_json::to_string(&held).ok()
        });
        if held == state.saved {
            return None;
        }
        state.saved.clone_from(&held);
        Some(held)
    }

    /// The record of a turn that just ended with `tool_calls` calls.
    pub(crate) fn record(&self, tool_calls: usize, stalled: bool) -> TurnEffort {
        let state = locked(&self.state);
        TurnEffort {
            effort: match (state.applied, state.asked) {
                (Some(level), _) => level.as_str(),
                (None, Some(_)) => UNKNOWN,
                (None, None) => NOT_SET,
            }
            .to_owned(),
            source: state
                .asked
                .map_or(EffortSource::Default, |asked| asked.source)
                .as_str()
                .to_owned(),
            model: state.model.clone(),
            tool_calls: i64::try_from(tool_calls).unwrap_or(i64::MAX),
            stalled,
        }
    }
}

impl State {
    /// The effort of the segment this turn belongs to.
    fn auto(&mut self, text: &str, from_person: bool) -> (EffortLevel, EffortReason) {
        // A reminder may arrive immediately after Auto was enabled. It must not
        // seed a segment (or consume its single escalation) before a person speaks.
        if from_person {
            let signature =
                TaskSignature::from_chat_request(text, false, None, ContextHints::default());
            // No harness label: moving the same work to another engine opens no segment.
            let observation =
                observe::observation(self.turn, "", &signature, &topic::topic_labels(text));
            self.turn = self.turn.saturating_add(1);
            let opens = self
                .segmenter
                .observe(&observation)
                .is_ok_and(|boundaries| !boundaries.is_empty());
            if opens || self.held.is_none() {
                let (level, reason) = segment_effort(&signature);
                self.held = Some(Held {
                    level,
                    reason,
                    raised: false,
                    segments: Vec::new(),
                });
            }
        }
        self.held.as_ref().map_or(
            (CONVERSATION_FLOOR, EffortReason::SegmentOrdinary),
            |held| (held.level, held.reason),
        )
    }
}

/// The efforts one model takes, and the one it runs at when nobody asks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ModelEfforts {
    pub supported: Vec<EffortLevel>,
    pub default: Option<EffortLevel>,
}

/// The efforts the models of each provider take, as the catalogues say.
#[derive(Debug, Default)]
pub(crate) struct EffortCatalog {
    /// Provider, then model.
    known: Mutex<HashMap<String, HashMap<String, ModelEfforts>>>,
    /// When each provider was last asked for its catalogue.
    asked: Mutex<HashMap<String, Instant>>,
}

/// A model id without its context-window suffix, in one case.
fn bare(model: &str) -> String {
    let model = model.trim();
    model
        .strip_suffix("[1m]")
        .unwrap_or(model)
        .to_ascii_lowercase()
}

impl EffortCatalog {
    /// The efforts of `model`; `None` when nothing said them.
    pub(crate) fn get(&self, provider_id: &str, model: &str) -> Option<ModelEfforts> {
        locked(&self.known)
            .get(provider_id)?
            .get(&bare(model))
            .cloned()
    }

    /// The levels `model` takes: `None` unknown, empty when it has none.
    pub(crate) fn supported(&self, provider_id: &str, model: &str) -> Option<Vec<EffortLevel>> {
        self.get(provider_id, model)
            .map(|efforts| efforts.supported)
    }

    /// Keeps what a catalogue says. A model it says nothing of keeps what was known.
    pub(crate) fn keep(&self, provider_id: &str, models: &[ModelInfo]) {
        let mut known = locked(&self.known);
        for model in models {
            if let Some(supported) = &model.supported_efforts {
                known.entry(provider_id.to_owned()).or_default().insert(
                    bare(&model.id),
                    ModelEfforts {
                        supported: supported.clone(),
                        default: model.default_effort,
                    },
                );
            }
        }
    }

    /// Asks `provider` for its catalogue unless a recent answer already covers `model`.
    /// Bounded, never an error: an unknown effort is not a refusal.
    pub(crate) async fn learn(&self, provider_id: &str, provider: &dyn AgentProvider, model: &str) {
        let good_for = if self.get(provider_id, model).is_some() {
            CATALOG_TTL
        } else {
            CATALOG_RETRY
        };
        {
            let mut asked = locked(&self.asked);
            if asked
                .get(provider_id)
                .is_some_and(|at| at.elapsed() < good_for)
            {
                return;
            }
            asked.insert(provider_id.to_owned(), Instant::now());
        }
        match tokio::time::timeout(CATALOG_TIMEOUT, provider.catalog()).await {
            Ok(Ok(models)) => self.keep(provider_id, &models),
            Ok(Err(error)) => {
                tracing::debug!(provider_id, %error, "no catalogue: the efforts stay unknown")
            }
            Err(_) => tracing::debug!(provider_id, "slow catalogue: the efforts stay unknown"),
        }
    }
}

/// Whether the last line of an answer asks the person something.
pub(crate) fn ends_on_a_question(text: &str) -> bool {
    text.trim_end_matches(|c: char| {
        c.is_whitespace() || matches!(c, '*' | '_' | '`' | '"' | '\'' | ')' | '»' | '”')
    })
    .ends_with(['?', '？'])
}
