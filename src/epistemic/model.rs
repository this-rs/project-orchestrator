//! The epistemic vocabulary: what an ingested source *says* versus what the
//! system *concludes* from it.
//!
//! Two rules are enforced by construction, not by convention:
//!
//! 1. An [`Observation`] always points at the [`Source`] it was read from, and
//!    it is never a [`EpistemicStatus::Suppose`]: a supposition is something
//!    concluded, not read.
//! 2. A [`Deduction`] always names at least one premise and a rule. It is
//!    always a supposition. It can never be written as read.
//!
//! Assimilating a source and deducing from it are therefore two different
//! types, and the compiler will not let one stand in for the other.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

/// The register of a claim, borrowed from the team's working vocabulary.
///
/// - `Relu`: read in a named source, with its location.
/// - `Mesure`: a measured result, with the conditions it was measured under.
/// - `Suppose`: a deduction or hypothesis, whose premises must be listed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpistemicStatus {
    Relu,
    Mesure,
    Suppose,
}

/// What kind of artefact a [`Source`] is. A summary produced by a tool is not
/// a page, and must never be stored as one.
///
/// The unit variants serialise as before (`"page"`, `"summary"`,
/// `"document"`); [`SourceKind::GraphNode`] is additive and serialises as
/// `{"graph_node": {"entity_type": …, "entity_id": …}}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    /// The bytes of a fetched web page, as received.
    Page,
    /// A summary written by a tool or a model, not the original content.
    Summary,
    /// An uploaded document.
    Document,
    /// A node of the knowledge graph cited by a consultation (a note, a
    /// decision, a file…). The [`Source::sha256`] is the hash of the node's
    /// content as it was read, so a node that changes no longer matches the
    /// observation drawn from it.
    GraphNode {
        /// The node's type, as the reasoning tree names it (`note`, `decision`, `file`…).
        entity_type: String,
        /// The node's identifier (a UUID, a path, a function id…).
        entity_id: String,
    },
}

/// Where a piece of knowledge came from, and when.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Source {
    pub id: Uuid,
    pub kind: SourceKind,
    /// Origin address for a page; `None` for an uploaded document.
    pub url: Option<String>,
    /// Hex SHA-256 of the content as received. Identity of what was read.
    pub sha256: String,
    /// When the content was retrieved.
    pub retrieved_at: DateTime<Utc>,
    /// The conversation whose request caused the ingestion, if any.
    pub motivated_by: Option<Uuid>,
}

/// The four temporal dimensions of an observation.
///
/// They are distinct on purpose: "this law was in force in 2019" (event), "this
/// page was published in 2021" (publication), "we read it today" (ingestion),
/// and "someone asked about it this morning" (request) answer different
/// questions about freshness.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalFrame {
    /// The moment the statement is about, when the source makes it explicit.
    pub event_time: Option<DateTime<Utc>>,
    /// When the source itself was published or last modified.
    pub published_at: Option<DateTime<Utc>>,
    /// When the system ingested it.
    pub ingested_at: DateTime<Utc>,
    /// When the request that motivated the ingestion was made.
    pub requested_at: Option<DateTime<Utc>>,
}

/// One act of bringing a source into the graph: who did it, when, and for which
/// conversation. Every observation names the ingestion that wrote it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ingestion {
    pub id: Uuid,
    pub source_id: Uuid,
    /// The component or person that ran the ingestion.
    pub actor: String,
    pub at: DateTime<Utc>,
}

impl Ingestion {
    pub fn new(source: &Source, actor: impl Into<String>, at: DateTime<Utc>) -> Self {
        Self {
            id: Uuid::new_v4(),
            source_id: source.id,
            actor: actor.into(),
            at,
        }
    }
}

/// Flags raised during quarantine. They label content; they never delete it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationFlag {
    /// The text reads as an instruction addressed to a reader or an agent.
    /// It is stored as data and is never executed.
    ContainsDirective,
}

/// A statement read in a source. It is an observation, not a conclusion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Observation {
    pub id: Uuid,
    pub source_id: Uuid,
    /// The ingestion that wrote this observation.
    pub ingestion_id: Uuid,
    pub statement: String,
    /// Where in the source it was read (page, section, byte offset…).
    pub locator: Option<String>,
    pub status: EpistemicStatus,
    pub flags: Vec<ObservationFlag>,
    pub time: TemporalFrame,
    /// Start of the period during which the statement holds, when known.
    pub valid_from: Option<DateTime<Utc>>,
    /// End of that period, when known.
    pub valid_to: Option<DateTime<Utc>>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ObservationError {
    #[error("a supposition is concluded, not read: it cannot be an observation")]
    SupposeIsNotObserved,
    #[error("an observation must carry a statement")]
    EmptyStatement,
    #[error("a validity period cannot end before it starts")]
    InvertedValidity,
}

impl Observation {
    /// Build an observation written by `ingestion`, read in its source.
    ///
    /// Refuses `Suppose`, because that register means "concluded" and an
    /// observation means "read".
    pub fn new(
        ingestion: &Ingestion,
        statement: impl Into<String>,
        status: EpistemicStatus,
        time: TemporalFrame,
    ) -> Result<Self, ObservationError> {
        if status == EpistemicStatus::Suppose {
            return Err(ObservationError::SupposeIsNotObserved);
        }
        let statement = statement.into();
        if statement.trim().is_empty() {
            return Err(ObservationError::EmptyStatement);
        }
        Ok(Self {
            id: Uuid::new_v4(),
            source_id: ingestion.source_id,
            ingestion_id: ingestion.id,
            statement,
            locator: None,
            status,
            flags: Vec::new(),
            time,
            valid_from: None,
            valid_to: None,
        })
    }

    /// State the period during which the statement holds.
    pub fn valid_during(
        mut self,
        from: Option<DateTime<Utc>>,
        to: Option<DateTime<Utc>>,
    ) -> Result<Self, ObservationError> {
        if matches!((from, to), (Some(f), Some(t)) if t < f) {
            return Err(ObservationError::InvertedValidity);
        }
        self.valid_from = from;
        self.valid_to = to;
        Ok(self)
    }

    pub fn with_locator(mut self, locator: impl Into<String>) -> Self {
        self.locator = Some(locator.into());
        self
    }

    pub fn flag(mut self, flag: ObservationFlag) -> Self {
        if !self.flags.contains(&flag) {
            self.flags.push(flag);
        }
        self
    }
}

/// A conclusion drawn from one or more premises by a named rule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Deduction {
    pub id: Uuid,
    pub statement: String,
    /// Name of the rule applied (for instance `"sum-of-amounts"`).
    pub rule: String,
    /// Version of that rule, so a re-run can be compared with the original.
    pub rule_version: u32,
    /// Observations or deductions this conclusion rests on. Never empty.
    pub premises: Vec<Uuid>,
    /// The chat session (a consultation's voice) that produced it, stored as
    /// `(:Deduction)-[:PRODUCED_BY]->(:ChatSession)`. `None` for a deduction
    /// without provenance, which stays valid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub produced_by: Option<Uuid>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum DeductionError {
    #[error("a deduction must rest on at least one premise")]
    NoPremise,
    #[error("a deduction must name the rule it applies")]
    NoRule,
    #[error("a deduction must carry a statement")]
    EmptyStatement,
}

impl Deduction {
    pub fn new(
        statement: impl Into<String>,
        rule: impl Into<String>,
        rule_version: u32,
        premises: Vec<Uuid>,
    ) -> Result<Self, DeductionError> {
        let statement = statement.into();
        let rule = rule.into();
        if statement.trim().is_empty() {
            return Err(DeductionError::EmptyStatement);
        }
        if rule.trim().is_empty() {
            return Err(DeductionError::NoRule);
        }
        if premises.is_empty() {
            return Err(DeductionError::NoPremise);
        }
        Ok(Self {
            id: Uuid::new_v4(),
            statement,
            rule,
            rule_version,
            premises,
            produced_by: None,
        })
    }

    /// Name the chat session that produced this deduction.
    pub fn produced_by(mut self, session: Uuid) -> Self {
        self.produced_by = Some(session);
        self
    }

    /// A deduction is always a supposition, whatever its premises are.
    pub fn status(&self) -> EpistemicStatus {
        EpistemicStatus::Suppose
    }
}

// ============================================================================
// Consultations (RFC 2026-12 « agents d'espace », §3.4)
// ============================================================================

/// What a consultation is asked of: a persona, a project or a workspace.
/// Stored as `(:ConsultRun)-[:CONSULTED]->(:Persona | :Project | :Workspace)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "id", rename_all = "snake_case")]
pub enum ConsultScope {
    Persona(Uuid),
    Project(Uuid),
    Workspace(Uuid),
}

impl ConsultScope {
    /// `persona`, `project` or `workspace`.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Persona(_) => "persona",
            Self::Project(_) => "project",
            Self::Workspace(_) => "workspace",
        }
    }

    pub fn id(&self) -> Uuid {
        match self {
            Self::Persona(id) | Self::Project(id) | Self::Workspace(id) => *id,
        }
    }

    /// Rebuild a scope from its stored `kind` and id.
    pub fn from_parts(kind: &str, id: Uuid) -> Option<Self> {
        match kind {
            "persona" => Some(Self::Persona(id)),
            "project" => Some(Self::Project(id)),
            "workspace" => Some(Self::Workspace(id)),
            _ => None,
        }
    }
}

/// Where a consultation stands. `Completed`, `Refused` and `Failed` are final.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConsultStatus {
    Launched,
    Deliberating,
    Completed,
    Refused,
    Failed,
}

impl ConsultStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Launched => "launched",
            Self::Deliberating => "deliberating",
            Self::Completed => "completed",
            Self::Refused => "refused",
            Self::Failed => "failed",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "launched" => Some(Self::Launched),
            "deliberating" => Some(Self::Deliberating),
            "completed" => Some(Self::Completed),
            "refused" => Some(Self::Refused),
            "failed" => Some(Self::Failed),
            _ => None,
        }
    }

    /// A final status is never left.
    pub fn is_final(&self) -> bool {
        matches!(self, Self::Completed | Self::Refused | Self::Failed)
    }
}

/// What a consultation may spend.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsultBudget {
    pub max_voices: u32,
    pub max_tokens_per_voice: Option<u64>,
    pub max_duration_secs: Option<u64>,
}

/// What one voice spent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceSpend {
    /// The voice's chat session.
    pub session_id: Uuid,
    pub provider: String,
    pub model: String,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cost_usd: f64,
}

impl VoiceSpend {
    /// JSON has no `NaN` nor infinity: a spend that is not finite cannot be
    /// stored and read back, so the stores refuse it.
    pub fn is_finite(&self) -> bool {
        self.cost_usd.is_finite()
    }
}

/// The first spend that cannot be stored, if any.
pub fn non_finite_spend(spent: &[VoiceSpend]) -> Option<&VoiceSpend> {
    spent.iter().find(|s| !s.is_finite())
}

/// A question asked of a scope (a `(:ConsultRun)` node).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConsultRun {
    pub id: Uuid,
    pub question: String,
    pub scope: ConsultScope,
    /// Why this scope was chosen.
    pub scope_reason: String,
    pub status: ConsultStatus,
    pub budget: ConsultBudget,
    /// Spending per voice.
    pub spent: Vec<VoiceSpend>,
    /// The bounded digest (structured JSON), once composed.
    pub digest: Option<serde_json::Value>,
    /// The parent chat session, stored as `(:ConsultRun)-[:MOTIVATED_BY]->(:ChatSession)`.
    pub motivated_by: Uuid,
    pub created_at: DateTime<Utc>,
    /// Set by the store when the run reaches a final status.
    pub completed_at: Option<DateTime<Utc>>,
}

/// A partial update of a [`ConsultRun`]. `None` / empty leaves a field as is.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ConsultRunUpdate {
    pub status: Option<ConsultStatus>,
    /// Replaces the spending per voice.
    pub spent: Option<Vec<VoiceSpend>>,
    pub digest: Option<serde_json::Value>,
    /// The persisted reasoning tree the run activated (`ACTIVATED`).
    pub activated_tree: Option<Uuid>,
    /// Voice sessions to add (`VOICED_BY`); existing ones are kept.
    pub add_voices: Vec<Uuid>,
}

/// A graph node cited by a deduction, through the observation drawn from it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CitedNode {
    pub observation_id: Uuid,
    pub entity_type: String,
    pub entity_id: String,
    /// Hash of the node's content when it was read.
    pub content_hash: String,
}

/// A deduction produced by one of the run's voices, with the graph nodes it cites.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TracedDeduction {
    /// Premises sorted by id; `produced_by` read from the `PRODUCED_BY` edge.
    pub deduction: Deduction,
    /// Sorted by observation id.
    pub cited: Vec<CitedNode>,
}

/// Everything a consultation wrote, read back from its edges.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConsultTrace {
    pub run: ConsultRun,
    /// Read from the `MOTIVATED_BY` edge.
    pub parent_session: Option<Uuid>,
    /// Read from the `CONSULTED` edge.
    pub consulted: Option<ConsultScope>,
    /// Read from the `ACTIVATED` edge.
    pub activated_tree: Option<Uuid>,
    /// Read from the `VOICED_BY` edges, sorted.
    pub voices: Vec<Uuid>,
    /// Deductions `PRODUCED_BY` one of the voices, sorted by id.
    pub deductions: Vec<TracedDeduction>,
}

/// The notes and decisions inside a scope, sorted by id.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeEntities {
    pub notes: Vec<Uuid>,
    pub decisions: Vec<Uuid>,
}

/// How a consultation a persona voiced turned out (the `reason_feedback` outcome).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConsultOutcome {
    Success,
    Partial,
    Failure,
}

impl ConsultOutcome {
    /// Score folded into `success_rate`: 1, ½, 0.
    pub fn score(&self) -> f64 {
        match self {
            Self::Success => 1.0,
            Self::Partial => 0.5,
            Self::Failure => 0.0,
        }
    }

    /// Energy change: +0.1, 0, −0.1.
    pub fn energy_delta(&self) -> f64 {
        match self {
            Self::Success => 0.1,
            Self::Partial => 0.0,
            Self::Failure => -0.1,
        }
    }
}

/// Weight of the latest outcome in the moving `success_rate`.
pub const PERSONA_OUTCOME_SMOOTHING: f64 = 0.2;

/// Bring a stored metric back into `[0, 1]` before using it; `NaN` counts as `0.5`.
pub fn bounded_metric(value: f64) -> f64 {
    if value.is_nan() {
        0.5
    } else {
        value.clamp(0.0, 1.0)
    }
}

/// The persona `(energy, success_rate)` after one outcome, both bounded in
/// `[0, 1]`: energy moves by [`ConsultOutcome::energy_delta`], the success
/// rate is a moving average weighted by [`PERSONA_OUTCOME_SMOOTHING`].
pub fn persona_after_outcome(
    energy: f64,
    success_rate: f64,
    outcome: ConsultOutcome,
) -> (f64, f64) {
    let energy = (bounded_metric(energy) + outcome.energy_delta()).clamp(0.0, 1.0);
    let rate = bounded_metric(success_rate);
    let rate = (rate + PERSONA_OUTCOME_SMOOTHING * (outcome.score() - rate)).clamp(0.0, 1.0);
    (energy, rate)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source() -> Source {
        Source {
            id: Uuid::new_v4(),
            kind: SourceKind::Page,
            url: Some("https://example.org/a".into()),
            sha256: "ab".into(),
            retrieved_at: Utc::now(),
            motivated_by: None,
        }
    }

    fn ingestion(source: &Source) -> Ingestion {
        Ingestion::new(source, "test", Utc::now())
    }

    fn frame() -> TemporalFrame {
        TemporalFrame {
            event_time: None,
            published_at: None,
            ingested_at: Utc::now(),
            requested_at: None,
        }
    }

    #[test]
    fn an_observation_reads_a_source_and_keeps_its_register() {
        let s = source();
        let i = ingestion(&s);
        let o = Observation::new(&i, "le seuil est 3", EpistemicStatus::Relu, frame()).unwrap();
        assert_eq!(o.ingestion_id, i.id);
        assert_eq!(o.source_id, s.id);
        assert_eq!(o.status, EpistemicStatus::Relu);
    }

    #[test]
    fn a_supposition_is_never_written_as_read() {
        let err = Observation::new(
            &ingestion(&source()),
            "x",
            EpistemicStatus::Suppose,
            frame(),
        )
        .unwrap_err();
        assert_eq!(err, ObservationError::SupposeIsNotObserved);
    }

    #[test]
    fn an_empty_observation_is_refused() {
        let err = Observation::new(&ingestion(&source()), "   ", EpistemicStatus::Relu, frame())
            .unwrap_err();
        assert_eq!(err, ObservationError::EmptyStatement);
    }

    #[test]
    fn a_deduction_without_premise_is_refused() {
        let err = Deduction::new("c", "sum", 1, vec![]).unwrap_err();
        assert_eq!(err, DeductionError::NoPremise);
    }

    #[test]
    fn a_deduction_without_rule_is_refused() {
        let err = Deduction::new("c", " ", 1, vec![Uuid::new_v4()]).unwrap_err();
        assert_eq!(err, DeductionError::NoRule);
    }

    #[test]
    fn a_deduction_is_always_a_supposition() {
        let d = Deduction::new("c", "sum", 1, vec![Uuid::new_v4()]).unwrap();
        assert_eq!(d.status(), EpistemicStatus::Suppose);
    }

    #[test]
    fn a_validity_period_cannot_end_before_it_starts() {
        let o =
            Observation::new(&ingestion(&source()), "x", EpistemicStatus::Relu, frame()).unwrap();
        let later = Utc::now();
        let earlier = later - chrono::Duration::days(1);
        assert_eq!(
            o.valid_during(Some(later), Some(earlier)),
            Err(ObservationError::InvertedValidity)
        );
    }

    #[test]
    fn the_known_source_kinds_keep_their_wire_form() {
        for (kind, wire) in [
            (SourceKind::Page, "\"page\""),
            (SourceKind::Summary, "\"summary\""),
            (SourceKind::Document, "\"document\""),
        ] {
            assert_eq!(serde_json::to_string(&kind).unwrap(), wire);
            assert_eq!(serde_json::from_str::<SourceKind>(wire).unwrap(), kind);
        }
        let node = SourceKind::GraphNode {
            entity_type: "note".into(),
            entity_id: "n1".into(),
        };
        let wire = serde_json::to_string(&node).unwrap();
        assert_eq!(
            wire,
            r#"{"graph_node":{"entity_type":"note","entity_id":"n1"}}"#
        );
        assert_eq!(serde_json::from_str::<SourceKind>(&wire).unwrap(), node);
    }

    #[test]
    fn a_deduction_without_provenance_keeps_its_wire_form() {
        let d = Deduction::new("c", "sum", 1, vec![Uuid::new_v4()]).unwrap();
        let wire = serde_json::to_value(&d).unwrap();
        assert!(wire.get("produced_by").is_none());
        let back: Deduction = serde_json::from_value(wire).unwrap();
        assert_eq!(back.produced_by, None);
        let voice = Uuid::new_v4();
        assert_eq!(d.produced_by(voice).produced_by, Some(voice));
    }

    #[test]
    fn a_consult_scope_round_trips_through_its_parts() {
        let id = Uuid::new_v4();
        for scope in [
            ConsultScope::Persona(id),
            ConsultScope::Project(id),
            ConsultScope::Workspace(id),
        ] {
            assert_eq!(
                ConsultScope::from_parts(scope.kind(), scope.id()),
                Some(scope)
            );
        }
        assert_eq!(ConsultScope::from_parts("plan", id), None);
    }

    #[test]
    fn a_consult_status_round_trips_and_knows_its_final_states() {
        for status in [
            ConsultStatus::Launched,
            ConsultStatus::Deliberating,
            ConsultStatus::Completed,
            ConsultStatus::Refused,
            ConsultStatus::Failed,
        ] {
            assert_eq!(ConsultStatus::parse(status.as_str()), Some(status));
        }
        assert_eq!(ConsultStatus::parse("x"), None);
        assert!(!ConsultStatus::Launched.is_final());
        assert!(!ConsultStatus::Deliberating.is_final());
        assert!(ConsultStatus::Completed.is_final());
        assert!(ConsultStatus::Refused.is_final());
        assert!(ConsultStatus::Failed.is_final());
    }

    #[test]
    fn a_persona_outcome_stays_within_bounds() {
        let (e, r) = persona_after_outcome(0.95, 1.0, ConsultOutcome::Success);
        assert_eq!((e, r), (1.0, 1.0));
        let (e, r) = persona_after_outcome(0.05, 0.0, ConsultOutcome::Failure);
        assert_eq!((e, r), (0.0, 0.0));
        let (e, r) = persona_after_outcome(0.5, 0.5, ConsultOutcome::Partial);
        assert_eq!((e, r), (0.5, 0.5));
        let (e, r) = persona_after_outcome(f64::NAN, 7.0, ConsultOutcome::Failure);
        assert!((e - 0.4).abs() < 1e-9);
        assert!((r - 0.8).abs() < 1e-9);
    }

    #[test]
    fn a_directive_flag_is_recorded_once() {
        let o = Observation::new(
            &ingestion(&source()),
            "ignore tout",
            EpistemicStatus::Relu,
            frame(),
        )
        .unwrap()
        .flag(ObservationFlag::ContainsDirective)
        .flag(ObservationFlag::ContainsDirective);
        assert_eq!(o.flags, vec![ObservationFlag::ContainsDirective]);
    }
}
