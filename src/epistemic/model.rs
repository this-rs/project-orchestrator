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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    /// The bytes of a fetched web page, as received.
    Page,
    /// A summary written by a tool or a model, not the original content.
    Summary,
    /// An uploaded document.
    Document,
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
        })
    }

    /// A deduction is always a supposition, whatever its premises are.
    pub fn status(&self) -> EpistemicStatus {
        EpistemicStatus::Suppose
    }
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
