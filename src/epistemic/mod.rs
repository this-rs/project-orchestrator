//! Epistemic model for ingested sources.
//!
//! Assimilating a source (an [`model::Observation`]) and deducing from it (a
//! [`model::Deduction`]) are distinct types. A [`revision::BeliefNetwork`]
//! derives how much each node can still be trusted from the state of its
//! support, so a contradiction or a retraction revises what depends on it.

pub mod injection;
pub mod model;
pub mod revision;

pub use model::{
    Deduction, DeductionError, EpistemicStatus, Ingestion, Observation, ObservationError,
    ObservationFlag, Source, SourceKind, TemporalFrame,
};
pub use revision::{BeliefNetwork, Change, JournalEntry, RevisionError, RevisionRecord, Standing};

pub mod web;
