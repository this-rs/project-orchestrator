//! What Neo4j keeps otherwise than obrain does, the dates and the links that obrain keeps as a name apart
//! (`dates.rs`, `obrain/tenus.rs`): what is not there, the vectors, and what follows a segment of a conversation.

use anyhow::{bail, Result};
use obrain_common::types::Value;
use std::collections::BTreeMap;
use std::sync::Arc;

/// The labels that obrain alone has: the documents that are searched.
pub(super) fn is_internal(label: &str) -> bool {
    label.starts_with("Recherche")
}

/// About how many bytes a value weighs in a statement.
pub(super) fn weight(value: &Value) -> usize {
    match value {
        Value::String(text) => text.len(),
        Value::Vector(floats) => floats.len() * 9,
        Value::List(values) => values.iter().map(weight).sum(),
        _ => 9,
    }
}

/// What the adapter leaves out when there is none, and obrain writes empty: a statement asks whether it is null.
const LEFT_OUT: [(&str, &str); 6] = [
    ("Alert", "acknowledged_at"),
    ("Alert", "acknowledged_by"),
    ("AnchorEvent", "actor"),
    ("ChatSession", "owner"),
    ("Protocol", "project_id"),
    ("ProtocolRun", "project_id"),
];

/// Whether this is no value for Neo4j.
pub(super) fn is_none(label: &str, key: &str, value: &Value) -> bool {
    value.as_str() == Some("") && LEFT_OUT.contains(&(label, key))
}

// ── The vectors ─────────────────────────────────────────────────────────────

/// Where a label has a vector: the property of obrain that holds it, with its model and its date, the one of
/// Neo4j, and whether Neo4j has the model and the date beside it.
const VECTORS: [(&str, &str, &str, bool); 8] = [
    ("Note", "_po_note_embedding_v1", "embedding", true),
    ("Decision", "_po_decision_embedding_v1", "embedding", true),
    ("File", "_po_code_embedding_v1", "embedding", true),
    ("Function", "_po_code_embedding_v1", "embedding", true),
    ("DocumentChunk", "_po_chunk_embedding_v1", "embedding", true),
    (
        "SessionEpisode",
        "_po_episode_embedding_v1",
        "embedding",
        false,
    ),
    (
        "Trajectory",
        "_po_trajectory_embedding_v1",
        "query_embedding",
        false,
    ),
    (
        "TrajectoryNode",
        "_po_trajectory_context_embedding_v1",
        "context_embedding",
        false,
    ),
];

/// A vector, as Neo4j has it: its property, and those that go with it.
#[derive(Debug, PartialEq)]
pub(super) struct Vector {
    pub key: &'static str,
    pub values: Arc<[f32]>,
    pub beside: Vec<(&'static str, Value)>,
}

impl Vector {
    /// Whether a property is written from the vector: the one of a base that came from Neo4j may be older.
    pub(super) fn replaces(&self, key: &str) -> bool {
        key == self.key || self.beside.iter().any(|(beside, _)| *beside == key)
    }
}

/// The vector that a node holds; none when it has none, or when it is still the one of Neo4j.
pub(super) fn vector(label: &str, held: &BTreeMap<&str, &Value>) -> Result<Option<Vector>> {
    let Some((_, block, key, beside)) = VECTORS.iter().find(|(of, ..)| *of == label) else {
        return Ok(None);
    };
    let Some(held) = held.get(block) else {
        return Ok(None);
    };
    let Value::List(parts) = held else {
        bail!("{block} is not what PO writes");
    };
    let [Value::Vector(values), model @ Value::String(_), at @ Value::String(_)] = parts.as_ref()
    else {
        bail!("{block} is not what PO writes");
    };
    let beside = beside.then(|| {
        vec![
            ("embedding_model", model.clone()),
            ("embedded_at", at.clone()),
        ]
    });
    Ok(Some(Vector {
        key,
        values: values.clone(),
        beside: beside.unwrap_or_default(),
    }))
}

// ── The segments of a conversation ─────────────────────────────────────────

/// A boundary of a conversation leads from a segment to the next: it names both, and the conversation.
pub(super) const PRECEDES: &str = "PRECEDES";
pub(super) const SEGMENT: (&str, &str) = ("ConversationSegment", "conversation and id");

pub(super) fn segment(label: &str, said: impl Fn(&str) -> Option<String>) -> Option<String> {
    let of = (label == SEGMENT.0).then(|| said("conversation"))??;
    Some(format!("{of}\n{}", said("id")?))
}

pub(super) fn boundary(
    label: &str,
    said: impl Fn(&str) -> Option<String>,
) -> Option<(String, String)> {
    let of = (label == "ConversationBoundary").then(|| said("conversation"))??;
    let end = |key: &str| Some(format!("{of}\n{}", said(key)?));
    Some((end("from")?, end("to")?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_boundary_names_two_segments_of_its_conversation() {
        let of = |said: &'static [(&str, &str)]| {
            move |key: &str| {
                said.iter()
                    .find(|(k, _)| *k == key)
                    .map(|(_, v)| v.to_string())
            }
        };
        let boundary = boundary(
            "ConversationBoundary",
            of(&[("conversation", "c"), ("from", "1"), ("to", "2")]),
        );
        let segment = |id| segment("ConversationSegment", of(id));
        let ends = (
            segment(&[("conversation", "c"), ("id", "1")]),
            segment(&[("conversation", "c"), ("id", "2")]),
        );
        assert_eq!(boundary, ends.0.zip(ends.1));
        assert!(boundary.is_some());
        assert_eq!(
            super::segment("Note", of(&[("conversation", "c"), ("id", "1")])),
            None
        );
    }

    #[test]
    fn the_vector_that_po_wrote_takes_the_place_of_the_one_that_came_from_neo4j() {
        let [model, at, older] =
            ["a model", "2026-12-23T10:00:00Z", "an older model"].map(Value::from);
        let block =
            Value::List(vec![Value::Vector(vec![0.5].into()), model.clone(), at.clone()].into());
        let held = BTreeMap::from([
            ("_po_note_embedding_v1", &block),
            ("embedding_model", &older),
        ]);
        let found = vector("Note", &held).unwrap().unwrap();
        assert_eq!((found.key, &*found.values), ("embedding", &[0.5_f32][..]));
        assert_eq!(
            found.beside,
            [("embedding_model", model), ("embedded_at", at)]
        );
        assert!(["embedding", "embedding_model", "embedded_at"]
            .iter()
            .all(|key| found.replaces(key)));
        assert!(!found.replaces("content"));
        assert_eq!(vector("Project", &held).unwrap(), None);
        assert_eq!(
            vector("Note", &BTreeMap::from([("embedding_model", &older)])).unwrap(),
            None
        );
        for odd in [&older, &Value::List(vec![older.clone()].into())] {
            assert!(vector("Note", &BTreeMap::from([("_po_note_embedding_v1", odd)])).is_err());
        }
    }
}
