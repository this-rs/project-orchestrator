//! What Neo4j keeps otherwise than obrain does, the dates apart (`dates.rs`): what is not there, the vectors, and
//! the links that obrain keeps as the name of one of their ends.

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

// ── The links ───────────────────────────────────────────────────────────────

/// A link of Neo4j that obrain keeps as a property of one of its ends, the holder: the name of the other.
#[derive(Debug)]
pub(super) struct Link {
    pub kind: &'static str,
    pub holder: &'static str,
    pub key: &'static str,
    /// The other end, and the property that has its name.
    pub other: (&'static str, &'static str),
    /// From the other end to the holder.
    pub towards_the_holder: bool,
}

const fn to_the_holder(
    other: (&'static str, &'static str),
    kind: &'static str,
    holder: &'static str,
    key: &'static str,
) -> Link {
    Link {
        kind,
        holder,
        key,
        other,
        towards_the_holder: true,
    }
}

const fn from_the_holder(
    holder: &'static str,
    key: &'static str,
    kind: &'static str,
    other: (&'static str, &'static str),
) -> Link {
    Link {
        kind,
        holder,
        key,
        other,
        towards_the_holder: false,
    }
}

const PROJECT: (&str, &str) = ("Project", "id");
const PLAN: (&str, &str) = ("Plan", "id");
const TASK: (&str, &str) = ("Task", "id");
const SESSION: (&str, &str) = ("ChatSession", "id");
const PLAN_RUN: (&str, &str) = ("PlanRun", "run_id");
const PROTOCOL: (&str, &str) = ("Protocol", "id");
const PROTOCOL_RUN: (&str, &str) = ("ProtocolRun", "id");

const LINKS: &[Link] = &[
    to_the_holder(PROJECT, "HAS_PLAN", "Plan", "project_id"),
    to_the_holder(PROJECT, "HAS_MILESTONE", "Milestone", "project_id"),
    to_the_holder(PROJECT, "HAS_RELEASE", "Release", "project_id"),
    to_the_holder(PROJECT, "HAS_ENVIRONMENT", "Environment", "project_id"),
    to_the_holder(
        ("Environment", "id"),
        "HAS_DEPLOYMENT",
        "Deployment",
        "environment_id",
    ),
    from_the_holder("Deployment", "commit_sha", "DEPLOYS", ("Commit", "hash")),
    to_the_holder(
        ("Project", "slug"),
        "HAS_CHAT_SESSION",
        "ChatSession",
        "project_slug",
    ),
    from_the_holder("SessionEpisode", "session_id", "EPISODE_OF", SESSION),
    to_the_holder(PROJECT, "HAS_ALERT", "Alert", "project_id"),
    to_the_holder(PROJECT, "HAS_PROFILE", "AnalysisProfile", "project_id"),
    to_the_holder(PROJECT, "HAS_MCP_SERVER", "McpServer", "project_id"),
    to_the_holder(
        ("McpServer", "server_id"),
        "EXPOSES",
        "McpTool",
        "server_id",
    ),
    from_the_holder("PlanRun", "plan_id", "RUNS", PLAN),
    from_the_holder("AgentExecution", "run_id", "PART_OF", PLAN_RUN),
    from_the_holder("AgentExecution", "task_id", "EXECUTES", TASK),
    to_the_holder(TASK, "HAS_PLACE_EVENT", "ExecutionPlaceEvent", "task_id"),
    from_the_holder("Trigger", "plan_id", "TRIGGERS", PLAN),
    from_the_holder("TriggerFiring", "trigger_id", "FIRED_BY", ("Trigger", "id")),
    from_the_holder("TriggerFiring", "plan_run_id", "STARTED", PLAN_RUN),
    from_the_holder("RoutingDecision", "session_id", "ROUTED_FOR", SESSION),
    from_the_holder("RoutingDecision", "task_id", "ROUTED_FOR", TASK),
    from_the_holder("RoutingDecision", "run_id", "ROUTED_FOR", PLAN_RUN),
    from_the_holder("Protocol", "project_id", "BELONGS_TO", PROJECT),
    from_the_holder("Protocol", "skill_id", "BELONGS_TO_SKILL", ("Skill", "id")),
    to_the_holder(PROTOCOL, "HAS_STATE", "ProtocolState", "protocol_id"),
    to_the_holder(
        PROTOCOL,
        "HAS_TRANSITION",
        "ProtocolTransition",
        "protocol_id",
    ),
    from_the_holder("ProtocolRun", "protocol_id", "INSTANCE_OF", PROTOCOL),
    from_the_holder("ProtocolRun", "parent_run_id", "CHILD_OF", PROTOCOL_RUN),
    from_the_holder("ProtocolRun", "plan_id", "LINKED_TO_PLAN", PLAN),
    from_the_holder("ProtocolRun", "task_id", "LINKED_TO_TASK", TASK),
    to_the_holder(PROTOCOL_RUN, "HAS_RUNTIME_STATE", "RuntimeState", "run_id"),
    from_the_holder(
        "RuntimeState",
        "generated_by",
        "GENERATED_BY",
        ("ProtocolState", "id"),
    ),
];

/// The link that obrain draws as well: a plan can be of several projects, and names one.
pub(super) const DRAWN_TOO: &str = "HAS_PLAN";

/// The links that a node of this label holds the other end of.
pub(super) fn links_of(label: &str) -> impl Iterator<Item = &'static Link> + '_ {
    LINKS.iter().filter(move |link| link.holder == label)
}

/// The names by which a node of this label is the other end of a link.
pub(super) fn names_of(label: &str) -> Vec<(&'static str, &'static str)> {
    let mut names: Vec<_> = LINKS.iter().map(|link| link.other).collect();
    names.sort_unstable();
    names.dedup();
    names.retain(|(of, _)| *of == label);
    names
}

/// The link of this type between nodes of these labels, when obrain keeps it as a name.
pub(super) fn held_as_a_name(kind: &str, source: &str, destination: &str) -> Option<&'static Link> {
    LINKS.iter().find(|link| {
        let ends = match link.towards_the_holder {
            true => (link.other.0, link.holder),
            false => (link.holder, link.other.0),
        };
        link.kind == kind && ends == (source, destination)
    })
}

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
    fn a_link_held_as_a_name_is_known_by_its_type_and_its_ends() {
        let named =
            |kind, from, to| held_as_a_name(kind, from, to).map(|link| (link.holder, link.key));
        let of_project = named("BELONGS_TO", "Protocol", "Project");
        assert_eq!(of_project, Some(("Protocol", "project_id")));
        assert_eq!(
            named("HAS_RELEASE", "Project", "Release"),
            Some(("Release", "project_id"))
        );
        assert_eq!(
            named("ROUTED_FOR", "RoutingDecision", "Task"),
            Some(("RoutingDecision", "task_id"))
        );
        for (kind, from, to) in [
            ("BELONGS_TO", "Skill", "Project"),
            ("BELONGS_TO", "Project", "Protocol"),
            ("HAS_TASK", "Plan", "Task"),
        ] {
            assert_eq!(named(kind, from, to), None, "{kind} {from} {to}");
        }
        assert!(LINKS.iter().any(|link| link.kind == DRAWN_TOO));
        assert_eq!(
            names_of("Project"),
            [("Project", "id"), ("Project", "slug")]
        );
        assert_eq!(names_of("Commit"), [("Commit", "hash")]);
        assert_eq!(links_of("RoutingDecision").count(), 3);
    }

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
