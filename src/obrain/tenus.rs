//! The links that Neo4j draws and that obrain keeps as a property of one of their ends, the holder: the name of
//! the other. A base that was copied from Neo4j has their edges as well, those of the copy.
//!
//! The way back draws them (`storage/migrator/retour.rs`), a neighbourhood shows them (`voisinage.rs`), and the
//! shape of the graph counts them (`causes.rs`).

use obrain_common::types::NodeId;
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;

use super::entites::noeud_servi;
use super::vues::{aretes_de_type, texte};
use super::Etat;
use crate::notes::EntityType;

/// A link of Neo4j that obrain keeps as a property of one of its ends, the holder: the name of the other.
#[derive(Debug)]
pub(crate) struct Link {
    pub kind: &'static str,
    pub holder: &'static str,
    pub key: &'static str,
    /// The other end, and the property that has its name.
    pub other: (&'static str, &'static str),
    /// From the other end to the holder.
    pub towards_the_holder: bool,
}

impl Link {
    /// The labels of its ends, in its direction.
    pub(super) fn ends(&self) -> (&'static str, &'static str) {
        match self.towards_the_holder {
            true => (self.other.0, self.holder),
            false => (self.holder, self.other.0),
        }
    }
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

pub(super) const LINKS: &[Link] = &[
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
pub(crate) const DRAWN_TOO: &str = "HAS_PLAN";

/// The links that a node of this label holds the other end of.
pub(crate) fn links_of(label: &str) -> impl Iterator<Item = &'static Link> + '_ {
    LINKS.iter().filter(move |link| link.holder == label)
}

/// The names by which a node of this label is the other end of a link.
pub(crate) fn names_of(label: &str) -> Vec<(&'static str, &'static str)> {
    let mut names: Vec<_> = LINKS.iter().map(|link| link.other).collect();
    names.sort_unstable();
    names.dedup();
    names.retain(|(of, _)| *of == label);
    names
}

/// The link of this type between nodes of these labels, when obrain keeps it as a name.
pub(crate) fn held_as_a_name(kind: &str, source: &str, destination: &str) -> Option<&'static Link> {
    let mut links = LINKS.iter();
    links.find(|link| link.kind == kind && link.ends() == (source, destination))
}

/// Whether a name leads to a node of this label. That of an environment, of a server of tools or of a trigger
/// always does: what names them goes with them.
fn mene(etat: &Etat, (label, key): (&str, &str), name: &str) -> bool {
    if (label, key) == ("Project", "slug") {
        return etat.projets.id_du_slug(name).is_some();
    }
    let genre = label.parse::<EntityType>();
    genre.map_or(true, |genre| noeud_servi(etat, &genre, name).is_some())
}

/// The links that this node of this label holds, and that no edge draws.
pub(super) fn non_traces(
    db: &ObrainDB,
    etat: &Etat,
    noeud: NodeId,
    label: &str,
) -> Vec<&'static Link> {
    let mut liens: Vec<_> = links_of(label).collect();
    liens.retain(|link| {
        let Some(nom) = texte(db, noeud, link.key).filter(|nom| !nom.is_empty()) else {
            return false;
        };
        let sens = match link.towards_the_holder {
            true => Direction::Incoming,
            false => Direction::Outgoing,
        };
        let traces = aretes_de_type(db, noeud, sens, link.kind).into_iter();
        let mut traces = traces.filter_map(|(autre, _)| texte(db, autre, link.other.1));
        !traces.any(|autre| autre == nom) && mene(etat, link.other, &nom)
    });
    liens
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
}
