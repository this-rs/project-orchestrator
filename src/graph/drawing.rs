//! The graph of a project as it is drawn, one layer over the other.
//!
//! A layer that cannot be read is an error, never an empty one: who follows the changes of a graph
//! ([`super::delta`]) would take what it held for deleted.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::future::Future;

use anyhow::Result;
use chrono::{DateTime, Utc};
use futures::{stream, StreamExt, TryStreamExt};
use serde::Serialize;
use serde_json::{json, Value};
use uuid::Uuid;

use crate::neo4j::client::pascal_to_snake_case;
use crate::neo4j::models::{ChatGraphSession, PmGraphNode, ProjectNode};
use crate::neo4j::GraphStore;
use crate::notes::{EntityType, NoteFilters, NoteStatus};

/// The nodes of a layer that anybody can ask for. Without a bound, one request reads the whole base.
pub const MOST_NODES: usize = 20_000;
/// Those of a layer when nobody says how many.
pub const NODES: usize = 5_000;
/// The conversations that are shown, beside those whose agent works now.
const CONVERSATIONS: usize = 20;
/// Two notes are linked from this weight on.
const WEAKEST_SYNAPSE: f64 = 0.1;
/// The reads of a layer that are made at once, when each of its nodes has its own.
const AT_ONCE: usize = 8;

/// What a graph is made of, in the order in which it is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Layer {
    /// The files and their symbols, and the features that they make.
    Code,
    /// The files that change together.
    Fabric,
    /// The notes, the decisions, the constraints.
    Knowledge,
    /// What links the notes.
    Neural,
    Skills,
    /// The protocols and their states.
    Behavioral,
    /// The plans, their tasks and steps, the milestones and the releases, and the commits that came of them.
    Pm,
    Chat,
}

impl Layer {
    pub const ALL: [Self; 8] = [
        Self::Code,
        Self::Fabric,
        Self::Knowledge,
        Self::Neural,
        Self::Skills,
        Self::Behavioral,
        Self::Pm,
        Self::Chat,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Code => "code",
            Self::Fabric => "fabric",
            Self::Knowledge => "knowledge",
            Self::Neural => "neural",
            Self::Skills => "skills",
            Self::Behavioral => "behavioral",
            Self::Pm => "pm",
            Self::Chat => "chat",
        }
    }

    /// The layer that things of this kind are nodes of.
    fn of(kind: &str) -> Option<Self> {
        use EntityType as Kind;
        Some(match kind.parse().ok()? {
            Kind::File | Kind::Function | Kind::Struct | Kind::Trait | Kind::Enum => Self::Code,
            Kind::FeatureGraph => Self::Code,
            Kind::Note | Kind::Decision | Kind::Constraint => Self::Knowledge,
            Kind::Skill => Self::Skills,
            Kind::Protocol | Kind::ProtocolState => Self::Behavioral,
            Kind::Plan | Kind::Task | Kind::Step => Self::Pm,
            Kind::Milestone | Kind::Release | Kind::Commit => Self::Pm,
            Kind::ChatSession => Self::Chat,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Node {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub label: String,
    pub layer: Layer,
    pub attributes: Value,
    /// When it last changed, for the kinds that say it.
    #[serde(skip)]
    pub at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Edge {
    pub source: String,
    pub target: String,
    #[serde(rename = "type")]
    pub kind: String,
    /// The layer that draws it.
    pub layer: Layer,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attributes: Option<Value>,
}

/// Files that the analysis of the code put together.
#[derive(Debug, Clone, Serialize)]
pub struct Community {
    pub id: i64,
    pub label: String,
    pub file_count: usize,
    pub key_files: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Counts {
    pub nodes: usize,
    pub edges: usize,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
    pub communities: Vec<Community>,
    /// What each layer that was asked for holds.
    pub stats: BTreeMap<Layer, Counts>,
}

/// What is asked of a graph.
#[derive(Debug, Clone)]
pub struct Asked {
    pub layers: BTreeSet<Layer>,
    /// The nodes of a layer, at most.
    pub limit: usize,
    /// Of the files, those of this community only.
    pub community: Option<i64>,
    /// The conversations whose agent works now: they are always shown, whatever they discussed.
    pub live: Vec<Uuid>,
}

/// The graph of a project.
pub async fn draw(store: &dyn GraphStore, project: &ProjectNode, asked: &Asked) -> Result<Graph> {
    let mut drawing = Drawing {
        store,
        project,
        asked,
        graph: Graph::default(),
        links: Vec::new(),
    };
    for layer in &asked.layers {
        match layer {
            Layer::Code => drawing.code().await?,
            Layer::Fabric => drawing.fabric().await?,
            Layer::Knowledge => drawing.knowledge().await?,
            Layer::Neural => drawing.neural().await?,
            Layer::Skills => drawing.skills().await?,
            Layer::Behavioral => drawing.behavioral().await?,
            Layer::Pm => drawing.pm().await?,
            Layer::Chat => drawing.chat().await?,
        }
    }
    Ok(drawing.done())
}

struct Drawing<'a> {
    store: &'a dyn GraphStore,
    project: &'a ProjectNode,
    asked: &'a Asked,
    graph: Graph,
    /// The edges, with the layer of each of their ends.
    links: Vec<([Option<Layer>; 2], Edge)>,
}

/// An end of an edge: the layer that it is a node of, when it is known, and its id.
type End = (Option<Layer>, String);

fn end(kind: &str, id: impl ToString) -> End {
    (Layer::of(kind), id.to_string())
}

impl Drawing<'_> {
    fn node(&mut self, layer: Layer, kind: &str, id: impl ToString, label: String, says: Value) {
        self.dated(layer, kind, id, label, says, None);
    }

    fn dated(
        &mut self,
        layer: Layer,
        kind: &str,
        id: impl ToString,
        label: String,
        attributes: Value,
        at: Option<DateTime<Utc>>,
    ) {
        self.graph.nodes.push(Node {
            id: id.to_string(),
            kind: kind.to_string(),
            label,
            layer,
            attributes,
            at,
        });
    }

    fn link(&mut self, layer: Layer, kind: &str, from: End, to: End, attributes: Option<Value>) {
        let edge = Edge {
            source: from.1,
            target: to.1,
            kind: kind.to_string(),
            layer,
            attributes,
        };
        self.links.push(([from.0, to.0], edge));
    }

    /// The edges are those whose two ends are there. An end of a layer that was not asked for is there: who asks
    /// for the layers one after the other has it already, or will.
    fn done(mut self) -> Graph {
        let nodes = &self.graph.nodes;
        let here: HashSet<&str> = nodes.iter().map(|n| n.id.as_str()).collect();
        let asked = &self.asked.layers;
        let there = |layer: Option<Layer>, id: &str| {
            here.contains(id) || layer.is_some_and(|layer| !asked.contains(&layer))
        };
        self.links
            .retain(|([from, to], e)| there(*from, &e.source) && there(*to, &e.target));
        let edges: Vec<Edge> = self.links.into_iter().map(|(_, edge)| edge).collect();
        let mut stats: BTreeMap<_, Counts> =
            asked.iter().map(|l| (*l, Counts::default())).collect();
        for node in nodes {
            stats.entry(node.layer).or_default().nodes += 1;
        }
        for edge in &edges {
            stats.entry(edge.layer).or_default().edges += 1;
        }
        Graph {
            edges,
            stats,
            ..self.graph
        }
    }

    async fn code(&mut self) -> Result<()> {
        let (store, project, limit) = (self.store, self.project.id, self.asked.limit);
        let files = store.list_project_files(project).await?;
        let known = store
            .get_most_connected_files_for_project(project, files.len())
            .await?;
        let known: HashMap<&str, _> = known.iter().map(|f| (f.path.as_str(), f)).collect();
        let community_of = |path: &str| known.get(path).and_then(|f| f.community_id);
        let wanted = |path: &str| {
            let asked = self.asked.community;
            asked.is_none() || community_of(path) == asked
        };
        let shown: Vec<_> = files
            .iter()
            .filter(|f| wanted(&f.path))
            .take(limit)
            .collect();
        for file in &shown {
            let about = known.get(file.path.as_str());
            let says = json!({
                "language": file.language,
                "pagerank": about.and_then(|a| a.pagerank),
                "betweenness": about.and_then(|a| a.betweenness),
                "community_id": about.and_then(|a| a.community_id),
                "community_label": about.and_then(|a| a.community_label.clone()),
                "imports": about.map_or(0, |a| a.imports),
                "dependents": about.map_or(0, |a| a.dependents),
            });
            let label = file.path.rsplit('/').next().unwrap_or(&file.path);
            let read = Some(file.last_parsed);
            self.dated(Layer::Code, "file", &file.path, label.into(), says, read);
        }
        let paths: Vec<String> = shown.iter().map(|f| f.path.clone()).collect();
        for (from, to) in store.get_import_edges_among(project, &paths).await? {
            let (from, to) = (end("file", from), end("file", to));
            self.link(Layer::Code, "IMPORTS", from, to, None);
        }

        // Its symbols, with what the files leave of the limit.
        let left = limit - shown.len();
        let read = match (left, self.asked.community) {
            (0, _) => 0,
            (_, None) => left,
            // Those of the other communities are read, and left out.
            (_, Some(_)) => MOST_NODES,
        };
        let symbols = store.list_project_symbols(project, read).await?;
        let of: HashSet<&str> = paths.iter().map(String::as_str).collect();
        let symbols = symbols.iter().filter(|s| of.contains(s.3.as_str()));
        let symbols: Vec<_> = symbols.take(left).collect();
        for (id, name, kind, file, visibility, line) in &symbols {
            let says = json!({"file_path": file, "visibility": visibility, "line_start": line});
            self.node(Layer::Code, kind, id, name.clone(), says);
            let (from, to) = (end("file", file), end(kind, id));
            self.link(Layer::Code, "CONTAINS", from, to, None);
        }
        let ids: Vec<String> = symbols.iter().map(|s| s.0.clone()).collect();
        for (from, to) in store.get_call_edges_among(project, &ids).await? {
            let (from, to) = (end("function", from), end("function", to));
            self.link(Layer::Code, "CALLS", from, to, None);
        }
        for (from, to, kind) in store.get_project_inheritance_edges(project).await? {
            let (from, to) = (end("struct", from), end("struct", to));
            self.link(Layer::Code, &kind, from, to, None);
        }

        // The features. A symbol is known there by its name, in its file.
        let named = symbols.iter().map(|s| ((s.3.as_str(), s.1.as_str()), &s.0));
        let named: HashMap<_, _> = named.collect();
        let features = store.list_feature_graphs(Some(project)).await?;
        let members = each(
            features
                .iter()
                .map(|f| store.get_feature_graph_detail(f.id)),
        )
        .await?;
        for (feature, members) in features.iter().zip(members) {
            let says = json!({
                "description": feature.description,
                "entity_count": feature.entity_count,
                "entry_function": feature.entry_function,
            });
            let name = feature.name.clone();
            self.node(Layer::Code, "feature_graph", feature.id, name, says);
            for member in members.into_iter().flat_map(|m| m.entities) {
                let place = (member.file_path.as_deref(), member.name.as_deref());
                let symbol = match place {
                    (Some(file), Some(name)) => named.get(&(file, name)),
                    _ => None,
                };
                let id = symbol.map_or(member.entity_id, |id| id.to_string());
                let (from, to) = (
                    end("feature_graph", feature.id),
                    end(&member.entity_type, id),
                );
                let role = Some(json!({"role": member.role}));
                self.link(Layer::Code, "INCLUDES_ENTITY", from, to, role);
            }
        }

        let communities = store.get_project_communities(project).await?;
        self.graph.communities = communities
            .into_iter()
            .map(|c| Community {
                id: c.community_id,
                label: c.community_label,
                file_count: c.file_count,
                key_files: c.key_files,
            })
            .collect();
        Ok(())
    }

    async fn fabric(&mut self) -> Result<()> {
        let most = self.asked.limit as i64;
        let pairs = self.store.get_co_change_graph(self.project.id, 1, most);
        for pair in pairs.await? {
            let says = json!({"co_change_count": pair.count, "last_at": pair.last_at});
            let (from, to) = (end("file", pair.file_a), end("file", pair.file_b));
            self.link(Layer::Fabric, "CO_CHANGED", from, to, Some(says));
        }
        Ok(())
    }

    async fn knowledge(&mut self) -> Result<()> {
        let (store, project, limit) = (self.store, self.project.id, self.asked.limit);
        let active = NoteFilters {
            status: Some(vec![NoteStatus::Active]),
            // What it is without one is far less.
            limit: Some(limit as i64),
            ..Default::default()
        };
        let (notes, _) = store.list_notes(Some(project), None, &active).await?;
        let decisions = store.get_project_decisions_for_graph(project).await?;
        let constraints = store.get_project_constraints(project).await?;
        let there_are = [notes.len(), decisions.len(), constraints.len()];
        let [of_notes, of_decisions, of_constraints] = shares(limit, there_are);

        for note in notes.iter().take(of_notes) {
            let says = json!({
                "note_type": note.note_type.to_string(),
                "importance": format!("{:?}", note.importance).to_lowercase(),
                "energy": note.energy,
                "status": note.status.to_string(),
            });
            let at = note.last_confirmed_at.max(Some(note.created_at));
            self.dated(
                Layer::Knowledge,
                "note",
                note.id,
                note.graph_label(),
                says,
                at,
            );
        }
        for (note, kind, id) in store.get_project_note_entity_links(project).await? {
            let (from, to) = (end("note", note), end(&kind, id));
            self.link(Layer::Knowledge, "LINKED_TO", from, to, None);
        }
        for (decision, affects) in decisions.into_iter().take(of_decisions) {
            let id = decision.id;
            let says = json!({
                "status": format!("{:?}", decision.status).to_lowercase(),
                "chosen_option": decision.chosen_option,
                "rationale": decision.rationale,
            });
            let (label, at) = (cut(&decision.description), Some(decision.decided_at));
            self.dated(Layer::Knowledge, "decision", id, label, says, at);
            for affected in affects {
                let says = json!({
                    "entity_type": affected.entity_type,
                    "impact": affected.impact_description,
                });
                let to = end(&affected.entity_type, affected.entity_id);
                self.link(
                    Layer::Knowledge,
                    "AFFECTS",
                    end("decision", id),
                    to,
                    Some(says),
                );
            }
        }
        for (constraint, plan) in constraints.into_iter().take(of_constraints) {
            let id = constraint.id;
            let says = json!({
                "constraint_type": constraint.constraint_type.to_string(),
                "enforced_by": constraint.enforced_by,
            });
            let label = cut(&constraint.description);
            self.node(Layer::Knowledge, "constraint", id, label, says);
            let (from, to) = (end("plan", plan), end("constraint", id));
            self.link(Layer::Knowledge, "CONSTRAINED_BY", from, to, None);
        }
        Ok(())
    }

    async fn neural(&mut self) -> Result<()> {
        let synapses = self
            .store
            .get_project_note_synapses(self.project.id, WEAKEST_SYNAPSE);
        let mut synapses = synapses.await?;
        // Without the notes, nothing says which: the strongest.
        if !self.asked.layers.contains(&Layer::Knowledge) {
            synapses.sort_by(|(.., a), (.., b)| b.total_cmp(a));
            synapses.truncate(self.asked.limit);
        }
        for (from, to, weight) in synapses {
            let (from, to) = (end("note", from), end("note", to));
            let says = Some(json!({"weight": weight}));
            self.link(Layer::Neural, "SYNAPSE", from, to, says);
        }
        Ok(())
    }

    async fn skills(&mut self) -> Result<()> {
        let (store, project) = (self.store, Some(self.project.id));
        let (skills, _) = store
            .list_skills(project, None, self.asked.limit, 0)
            .await?;
        let members = each(skills.iter().map(|s| store.get_skill_members(s.id))).await?;
        for (skill, (notes, decisions)) in skills.iter().zip(members) {
            let says = json!({
                "status": format!("{:?}", skill.status).to_lowercase(),
                "energy": skill.energy,
                "cohesion": skill.cohesion,
            });
            self.node(Layer::Skills, "skill", skill.id, skill.name.clone(), says);
            let notes = notes.iter().map(|n| ("note", n.id));
            let decisions = decisions.iter().map(|d| ("decision", d.id));
            for (kind, member) in notes.chain(decisions) {
                let (from, to) = (end("skill", skill.id), end(kind, member));
                let says = Some(json!({"member_type": kind}));
                self.link(Layer::Skills, "HAS_MEMBER", from, to, says);
            }
        }
        Ok(())
    }

    async fn behavioral(&mut self) -> Result<()> {
        let (store, project, limit) = (self.store, Some(self.project.id), self.asked.limit);
        let (protocols, _) = store.list_protocols(project, None, limit, 0).await?;
        let states = each(protocols.iter().map(|p| store.get_protocol_states(p.id))).await?;
        let moves = protocols
            .iter()
            .map(|p| store.get_protocol_transitions(p.id));
        let moves = each(moves).await?;
        let mut left = limit;
        for (protocol, (states, moves)) in protocols.iter().zip(states.into_iter().zip(moves)) {
            if left == 0 {
                break;
            }
            let id = protocol.id;
            let says = json!({
                "category": protocol.protocol_category.to_string(),
                "description": protocol.description,
                "skill_id": protocol.skill_id,
                "relevance_vector": protocol.relevance_vector.as_ref().map(|v| json!({
                    "phase": v.phase,
                    "structure": v.structure,
                    "domain": v.domain,
                    "resource": v.resource,
                    "lifecycle": v.lifecycle,
                })),
            });
            self.node(
                Layer::Behavioral,
                "protocol",
                id,
                protocol.name.clone(),
                says,
            );
            left -= 1;
            for state in states.iter().take(left) {
                let says = json!({
                    "state_type": state.state_type.to_string(),
                    "action": state.action,
                });
                let (kind, name) = ("protocol_state", state.name.clone());
                self.node(Layer::Behavioral, kind, state.id, name, says);
                let (from, to) = (end("protocol", id), end(kind, state.id));
                self.link(Layer::Behavioral, "HAS_STATE", from, to, None);
            }
            left -= states.len().min(left);
            for to_the_next in moves {
                let says = json!({
                    "trigger": to_the_next.trigger,
                    "guard": to_the_next.guard,
                    "guard_expr": to_the_next.guard_expr,
                });
                let [from, to] = [to_the_next.from_state, to_the_next.to_state]
                    .map(|state| end("protocol_state", state));
                self.link(Layer::Behavioral, "TRANSITION", from, to, Some(says));
            }
            if let Some(skill) = protocol.skill_id {
                let (from, to) = (end("protocol", id), end("skill", skill));
                self.link(Layer::Behavioral, "BELONGS_TO_SKILL", from, to, None);
            }
        }
        Ok(())
    }

    async fn pm(&mut self) -> Result<()> {
        const KINDS: [&str; 6] = ["plan", "milestone", "release", "task", "step", "commit"];
        let limit = self.asked.limit;
        let (nodes, edges) = self.store.get_pm_graph_data(self.project.id, limit).await?;
        let of = |kind| nodes.iter().filter(move |n| n.node_type == kind);
        let there_are = KINDS.map(|kind| of(kind).count());
        for (kind, share) in KINDS.into_iter().zip(shares(limit, there_are)) {
            for node in of(kind).take(share) {
                let (says, at) = told(node);
                self.dated(Layer::Pm, kind, &node.id, node.label.clone(), says, at);
            }
        }
        for edge in edges {
            // All are between two of these, but for the files that a commit touched.
            let to = match edge.rel_type.as_str() {
                "TOUCHES" => Layer::Code,
                _ => Layer::Pm,
            };
            let (from, to) = ((Some(Layer::Pm), edge.source), (Some(to), edge.target));
            self.link(Layer::Pm, &edge.rel_type, from, to, edge.attributes);
        }
        Ok(())
    }

    async fn chat(&mut self) -> Result<()> {
        let store = self.store;
        let shown = store.get_chat_graph_data(self.project.id, CONVERSATIONS);
        let (mut sessions, discussed) = shown.await?;
        // An agent that works now is shown, even when it discussed nothing yet: it is somewhere on the graph.
        for live in &self.asked.live {
            if sessions.iter().any(|s| s.id == live.to_string()) {
                continue;
            }
            let Some(session) = store.get_chat_session(*live).await? else {
                continue;
            };
            if session.project_slug.as_deref() != Some(self.project.slug.as_str()) {
                continue;
            }
            let origin = session.spawned_by.as_deref();
            let origin = origin.and_then(|by| serde_json::from_str::<Value>(by).ok());
            let parent = origin.and_then(|by| by["parent_session_id"].as_str().map(str::to_string));
            sessions.push(ChatGraphSession {
                id: live.to_string(),
                title: session.title.unwrap_or_else(|| "Untitled".to_string()),
                model: Some(session.model),
                message_count: session.message_count,
                total_cost_usd: session.total_cost_usd.unwrap_or(0.0),
                created_at: session.created_at.to_rfc3339(),
                parent_session_id: parent,
            });
        }
        for session in sessions {
            let says = json!({
                "model": session.model,
                "message_count": session.message_count,
                "total_cost_usd": session.total_cost_usd,
                "created_at": session.created_at,
                "parent_session_id": session.parent_session_id,
                "sub_conversation": session.parent_session_id.is_some(),
            });
            let (kind, at) = ("chat_session", date(&session.created_at));
            if let Some(parent) = session.parent_session_id {
                // Drawn when both are there.
                let (from, to) = ((None, session.id.clone()), (None, parent));
                let says = Some(json!({"origin": "sub_conversation"}));
                self.link(Layer::Chat, "SPAWNED_BY", from, to, says);
            }
            self.dated(Layer::Chat, kind, session.id, session.title, says, at);
        }
        for said in discussed {
            let to = end(&said.entity_type, said.entity_id);
            let says = json!({
                "mention_count": said.mention_count,
                "entity_type": said.entity_type,
            });
            let from = end("chat_session", said.session_id);
            self.link(Layer::Chat, "DISCUSSED", from, to, Some(says));
        }
        Ok(())
    }
}

/// The reads that each node of a layer has, some at once, in their order.
pub(crate) fn each<T, F>(reads: impl Iterator<Item = F>) -> impl Future<Output = Result<Vec<T>>>
where
    F: Future<Output = Result<T>>,
{
    let reads: Vec<F> = reads.collect();
    async { stream::iter(reads).buffered(AT_ONCE).try_collect().await }
}

/// What a node of the work says, with its status as the API spells it (the stores keep `InProgress` of a task), and
/// when it was made.
fn told(node: &PmGraphNode) -> (Value, Option<DateTime<Utc>>) {
    let mut says = node.attributes.clone();
    if let Some(status) = says["status"].as_str().map(pascal_to_snake_case) {
        says["status"] = status.into();
    }
    let at = says["created_at"].as_str().and_then(date);
    (says, at)
}

fn date(said: &str) -> Option<DateTime<Utc>> {
    let read = DateTime::parse_from_rfc3339(said).ok()?;
    Some(read.with_timezone(&Utc))
}

/// A label: the first forty characters.
fn cut(text: &str) -> String {
    match text.char_indices().nth(40) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text.to_string(),
    }
}

/// How many of each kind are shown, when there is no room for all: the same of each, and what one leaves goes to the
/// others.
fn shares<const N: usize>(limit: usize, there_are: [usize; N]) -> [usize; N] {
    let mut shares = [0; N];
    let mut left = limit;
    loop {
        let waiting = (0..N).filter(|i| shares[*i] < there_are[*i]).count();
        if waiting == 0 || left == 0 {
            return shares;
        }
        let each = left.div_ceil(waiting);
        for (share, there_are) in shares.iter_mut().zip(there_are) {
            let more = each.min(there_are - *share).min(left);
            *share += more;
            left -= more;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_kind_has_its_share() {
        for (limit, there_are, shares_are) in [
            (10, [3, 2, 1], [3, 2, 1]),
            (6, [100, 100, 100], [2, 2, 2]),
            (6, [100, 1, 0], [5, 1, 0]),
            (4, [100, 1, 100], [2, 1, 1]),
            (2, [5, 5, 5], [1, 1, 0]),
            (0, [5, 5, 5], [0, 0, 0]),
        ] {
            let mut found = shares(limit, there_are);
            found.sort_unstable();
            let mut expected = shares_are;
            expected.sort_unstable();
            assert_eq!(found, expected, "{limit} of {there_are:?}");
        }
    }

    #[test]
    fn a_layer_is_read_by_its_name() {
        for layer in Layer::ALL {
            assert_eq!(json!(layer), layer.name());
        }
    }
}
