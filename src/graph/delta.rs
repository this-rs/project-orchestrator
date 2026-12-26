//! What changed of a graph since an answer, so that a screen does not load it whole again.
//!
//! An answer carries a cursor. Sent back, it gets what changed since: the nodes and the edges that are new, or that say
//! something else, and those that are gone. The server remembers what it answered for that: of each node and edge, a
//! mark of what it said, since when, and until when.
//!
//! It remembers in its memory, and for [`KEPT`]. A cursor that it does not know (it started again, or it is a date that
//! somebody chose) is answered with what the dates of the nodes tell, and says that what is gone is not known: who
//! follows a graph then loads it again.

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::{Mutex, PoisonError};

use chrono::{DateTime, SecondsFormat, SubsecRound, TimeDelta, Utc};
use serde::Serialize;

use super::drawing::{Edge, Node};

/// How long a cursor is known. A screen loads its graph whole again every ten minutes.
const KEPT: TimeDelta = TimeDelta::minutes(15);
/// The nodes and the edges that are remembered, of all the graphs: some hundred megabytes. Beyond, the graph that was
/// asked for the longest ago is forgotten.
const MOST: usize = 600_000;

/// What is asked of the changes of a graph.
#[derive(Debug, Clone, Copy, Default)]
pub struct Since {
    pub cursor: Option<DateTime<Utc>>,
    /// What is gone as well.
    pub deleted: bool,
}

/// What an answer says of the changes, when it was asked for them.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Changes {
    /// The cursor to send back.
    pub synced_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub since: Option<String>,
    /// The nodes that carry no date: sent, for an unknown cursor, without knowing whether they changed.
    pub untracked_nodes: usize,
    #[serde(flatten)]
    pub gone: Option<Gone>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Gone {
    /// `false`: what is gone since this cursor is not known.
    #[serde(rename = "deletions_tracked")]
    pub known: bool,
    #[serde(rename = "deleted_nodes")]
    pub nodes: Vec<GoneNode>,
    #[serde(rename = "deleted_edges")]
    pub edges: Vec<GoneEdge>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct GoneNode {
    pub id: String,
    pub deleted: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct GoneEdge {
    pub source: String,
    pub target: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub deleted: bool,
}

/// A cursor as it is sent.
pub fn told(cursor: DateTime<Utc>) -> String {
    cursor.to_rfc3339_opts(SecondsFormat::Micros, true)
}

/// What was answered of every graph.
#[derive(Default)]
pub struct Answered(Mutex<HashMap<String, Memory>>);

impl Answered {
    /// Leaves in `nodes` and `edges` what changed since the cursor that is asked, and remembers them all. `graph` says
    /// which one it is, and its shape: two answers are compared when they were asked the same way. `begun` is from
    /// before it was read.
    ///
    /// The cursor of this answer, and what it says of the changes.
    pub fn since(
        &self,
        graph: &str,
        asked: Since,
        begun: DateTime<Utc>,
        nodes: &mut Vec<Node>,
        edges: &mut Vec<Edge>,
    ) -> (DateTime<Utc>, Changes) {
        // As it is printed: it comes back the same.
        let begun = begun.trunc_subsecs(6);
        let (says, link) = (marks(nodes), marks(edges));
        let mut all = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let memory = all.entry(graph.to_string()).or_default();
        let cursor = memory.remember(
            begun,
            nodes.iter().map(|node| node.id.clone()).zip(says),
            edges.iter().map(key).zip(link),
        );
        let mut changes = Changes {
            synced_at: told(cursor),
            since: asked.cursor.map(told),
            ..Default::default()
        };
        let known = asked.cursor.filter(|since| memory.cursors.contains(since));
        if let Some(since) = known {
            nodes.retain(|node| memory.nodes[&node.id].since > since);
            edges.retain(|edge| memory.edges[&key(edge)].since > since);
        } else if let Some(since) = asked.cursor {
            changes.untracked_nodes = nodes.iter().filter(|node| node.at.is_none()).count();
            nodes.retain(|node| node.at.is_none_or(|at| at > since));
            let sent: HashSet<&str> = nodes.iter().map(|n| n.id.as_str()).collect();
            edges.retain(|e| sent.contains(e.source.as_str()) || sent.contains(e.target.as_str()));
        }
        changes.gone = asked.deleted.then(|| match (asked.cursor, known) {
            (Some(_), None) => Gone::default(),
            (_, since) => memory.gone(since),
        });
        forget(&mut all, cursor);
        (cursor, changes)
    }
}

/// The graphs that nobody follows any more, then those that were asked for the longest ago while there are too many.
fn forget(all: &mut HashMap<String, Memory>, now: DateTime<Utc>) {
    all.retain(|_, memory| memory.last().is_some_and(|last| now - last <= KEPT));
    let mut held: usize = all.values().map(Memory::size).sum();
    while held > MOST && all.len() > 1 {
        let oldest = all.iter().min_by_key(|(_, memory)| memory.last());
        let Some(oldest) = oldest.map(|(graph, _)| graph.clone()) else {
            break;
        };
        held -= all.remove(&oldest).map_or(0, |memory| memory.size());
    }
}

/// What was answered of one graph.
#[derive(Default)]
struct Memory {
    /// Those of its answers, the oldest first.
    cursors: VecDeque<DateTime<Utc>>,
    nodes: HashMap<String, Seen>,
    edges: HashMap<GoneEdge, Seen>,
}

/// A node or an edge, as it was answered.
struct Seen {
    /// A mark of what it says.
    says: u64,
    /// The first answer that said it so.
    since: DateTime<Utc>,
    /// The last one that had it.
    last: DateTime<Utc>,
}

fn key(edge: &Edge) -> GoneEdge {
    GoneEdge {
        source: edge.source.clone(),
        target: edge.target.clone(),
        kind: edge.kind.clone(),
        deleted: true,
    }
}

fn marks<T: Serialize>(all: &[T]) -> Vec<u64> {
    let mark = |said: &T| {
        let mut hasher = DefaultHasher::new();
        let said = serde_json::to_string(said).unwrap_or_default();
        said.hash(&mut hasher);
        hasher.finish()
    };
    all.iter().map(mark).collect()
}

/// Those of an answer, `before` being the one before it. Those that no known answer had are forgotten.
fn see<K: Hash + Eq>(
    seen: &mut HashMap<K, Seen>,
    now: impl Iterator<Item = (K, u64)>,
    before: Option<DateTime<Utc>>,
    cursors: &VecDeque<DateTime<Utc>>,
) {
    let (oldest, cursor) = (cursors[0], cursors[cursors.len() - 1]);
    for (key, says) in now {
        let new = Seen {
            says,
            since: cursor,
            last: cursor,
        };
        let known = seen.entry(key).or_insert(new);
        // It says something else, or it was gone.
        if known.last != cursor && (known.says != says || Some(known.last) != before) {
            (known.says, known.since) = (says, cursor);
        }
        known.last = cursor;
    }
    seen.retain(|_, seen| seen.last >= oldest);
}

impl Memory {
    fn last(&self) -> Option<DateTime<Utc>> {
        self.cursors.back().copied()
    }

    fn size(&self) -> usize {
        self.nodes.len() + self.edges.len()
    }

    /// The cursor of this answer: later than those before it, whatever the time that each took to be read.
    fn remember(
        &mut self,
        begun: DateTime<Utc>,
        nodes: impl Iterator<Item = (String, u64)>,
        edges: impl Iterator<Item = (GoneEdge, u64)>,
    ) -> DateTime<Utc> {
        let before = self.last();
        let after = |last: DateTime<Utc>| last + TimeDelta::microseconds(1);
        let cursor = before.map_or(begun, |last| begun.max(after(last)));
        self.cursors.retain(|known| cursor - known <= KEPT);
        self.cursors.push_back(cursor);
        see(&mut self.nodes, nodes, before, &self.cursors);
        see(&mut self.edges, edges, before, &self.cursors);
        cursor
    }

    /// What is not there any more, that an answer had since this one. Nothing is gone since the first.
    fn gone(&self, since: Option<DateTime<Utc>>) -> Gone {
        let now = self.last();
        let went = |seen: &Seen| Some(seen.last) != now && since.is_some_and(|s| s <= seen.last);
        let nodes = self.nodes.iter().filter(|(_, seen)| went(seen));
        let edges = self.edges.iter().filter(|(_, seen)| went(seen));
        let node = |id: &String| GoneNode {
            id: id.clone(),
            deleted: true,
        };
        let mut gone = Gone {
            known: true,
            nodes: nodes.map(|(id, _)| node(id)).collect(),
            edges: edges.map(|(edge, _)| edge.clone()).collect(),
        };
        gone.nodes.sort();
        gone.edges.sort();
        gone
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::drawing::Layer;
    use serde_json::json;

    fn node(id: &str, says: &str, at: Option<DateTime<Utc>>) -> Node {
        Node {
            id: id.into(),
            kind: "note".into(),
            label: says.into(),
            layer: Layer::Knowledge,
            attributes: json!({}),
            at,
        }
    }

    fn edge(source: &str, target: &str) -> Edge {
        Edge {
            source: source.into(),
            target: target.into(),
            kind: "SYNAPSE".into(),
            layer: Layer::Neural,
            attributes: None,
        }
    }

    /// What is sent, and what is said to be gone.
    fn ask(
        answered: &Answered,
        cursor: Option<DateTime<Utc>>,
        begun: DateTime<Utc>,
        nodes: &[Node],
        edges: &[Edge],
    ) -> (DateTime<Utc>, [Vec<String>; 2], Changes) {
        let (mut nodes, mut edges) = (nodes.to_vec(), edges.to_vec());
        let asked = Since {
            cursor,
            deleted: true,
        };
        let (cursor, changes) = answered.since("g", asked, begun, &mut nodes, &mut edges);
        let nodes = nodes.into_iter().map(|n| n.id).collect();
        let edges = edges.into_iter().map(|e| e.source + &e.target).collect();
        (cursor, [nodes, edges], changes)
    }

    fn gone(changes: &Changes) -> (bool, Vec<String>, Vec<String>) {
        let gone = changes.gone.as_ref().unwrap();
        let nodes = gone.nodes.iter().map(|n| n.id.clone()).collect();
        let edges = gone.edges.iter().map(|e| e.source.clone() + &e.target);
        (gone.known, nodes, edges.collect())
    }

    fn words(said: &[&str]) -> Vec<String> {
        said.iter().map(|w| w.to_string()).collect()
    }

    #[test]
    fn an_answer_says_what_changed_since_each_one_before_it() {
        let answered = Answered::default();
        let now = Utc::now().trunc_subsecs(6);
        let [a, b, c] = ["a", "b", "c"].map(|id| node(id, "one", None));
        let [ab, bc] = [edge("a", "b"), edge("b", "c")];
        let all = [a.clone(), b.clone(), c.clone()];
        let (first, sent, changes) = ask(&answered, None, now, &all, std::slice::from_ref(&ab));
        assert_eq!(sent, [words(&["a", "b", "c"]), words(&["ab"])]);
        assert_eq!(gone(&changes), (true, vec![], vec![]));

        // Nothing changed. Then: one says something else, one goes with its edge, and an edge comes between two
        // that did not move.
        let (second, sent, changes) =
            ask(&answered, Some(first), now, &all, std::slice::from_ref(&ab));
        assert_eq!((sent, second > first), ([vec![], vec![]], true));
        assert_eq!(gone(&changes), (true, vec![], vec![]));
        let changed = [b.clone(), node("c", "two", None)];
        let said = |sent, changes| {
            assert_eq!(sent, [words(&["c"]), words(&["bc"])]);
            assert_eq!(gone(changes), (true, words(&["a"]), words(&["ab"])));
        };
        let (third, sent, changes) = ask(
            &answered,
            Some(second),
            now,
            &changed,
            std::slice::from_ref(&bc),
        );
        said(sent, &changes);
        // One who is late hears the same, and it is not told again to who heard it.
        let late = ask(
            &answered,
            Some(first),
            now,
            &changed,
            std::slice::from_ref(&bc),
        );
        said(late.1, &late.2);
        let (_, sent, changes) = ask(
            &answered,
            Some(third),
            now,
            &changed,
            std::slice::from_ref(&bc),
        );
        assert_eq!(sent, [vec![], Vec::<String>::new()]);
        assert_eq!(gone(&changes), (true, vec![], vec![]));

        // It says something else, then goes: gone. It comes back as it was: sent.
        let (fourth, ..) = ask(&answered, Some(third), now, std::slice::from_ref(&b), &[]);
        let (_, _, changes) = ask(&answered, Some(second), now, std::slice::from_ref(&b), &[]);
        assert_eq!(gone(&changes).1, words(&["a", "c"]));
        let (_, sent, _) = ask(&answered, Some(fourth), now, &[b, c], &[]);
        assert_eq!(sent[0], words(&["c"]));
    }

    #[test]
    fn a_cursor_that_is_not_known_is_answered_by_the_dates() {
        let answered = Answered::default();
        let now = Utc::now().trunc_subsecs(6);
        let hour = TimeDelta::hours(1);
        let all = [
            node("old", "", Some(now - hour * 2)),
            node("new", "", Some(now)),
            node("undated", "", None),
        ];
        let edges = [edge("old", "new"), edge("old", "old")];
        let (first, ..) = ask(&answered, None, now, &all, &edges);
        let (_, sent, changes) = ask(&answered, Some(now - hour), now, &all, &edges);
        assert_eq!(sent, [words(&["new", "undated"]), words(&["oldnew"])]);
        assert_eq!(gone(&changes), (false, vec![], vec![]));
        assert_eq!(changes.untracked_nodes, 1);

        // Nobody asked for a while: it is forgotten.
        let later = now + KEPT + hour;
        let (_, sent, changes) = ask(&answered, Some(first), later, &all, &edges);
        assert_eq!(
            (sent[0].clone(), gone(&changes).0),
            (words(&["undated"]), false)
        );
        let held = answered.0.lock().unwrap();
        assert_eq!((held.len(), held["g"].cursors.len()), (1, 1));
    }

    #[test]
    fn the_graphs_that_were_asked_for_the_longest_ago_are_forgotten_first() {
        let now = Utc::now().trunc_subsecs(6);
        let of = |size: usize, ago: i64| Memory {
            cursors: [now - TimeDelta::seconds(ago)].into(),
            nodes: (0..size)
                .map(|n| {
                    let (since, last) = (now, now);
                    (
                        n.to_string(),
                        Seen {
                            says: 0,
                            since,
                            last,
                        },
                    )
                })
                .collect(),
            edges: HashMap::new(),
        };
        let mut all = HashMap::from([
            ("lately".to_string(), of(MOST - 2, 1)),
            ("before".to_string(), of(2, 2)),
            ("long ago".to_string(), of(1, 3)),
            ("too long ago".to_string(), of(1, KEPT.num_seconds() + 1)),
        ]);
        forget(&mut all, now);
        let mut kept: Vec<_> = all.into_keys().collect();
        kept.sort();
        assert_eq!(kept, ["before", "lately"]);
    }
}
