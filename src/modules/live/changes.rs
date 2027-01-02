//! What changes: `GET /ws/events`.
//!
//! - Each write that the API tells of, as it was told ([`CrudEvent`]).
//! - What moves in the graph, by groups (`{kind: "graph_batch", events, count}`): ten of them, or what came in a tenth of a
//!   second. The reading of a repository moves thousands of nodes.
//! - What the conversations named in `sessions` say, at once (`{kind: "chat", session_id, event}`): a screen that follows
//!   twenty agents needs one socket, and one ticket.
//! - That it was too slow to be told every write (`{kind: "missed", count}`): what it shows is to be read again.

use std::collections::HashSet;
use std::hash::Hash;
use std::time::Duration;

use axum::extract::{Query, State};
use axum::response::Response;
use futures::StreamExt;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::json;
use this_app::convergence::Sequence;
use tokio::sync::broadcast::{self, error::RecvError};
use tokio::time::{sleep_until, Instant};

use super::line::{frame, Opening};
use super::{listen, Source, Talks};
use crate::api::handlers::AppError;
use crate::chat::event_stream::Said;
use crate::chat::types::ChatEvent;
use crate::events::{CrudEvent, EntityType, GraphEvent, GraphLayer};
use crate::modules::code::Server;
use crate::modules::Result;

/// So many conversations on one socket.
const TALKS: usize = 64;
const CHECKPOINT: Duration = Duration::from_secs(15);

/// So many moves of the graph in one frame, and how long the first of them waits for the others.
const GROUP: usize = 10;
const WAITS: Duration = Duration::from_millis(100);

#[derive(Deserialize)]
pub(super) struct Asked {
    /// Version 1 numbers only writes and loss notices, after subscription filters.
    continuity: Option<u8>,
    /// Kinds of entities and layers of the graph, separated by commas: all of them when they are not said.
    entity_types: Option<String>,
    layers: Option<String>,
    project_id: Option<String>,
    /// Conversations, separated by commas.
    sessions: Option<String>,
}

pub(super) async fn open(
    opening: Opening,
    State(state): Server,
    Query(asked): Query<Asked>,
) -> Result<Response> {
    let entities = asked.entity_types.as_deref();
    let entities = entities.map(|list| kinds("entity type", list));
    let layers = asked.layers.as_deref().map(|list| kinds("layer", list));
    let sessions: HashSet<String> = names(asked.sessions.as_deref().unwrap_or_default()).collect();
    // Refused, not cut: a screen that follows half of its agents without knowing it looks broken.
    if sessions.len() > TALKS {
        let many = sessions.len();
        let why = format!("{many} sessions asked for on one socket, and {TALKS} at most");
        return Err(AppError::BadRequest(why));
    }
    // Before the socket is open, so that nothing is missed of what happens meanwhile.
    let numbered = asked.continuity == Some(1);
    let mut changes = Changes {
        sequence: numbered.then(Sequence::default),
        checkpoint: numbered.then(|| Instant::now() + CHECKPOINT),
        entities: entities.transpose()?,
        layers: layers.transpose()?,
        project: asked.project_id,
        writes: state.event_bus.subscribe(),
        moves: state.event_bus.subscribe_graph(),
        talks: Talks::new(),
        group: Vec::new(),
        until: None,
    };
    for id in sessions {
        listen(&state, &mut changes.talks, id).await;
    }
    let features = numbered.then(|| vec!["continuity_v1"]);
    Ok(opening.opens(features, |line| line.tells(changes)))
}

fn names(list: &str) -> impl Iterator<Item = String> + '_ {
    let names = list.split(',').map(|name| name.trim().to_lowercase());
    names.filter(|name| !name.is_empty())
}

/// Those that a list names. One that does not exist is refused: nothing would ever come, and nothing would say why.
fn kinds<T: DeserializeOwned + Eq + Hash>(what: &str, list: &str) -> Result<HashSet<T>> {
    let unknown = |name: &str| AppError::BadRequest(format!("Unknown {what}: '{name}'"));
    let read = |name: String| serde_json::from_value(json!(name)).map_err(|_| unknown(&name));
    names(list).map(read).collect()
}

struct Changes {
    sequence: Option<Sequence>,
    checkpoint: Option<Instant>,
    entities: Option<HashSet<EntityType>>,
    layers: Option<HashSet<GraphLayer>>,
    project: Option<String>,
    writes: broadcast::Receiver<CrudEvent>,
    moves: broadcast::Receiver<GraphEvent>,
    talks: Talks,
    /// Moves that were not said yet, and until when they wait for others.
    group: Vec<GraphEvent>,
    until: Option<Instant>,
}

impl Changes {
    fn change(&mut self, event: &impl Serialize) -> Option<String> {
        match &mut self.sequence {
            Some(seq) => Some(frame(&seq.issue(event)?)),
            None => Some(frame(event)),
        }
    }

    /// A write that says no project is of all of them.
    fn wants(&self, write: &CrudEvent) -> bool {
        let project = write.project_id.as_ref();
        let kinds = self.entities.as_ref();
        kinds.is_none_or(|kinds| kinds.contains(&write.entity_type))
            && (project.is_none() || self.project.is_none() || project == self.project.as_ref())
    }

    fn wants_move(&self, moved: &GraphEvent) -> bool {
        let layers = self.layers.as_ref();
        layers.is_none_or(|layers| layers.contains(&moved.layer))
            && [None, Some(&moved.project_id)].contains(&self.project.as_ref())
    }

    fn grouped(&mut self) -> String {
        self.until = None;
        let events = std::mem::take(&mut self.group);
        frame(&json!({"kind": "graph_batch", "count": events.len(), "events": events}))
    }
}

/// What a conversation says, on a socket that follows several.
pub fn said_by(id: &str, event: &ChatEvent) -> String {
    frame(&json!({"kind": "chat", "session_id": id, "event": event}))
}

async fn due(until: Option<Instant>) {
    match until {
        Some(until) => sleep_until(until).await,
        None => std::future::pending().await,
    }
}

impl Source for Changes {
    async fn next(&mut self) -> Option<String> {
        loop {
            tokio::select! {
                write = self.writes.recv() => match write {
                    Ok(write) if self.wants(&write) => return self.change(&write),
                    Err(RecvError::Lagged(missed)) => {
                        tracing::warn!(missed, "a client of /ws/events is too slow");
                        return self.change(&json!({"kind": "missed", "count": missed}));
                    }
                    Err(RecvError::Closed) => return None,
                    Ok(_) => {}
                },
                moved = self.moves.recv() => match moved {
                    Ok(moved) if self.wants_move(&moved) => {
                        self.group.push(moved);
                        self.until.get_or_insert_with(|| Instant::now() + WAITS);
                        if self.group.len() == GROUP {
                            return Some(self.grouped());
                        }
                    }
                    Err(RecvError::Lagged(missed)) => {
                        tracing::warn!(missed, "a client of /ws/events is too slow for the graph");
                    }
                    Err(RecvError::Closed) => return None,
                    Ok(_) => {}
                },
                () = due(self.checkpoint) => {
                    self.checkpoint = Some(Instant::now() + CHECKPOINT);
                    let seq = self.sequence.as_ref()?;
                    return Some(frame(&seq.checkpoint(json!({"kind":"checkpoint"}))));
                }
                () = due(self.until) => return Some(self.grouped()),
                Some((id, said)) = self.talks.next(), if !self.talks.is_empty() => match said {
                    Said::Event(event) => return Some(said_by(&id, &event)),
                    Said::Missed(missed) => {
                        tracing::warn!(%id, missed, "a client of /ws/events is too slow for a conversation");
                    }
                    Said::Stopped => {}
                },
            }
        }
    }
}
