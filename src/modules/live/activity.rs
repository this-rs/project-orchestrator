//! What happens, as a journal: `GET /ws/activity`.
//!
//! Every event has a number, a kind, a title, a state and its project ([`ActivityEvent`]). The executions and the
//! conversations tell theirs without a project: it is found from what they name, so that the screen of one project shows its
//! own.
//!
//! - `{kind: "ready", seq, replayed}` comes first: where the journal is, and how many events come again.
//! - `{kind: "activity", event}`.
//! - `{kind: "lag_dropped", skipped}`: there is a hole, and the client reads again what runs now (`/api/activity/snapshot`).
//!
//! A client that comes back gives the last number that it saw (`last_seq`), and what it missed comes again out of the last
//! thousand events. A number that this journal has not reached is of a server that was started again since: the journal is
//! told from its beginning, after a hole whose size nobody knows (0).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Query, State};
use axum::response::Response;
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast::{self, error::RecvError};
use tokio::time::Instant;
use uuid::Uuid;

use super::line::{frame, Opening};
use super::Source;
use crate::api::handlers::AppError;
use crate::events::{ActivityCategory, ActivityEvent};
use crate::modules::code::Server;
use crate::modules::{in_a_project, workspace, Result};
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::neo4j::GraphStore;
use crate::notes::coactivation::session_project_id;

/// How long the project of an execution or of a conversation is known without being read again: it can be moved.
const FRESH: Duration = Duration::from_secs(10);

#[derive(Deserialize)]
pub(super) struct Asked {
    /// Of one project, or of those of a workspace. An event whose project is not known is of none.
    project_id: Option<Uuid>,
    workspace_slug: Option<String>,
    /// Kinds, separated by commas: `plan_run`, `protocol_run`, `chat_session`, `entity`, `system`.
    entity_types: Option<String>,
    /// States, separated by commas. An event that says none is always kept.
    statuses: Option<String>,
    last_seq: Option<u64>,
}

pub(super) async fn open(
    opening: Opening,
    State(state): Server,
    Query(asked): Query<Asked>,
) -> Result<Response> {
    let store = state.orchestrator.neo4j_arc();
    let kinds = asked.entity_types.as_deref().map(kinds).transpose()?;
    let projects = match (asked.project_id, asked.workspace_slug.as_deref()) {
        (Some(id), _) => {
            in_a_project(store.as_ref(), Some(id)).await?;
            Some(HashSet::from([id]))
        }
        (None, Some(slug)) => {
            let workspace = workspace(store.as_ref(), slug).await?;
            let projects = store.list_workspace_projects(workspace.id).await?;
            Some(projects.into_iter().map(|project| project.id).collect())
        }
        (None, None) => None,
    };
    let journal = state.event_bus.activity();
    // Before what comes again is read: an event that is told meanwhile comes twice, and is said once.
    let coming = journal.subscribe();
    let reached = journal.latest_seq();
    let seen = asked.last_seq.unwrap_or(0);
    let (seen, started_again) = match seen > reached {
        true => (0, true),
        false => (seen, false),
    };
    let missed = journal.lost_before(seen);
    let again: VecDeque<_> = journal.replay_since(seen).into();
    let mut first = VecDeque::from([Frame::Ready {
        seq: reached,
        replayed: again.len(),
    }]);
    if missed > 0 || started_again {
        let skipped = if started_again { 0 } else { missed };
        first.push_back(Frame::LagDropped { skipped });
    }
    let journal = Journal {
        kinds,
        statuses: asked.statuses.as_deref().map(names),
        projects,
        first,
        again,
        coming,
        seen,
        owners: Owners::of(store),
    };
    Ok(opening.opens(None, |line| line.tells(journal)))
}

fn names(list: &str) -> HashSet<String> {
    let names = list.split(',').map(|name| name.trim().to_lowercase());
    names.filter(|name| !name.is_empty()).collect()
}

fn kinds(list: &str) -> Result<HashSet<ActivityCategory>> {
    let unknown = |name: &str| {
        AppError::BadRequest(format!(
            "unknown entity type `{name}` (expected one of: plan_run, protocol_run, chat_session, entity, system)"
        ))
    };
    let read = |name: String| ActivityCategory::parse(&name).ok_or_else(|| unknown(&name));
    names(list).into_iter().map(read).collect()
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Frame {
    Ready { seq: u64, replayed: usize },
    Activity { event: ActivityEvent },
    LagDropped { skipped: u64 },
}

struct Journal {
    kinds: Option<HashSet<ActivityCategory>>,
    statuses: Option<HashSet<String>>,
    projects: Option<HashSet<Uuid>>,
    /// Said before anything else.
    first: VecDeque<Frame>,
    /// What comes again, then what comes.
    again: VecDeque<ActivityEvent>,
    coming: broadcast::Receiver<ActivityEvent>,
    seen: u64,
    owners: Owners,
}

impl Journal {
    /// The event, with its project, when the client asked for it.
    async fn wanted(&mut self, mut event: ActivityEvent) -> Option<ActivityEvent> {
        let state = event.status.as_ref().map(|state| state.to_lowercase());
        let kinds = self.kinds.as_ref();
        let states = self.statuses.as_ref().zip(state);
        if kinds.is_some_and(|kinds| !kinds.contains(&event.category))
            || states.is_some_and(|(states, state)| !states.contains(&state))
        {
            return None;
        }
        let project = self.owners.project_of(&event).await;
        let among = |projects: &HashSet<Uuid>| project.is_some_and(|it| projects.contains(&it));
        if !self.projects.as_ref().is_none_or(among) {
            return None;
        }
        if event.project_id.is_none() {
            event.project_id = project.map(|id| id.to_string());
        }
        Some(event)
    }
}

impl Source for Journal {
    async fn next(&mut self) -> Option<String> {
        if let Some(first) = self.first.pop_front() {
            return Some(frame(&first));
        }
        loop {
            let event = match self.again.pop_front() {
                Some(event) => event,
                None => match self.coming.recv().await {
                    Ok(event) => event,
                    Err(RecvError::Lagged(skipped)) => {
                        return Some(frame(&Frame::LagDropped { skipped }));
                    }
                    Err(RecvError::Closed) => return None,
                },
            };
            if event.seq <= self.seen {
                continue;
            }
            self.seen = event.seq;
            if let Some(event) = self.wanted(event).await {
                return Some(frame(&Frame::Activity { event }));
            }
        }
    }
}

/// Whose the executions and the conversations are, read when an event names one.
struct Owners {
    store: Arc<dyn GraphStore>,
    known: HashMap<String, (Instant, Uuid)>,
}

impl Owners {
    fn of(store: Arc<dyn GraphStore>) -> Self {
        let known = HashMap::new();
        Self { store, known }
    }

    /// The project of an event, when one can tell. What is not known is asked again with the next event: an execution tells
    /// that it starts before it is kept.
    async fn project_of(&mut self, event: &ActivityEvent) -> Option<Uuid> {
        if let Some(said) = &event.project_id {
            return said.parse().ok();
        }
        self.known.retain(|_, (read, _)| read.elapsed() < FRESH);
        if let Some((_, project)) = self.known.get(&event.entity_id) {
            return Some(*project);
        }
        let id = event.entity_id.parse().ok()?;
        let read = self.read(event.category, id).await;
        let unread = |why| tracing::warn!(%id, %why, "whose this event is could not be read");
        let project = read.map_err(unread).ok()??;
        let read = (Instant::now(), project);
        self.known.insert(event.entity_id.clone(), read);
        Some(project)
    }

    async fn read(&self, kind: ActivityCategory, id: Uuid) -> anyhow::Result<Option<Uuid>> {
        let store = self.store.as_ref();
        Ok(match kind {
            ActivityCategory::PlanRun => store.get_plan_run(id).await?.and_then(|it| it.project_id),
            ActivityCategory::ProtocolRun => {
                let run = store.get_protocol_run(id).await?;
                run.and_then(|it| it.project_id)
            }
            ActivityCategory::ChatSession => session_project_id(store, id).await,
            ActivityCategory::Entity | ActivityCategory::System => None,
        })
    }
}
