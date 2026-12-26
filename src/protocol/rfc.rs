//! The life of an RFC: a protocol that a project has once, and that each of its RFCs goes through in a run of its own.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use anyhow::{Context, Result};
use uuid::Uuid;

use crate::neo4j::GraphStore;
use crate::protocol::{
    Protocol, ProtocolRun, ProtocolState, ProtocolTransition, RunStatus, StateType,
};

/// What the protocol is called, in every project.
pub const LIFECYCLE: &str = "rfc-lifecycle";

/// How the run of an RFC says that it is one (`ProtocolRun::triggered_by`).
pub(crate) const OF_AN_RFC: &str = "rfc-";

/// An RFC begins in the first, and ends in one of the last three.
const STATES: [&str; 9] = [
    "draft",
    "proposed",
    "under_review",
    "accepted",
    "planning",
    "in_progress",
    "implemented",
    "rejected",
    "superseded",
];
const ENDS: [&str; 3] = ["implemented", "rejected", "superseded"];

/// From a state, to another, and what makes it go.
const WAYS: [(&str, &str, &str); 16] = [
    ("draft", "proposed", "propose"),
    ("draft", "superseded", "supersede"),
    ("proposed", "under_review", "submit_review"),
    ("proposed", "rejected", "reject"),
    ("proposed", "superseded", "supersede"),
    ("under_review", "accepted", "accept"),
    ("under_review", "draft", "revise"),
    ("under_review", "rejected", "reject"),
    ("under_review", "superseded", "supersede"),
    ("accepted", "planning", "start_planning"),
    ("accepted", "superseded", "supersede"),
    ("planning", "in_progress", "start_work"),
    ("planning", "superseded", "supersede"),
    ("in_progress", "implemented", "complete"),
    ("in_progress", "planning", "replan"),
    ("in_progress", "superseded", "supersede"),
];

/// Whether a run is that of an RFC.
pub fn is_its_run(run: &ProtocolRun) -> bool {
    run.triggered_by.starts_with(OF_AN_RFC)
}

/// The status of an RFC in a state of its life. A project can have a life of its own for its RFCs: some of its states
/// have other names for the same, and those that are not known go by theirs.
pub fn status_of(state: &str) -> String {
    let state = state.to_lowercase();
    let known = match state.as_str() {
        "in_review" | "review" => "proposed",
        "approved" => "accepted",
        "done" | "completed" => "implemented",
        "declined" => "rejected",
        _ => return state,
    };
    known.to_string()
}

/// The runs that are at work, the latest first, `most` at most. Those of the RFCs are left out: an RFC waits for
/// someone, for weeks sometimes, and is shown as what it is.
pub async fn at_work(
    store: &dyn GraphStore,
    project: Option<Uuid>,
    workspace: Option<&str>,
    most: usize,
) -> Result<Vec<ProtocolRun>> {
    let (mut found, mut seen) = (Vec::new(), 0);
    loop {
        let going = Some(RunStatus::Running);
        let page = store.list_all_protocol_runs(going, project, workspace, most, seen);
        let (page, total) = page.await?;
        seen += page.len();
        let last = page.is_empty() || seen >= total;
        found.extend(page.into_iter().filter(|run| !is_its_run(run)));
        if last || found.len() >= most {
            found.truncate(most);
            return Ok(found);
        }
    }
}

/// The life of the RFCs of a project: its own, or else that of every project.
pub async fn lifecycle(store: &dyn GraphStore, project: Uuid) -> Result<Option<Protocol>> {
    let its = store.get_protocol_by_name_and_project(LIFECYCLE, project);
    if let Some(its) = its.await? {
        return store.get_protocol(its).await;
    }
    let (of_all, _) = store.list_protocols(None, None, 1000, 0).await?;
    Ok(of_all.into_iter().find(|p| p.name == LIFECYCLE))
}

/// A life, whole: its states, and the ways from one to another.
#[derive(Debug, Clone)]
pub struct Life {
    protocol: Protocol,
    states: Vec<ProtocolState>,
    ways: Vec<ProtocolTransition>,
}

impl Life {
    /// The one that a project has when it did not write another.
    fn usual(project: Uuid) -> Result<Self> {
        let id = Uuid::new_v4();
        let states = STATES.map(|name| ProtocolState {
            state_type: match name {
                "draft" => StateType::Start,
                end if ENDS.contains(&end) => StateType::Terminal,
                _ => StateType::Intermediate,
            },
            ..ProtocolState::new(id, name)
        });
        let named = |name: &str| states.iter().find(|s| s.name == name).map(|s| s.id);
        let ways = WAYS.iter().map(|(from, to, trigger)| {
            let ends = named(from).zip(named(to));
            let (from, to) = ends.context("a way of the RFC lifecycle names no state")?;
            Ok(ProtocolTransition::new(id, from, to, *trigger))
        });
        let ways = ways.collect::<Result<_>>()?;
        let ends = states.iter().filter(|s| s.is_terminal());
        let protocol = Protocol {
            id,
            description: "RFC lifecycle FSM — auto-bootstrapped. 9 states, 16 transitions.".into(),
            terminal_states: ends.map(|s| s.id).collect(),
            ..Protocol::new(Some(project), LIFECYCLE, states[0].id)
        };
        Ok(Self {
            protocol,
            states: states.to_vec(),
            ways,
        })
    }

    async fn of(store: &dyn GraphStore, protocol: Protocol) -> Result<Self> {
        let states = store.get_protocol_states(protocol.id).await?;
        let ways = store.get_protocol_transitions(protocol.id).await?;
        Ok(Self {
            protocol,
            states,
            ways,
        })
    }

    /// The one that a run goes through. None: its protocol is gone.
    pub async fn of_a_run(store: &dyn GraphStore, run: &ProtocolRun) -> Result<Option<Self>> {
        match store.get_protocol(run.protocol_id).await? {
            Some(protocol) => Self::of(store, protocol).await.map(Some),
            None => Ok(None),
        }
    }

    /// The one that an RFC of a project would begin. Nothing is written.
    pub async fn to_come(store: &dyn GraphStore, project: Uuid) -> Result<Self> {
        match lifecycle(store, project).await? {
            Some(protocol) => Self::of(store, protocol).await,
            None => Self::usual(project),
        }
    }

    /// What can come after a state: what makes it go there, and what that is called.
    pub fn after(&self, state: Uuid) -> impl Iterator<Item = (&ProtocolTransition, String)> {
        let called = |id: Uuid| {
            let state = self.states.iter().find(|state| state.id == id);
            state.map_or_else(|| id.to_string(), |state| state.name.clone())
        };
        let from_there = self.ways.iter().filter(move |way| way.from_state == state);
        from_there.map(move |way| (way, called(way.to_state)))
    }

    /// The state where an RFC that stands somewhere would begin. None: it is over, and does not begin again unasked.
    pub fn would_begin(&self, stands: &str) -> Option<Uuid> {
        let is_there = |state: &&ProtocolState| status_of(&state.name) == stands;
        let there = self.states.iter().find(is_there);
        if there.is_some_and(|state| ends(&self.protocol, state)) {
            return None;
        }
        first(&self.protocol, &self.states, Some(stands)).map(|state| state.id)
    }
}

/// [`lifecycle`], which is made when there is none: a new project has no protocol to begin with.
pub async fn lifecycle_or_new(store: &dyn GraphStore, project: Uuid) -> Result<Protocol> {
    if let Some(there) = lifecycle(store, project).await? {
        return Ok(there);
    }
    let Life {
        protocol,
        states,
        ways,
    } = Life::usual(project)?;
    store.upsert_protocol(&protocol).await?;
    for state in &states {
        store.upsert_protocol_state(state).await?;
    }
    for way in &ways {
        store.upsert_protocol_transition(way).await?;
    }
    tracing::info!(%project, protocol = %protocol.id, "the RFC lifecycle of a project was made");
    Ok(protocol)
}

fn ends(life: &Protocol, state: &ProtocolState) -> bool {
    state.is_terminal() || life.terminal_states.contains(&state.id)
}

/// Where the life of an RFC begins: where it `stands` if that is a state of it that can be left, or at its entry.
fn first<'a>(
    life: &Protocol,
    states: &'a [ProtocolState],
    stands: Option<&str>,
) -> Option<&'a ProtocolState> {
    let there = states.iter().find(|state| {
        let status = status_of(&state.name);
        stands == Some(status.as_str()) && !ends(life, state)
    });
    there.or_else(|| states.iter().find(|state| state.id == life.entry_state))
}

/// Begins the life of an RFC, where it `stands` if that is a state of it that can be left. Those of the others go on
/// beside it (`ProtocolRun::is_exclusive`). `by` says what made it begin.
pub async fn begin(
    store: &dyn GraphStore,
    lifecycle: &Protocol,
    project: Uuid,
    stands: Option<&str>,
    by: &str,
) -> Result<ProtocolRun> {
    let states = store.get_protocol_states(lifecycle.id).await?;
    let first = first(lifecycle, &states, stands);
    let first = first.context("the RFC lifecycle has no entry state")?;
    let run = ProtocolRun {
        project_id: Some(project),
        triggered_by: format!("{OF_AN_RFC}{by}"),
        ..ProtocolRun::new(lifecycle.id, first.id, &first.name)
    };
    store.create_protocol_run(&run).await?;
    Ok(run)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neo4j::mock::MockGraphStore;
    use crate::test_helpers::test_project;

    #[test]
    fn a_state_of_a_life_of_ones_own_has_the_status_that_it_means() {
        for (state, status) in [
            ("In_Review", "proposed"),
            ("approved", "accepted"),
            ("DONE", "implemented"),
            ("declined", "rejected"),
            ("under_review", "under_review"),
            ("Frozen", "frozen"),
        ] {
            assert_eq!(status_of(state), status);
        }
    }

    #[tokio::test]
    async fn an_rfc_begins_where_it_stands_unless_it_is_over() {
        let store = MockGraphStore::new();
        let project = test_project();
        store.create_project(&project).await.unwrap();
        let life = lifecycle_or_new(&store, project.id).await.unwrap();
        let again = lifecycle_or_new(&store, project.id).await.unwrap();
        assert_eq!(life.id, again.id);
        for (stands, from) in [
            (Some("planning"), "planning"),
            (Some("implemented"), "draft"),
            (Some("elsewhere"), "draft"),
            (None, "draft"),
        ] {
            let run = begin(&store, &life, project.id, stands, "test").await;
            assert_eq!(run.unwrap().states_visited[0].state_name, from);
        }
    }

    #[tokio::test]
    async fn the_runs_at_work_are_found_behind_those_of_the_rfcs() {
        let store = MockGraphStore::new();
        let project = test_project();
        store.create_project(&project).await.unwrap();
        let life = lifecycle_or_new(&store, project.id).await.unwrap();
        let mut others = Vec::new();
        for name in ["a", "b"] {
            let other = Protocol::new(Some(project.id), name, Uuid::new_v4());
            store.upsert_protocol(&other).await.unwrap();
            let run = ProtocolRun::new(other.id, other.entry_state, "start");
            store.create_protocol_run(&run).await.unwrap();
            others.insert(0, run.id);
        }
        for _ in 0..5 {
            let run = begin(&store, &life, project.id, None, "test").await;
            run.unwrap();
        }
        for most in 1..4 {
            let found = at_work(&store, Some(project.id), None, most).await.unwrap();
            let found: Vec<Uuid> = found.iter().map(|run| run.id).collect();
            assert_eq!(found, others[..most.min(2)]);
        }
    }
}
