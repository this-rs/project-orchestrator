//! PatternComposer sends names, while the saved graph refers to states by UUID.
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use uuid::Uuid;

pub(super) const AT: &str = "/api/protocols";
pub(super) const COMPOSE: &str = "/api/protocols/compose";
pub(super) const SIMULATE: &str = "/api/protocols/simulate";

#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
pub(super) struct Vector {
    phase: f64,
    structure: f64,
    domain: f64,
    resource: f64,
    lifecycle: f64,
}

impl Vector {
    pub fn from_values([phase, structure, domain, resource, lifecycle]: [f64; 5]) -> Self {
        Self {
            phase,
            structure,
            domain,
            resource,
            lifecycle,
        }
    }
    pub fn values(self) -> [f64; 5] {
        [
            self.phase,
            self.structure,
            self.domain,
            self.resource,
            self.lifecycle,
        ]
    }
    pub fn matches(self, other: Self) -> bool {
        self.values()
            .into_iter()
            .zip(other.values())
            .all(|(a, b)| (a - b).abs() < 1e-6)
    }
}

#[derive(Clone, PartialEq, Deserialize)]
pub(super) struct Protocol {
    pub id: Uuid,
    pub name: String,
    pub project_id: Option<Uuid>,
    pub description: String,
    pub relevance_vector: Option<Vector>,
}

#[derive(Serialize)]
pub(super) struct Compose {
    pub project_id: Uuid,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub category: String,
    pub notes: Vec<Binding>,
    pub states: Vec<State>,
    pub transitions: Vec<Transition>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relevance_vector: Option<Vector>,
}

#[derive(Serialize)]
pub(super) struct Binding {
    pub note_id: Uuid,
    pub state_name: String,
}

#[derive(Serialize, Deserialize)]
pub(super) struct State {
    pub name: String,
    pub state_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub action: Option<String>,
}
#[derive(Serialize, Deserialize)]
pub(super) struct Transition<T = String> {
    pub from_state: T,
    pub to_state: T,
    pub trigger: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub guard: Option<String>,
}

#[derive(Deserialize)]
pub(super) struct Created {
    pub protocol_id: Uuid,
    pub skill_id: Uuid,
    states_created: usize,
    transitions_created: usize,
    notes_linked: usize,
}
#[derive(Deserialize)]
pub(super) struct Detail {
    #[serde(flatten)]
    protocol: Protocol,
    skill_id: Uuid,
    protocol_category: String,
    entry_state: Uuid,
    terminal_states: Vec<Uuid>,
    states: Vec<SavedState>,
    transitions: Vec<Transition<Uuid>>,
}
#[derive(Deserialize)]
struct SavedState {
    id: Uuid,
    #[serde(flatten)]
    state: State,
}
#[derive(Deserialize)]
pub(super) struct Members {
    notes: Vec<Member>,
}
#[derive(Deserialize)]
struct Member {
    id: Uuid,
}

impl Compose {
    // The full structural and reachability checks remain the server's.
    pub fn valid(&self) -> bool {
        let mut names = HashSet::new();
        let mut triggers = HashSet::new();
        !self.name.trim().is_empty()
            && !self.states.is_empty()
            && self
                .states
                .iter()
                .all(|s| !s.name.trim().is_empty() && names.insert(&s.name))
            && self.transitions.iter().all(|e| {
                names.contains(&e.from_state)
                    && names.contains(&e.to_state)
                    && !e.trigger.trim().is_empty()
                    && triggers.insert((&e.from_state, &e.trigger))
            })
            && self.notes.iter().all(|n| names.contains(&n.state_name))
    }

    pub fn confirmed(&self, ack: &Created, saved: &Detail, members: &Members) -> bool {
        let p = &saved.protocol;
        if p.id != ack.protocol_id
            || p.project_id != Some(self.project_id)
            || p.name != self.name
            || p.description != self.description.as_deref().unwrap_or_default()
            || saved.skill_id != ack.skill_id
            || saved.protocol_category != self.category
            || ack.states_created != self.states.len()
            || ack.transitions_created != self.transitions.len()
            || ack.notes_linked != self.notes.len()
            || saved.states.len() != self.states.len()
            || saved.transitions.len() != self.transitions.len()
        {
            return false;
        }
        match (self.relevance_vector, p.relevance_vector) {
            (Some(a), Some(b)) if a.matches(b) => {}
            (None, None) => {}
            _ => return false,
        }
        let by_name: HashMap<_, _> = saved.states.iter().map(|s| (&s.state.name, s)).collect();
        let mut ids = HashSet::new();
        let mut terminals = HashSet::new();
        for state in &self.states {
            let Some(found) = by_name.get(&state.name) else {
                return false;
            };
            if !ids.insert(found.id)
                || state.state_type != found.state.state_type
                || state.description.as_deref().unwrap_or_default()
                    != found.state.description.as_deref().unwrap_or_default()
                || state.action != found.state.action
            {
                return false;
            }
            if state.state_type == "terminal" {
                terminals.insert(found.id);
            }
        }
        let start = self
            .states
            .iter()
            .find(|s| s.state_type == "start")
            .or(self.states.first());
        if start.and_then(|s| by_name.get(&s.name)).map(|s| s.id) != Some(saved.entry_state)
            || saved.terminal_states.len() != terminals.len()
            || saved
                .terminal_states
                .iter()
                .copied()
                .collect::<HashSet<_>>()
                != terminals
        {
            return false;
        }
        // The API checks state_name, but only membership in the skill is persisted.
        let notes: HashSet<_> = self.notes.iter().map(|n| n.note_id).collect();
        members.notes.len() == notes.len()
            && members.notes.iter().map(|n| n.id).collect::<HashSet<_>>() == notes
            && self.transitions.iter().all(|e| {
                saved.transitions.iter().any(|edge| {
                    by_name.get(&e.from_state).map(|s| s.id) == Some(edge.from_state)
                        && by_name.get(&e.to_state).map(|s| s.id) == Some(edge.to_state)
                        && edge.trigger == e.trigger
                        && edge.guard == e.guard
                })
            })
    }
}

#[derive(Serialize)]
pub(super) struct Simulate {
    pub protocol_id: Uuid,
    pub context: Vector,
}

#[derive(Clone, Deserialize)]
pub(super) struct Simulation {
    pub score: f64,
    pub would_activate: bool,
    pub explanation: String,
    pub context_used: Vector,
}

impl Simulation {
    pub fn matches(&self, sent: &Simulate) -> bool {
        self.context_used.matches(sent.context)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{from_value, json};

    fn sample() -> Compose {
        Compose {
            project_id: Uuid::from_u128(1),
            name: "Review".into(),
            description: None,
            category: "business".into(),
            states: vec![
                State {
                    name: "ready".into(),
                    state_type: "start".into(),
                    description: None,
                    action: None,
                },
                State {
                    name: "done".into(),
                    state_type: "terminal".into(),
                    description: None,
                    action: None,
                },
            ],
            transitions: vec![Transition {
                from_state: "ready".into(),
                to_state: "done".into(),
                trigger: "accept".into(),
                guard: None,
            }],
            notes: vec![],
            relevance_vector: None,
        }
    }

    #[test]
    fn compose_sends_names_without_layout_or_blank_options() {
        let mut body = sample();
        assert_eq!(COMPOSE, "/api/protocols/compose");
        assert!(body.valid());
        assert_eq!(
            json!(body),
            json!({
                "project_id":Uuid::from_u128(1),"name":"Review","category":"business","notes":[],
                "states":[{"name":"ready","state_type":"start"},{"name":"done","state_type":"terminal"}],
                "transitions":[{"from_state":"ready","to_state":"done","trigger":"accept"}]
            })
        );
        body.states[0].action = Some("check".into());
        body.transitions[0].guard = Some("approved".into());
        body.notes.push(Binding {
            note_id: Uuid::from_u128(3),
            state_name: "ready".into(),
        });
        body.relevance_vector = Some(Vector::from_values([0.5; 5]));
        let wire = json!(body);
        assert_eq!(wire["states"][0]["action"], "check");
        assert_eq!(wire["transitions"][0]["guard"], "approved");
        assert_eq!(
            wire["notes"],
            json!([{"note_id":Uuid::from_u128(3),"state_name":"ready"}])
        );
        assert_eq!(wire["relevance_vector"]["phase"], 0.5);
    }

    #[test]
    fn rejects_dangling_or_ambiguous_names() {
        let mut body = sample();
        body.notes.push(Binding {
            note_id: Uuid::from_u128(3),
            state_name: "unknown".into(),
        });
        assert!(!body.valid());
        body.notes.clear();
        body.states[1].name = "ready".into();
        assert!(!body.valid());
        body.states[1].name = "renamed".into();
        assert!(!body.valid());
    }

    #[test]
    fn reread_checks_project_transition_direction_and_skill_members() {
        let mut body = sample();
        let [project, p, skill, a, b, note] = [1, 2, 3, 4, 5, 6].map(Uuid::from_u128);
        body.notes.push(Binding {
            note_id: note,
            state_name: "ready".into(),
        });
        let mut ack:Created=from_value(json!({"protocol_id":p,"skill_id":skill,"states_created":2,"transitions_created":1,"notes_linked":1})).unwrap();
        let mut detail:Detail=from_value(json!({
            "project_id":project,"id":p,"name":"Review","description":"","skill_id":skill,"protocol_category":"business",
            "entry_state":a,"terminal_states":[b],
            "states":[{"id":b,"name":"done","state_type":"terminal"},{"id":a,"name":"ready","state_type":"start","description":""}],
            "transitions":[{"from_state":a,"to_state":b,"trigger":"accept"}]
        })).unwrap();
        let members: Members = from_value(json!({"notes":[{"id":note}]})).unwrap();
        assert!(body.confirmed(&ack, &detail, &members));
        assert!(!body.confirmed(&ack, &detail, &Members { notes: vec![] }));
        detail.protocol.project_id = Some(p);
        assert!(!body.confirmed(&ack, &detail, &members));
        detail.protocol.project_id = Some(project);
        detail.transitions[0].from_state = b;
        assert!(!body.confirmed(&ack, &detail, &members));
        detail.transitions[0].from_state = a;
        ack.states_created = 1;
        assert!(!body.confirmed(&ack, &detail, &members));
    }

    #[test]
    fn simulate_posts_only_saved_id_and_context() {
        assert_eq!(SIMULATE, "/api/protocols/simulate");
        let body = Simulate {
            protocol_id: Uuid::from_u128(2),
            context: Vector::from_values([0.1, 0.2, 0.3, 0.4, 0.5]),
        };
        let context =
            json!({"phase":0.1,"structure":0.2,"domain":0.3,"resource":0.4,"lifecycle":0.5});
        assert_eq!(
            json!(body),
            json!({"protocol_id":Uuid::from_u128(2),"context":context})
        );
        let mut answer:Simulation=from_value(json!({"score":0.81,"dimensions":[],"would_activate":true,"explanation":"ok","context_used":context})).unwrap();
        assert!(answer.matches(&body));
        answer.context_used.phase = 0.2;
        assert!(!answer.matches(&body));
    }
}
