//! The links that people and agents set by hand, one by one, and take away the same way.
//!
//! The rest of the graph takes care of itself: a plan is born in its project, a call is read in the code, a synapse is
//! learned. These are said by somebody, who can be wrong: [`LINKS`] lists them, each with the route that sets it and the
//! one that takes it away, and `api::links_tests` refuses a route that sets a link and is not in the list.
use uuid::Uuid;

/// A route: its method, and its path as it is declared.
pub type Door = (&'static str, &'static str);

/// One sort of link that is set by hand.
#[derive(Debug, Clone, Copy)]
pub struct LinkKind {
    /// Graph edge types. Empty for a reference stored as a property.
    pub edges: &'static [&'static str],
    /// The label where it starts; `*` for several.
    pub from: &'static str,
    pub to: &'static str,
    pub set: Door,
    pub unset: Door,
}

const fn kind(
    edges: &'static [&'static str],
    (from, to): (&'static str, &'static str),
    set: Door,
    unset: Door,
) -> LinkKind {
    LinkKind {
        edges,
        from,
        to,
        set,
        unset,
    }
}

/// Every sort of link that people and agents set by hand. What makes a date is not here: a note that replaces another,
/// a decision that supersedes one.
pub const LINKS: [LinkKind; 29] = [
    // Both stores keep the optional override on Task.execution_project_id.
    kind(
        &[],
        ("Task", "Project"),
        ("PUT", "/api/tasks/{task_id}/execution-project"),
        ("DELETE", "/api/tasks/{task_id}/execution-project"),
    ),
    kind(
        &["HAS_PLAN"],
        ("Project", "Plan"),
        ("PUT", "/api/plans/{plan_id}/project"),
        ("DELETE", "/api/plans/{plan_id}/project"),
    ),
    kind(
        &["TARGETS_MILESTONE"],
        ("Plan", "Milestone"),
        ("POST", "/api/milestones/{milestone_id}/plans"),
        ("DELETE", "/api/milestones/{milestone_id}/plans/{plan_id}"),
    ),
    kind(
        &["TARGETS_MILESTONE"],
        ("Plan", "WorkspaceMilestone"),
        ("POST", "/api/workspace-milestones/{id}/plans"),
        ("DELETE", "/api/workspace-milestones/{id}/plans/{plan_id}"),
    ),
    kind(
        &["DEPENDS_ON"],
        ("Task", "Task"),
        ("POST", "/api/tasks/{task_id}/dependencies"),
        ("DELETE", "/api/tasks/{task_id}/dependencies/{dep_id}"),
    ),
    kind(
        &["INCLUDES_TASK"],
        ("Milestone", "Task"),
        ("POST", "/api/milestones/{milestone_id}/tasks"),
        ("DELETE", "/api/milestones/{milestone_id}/tasks/{task_id}"),
    ),
    kind(
        &["INCLUDES_TASK"],
        ("WorkspaceMilestone", "Task"),
        ("POST", "/api/workspace-milestones/{id}/tasks"),
        ("DELETE", "/api/workspace-milestones/{id}/tasks/{task_id}"),
    ),
    kind(
        &["INCLUDES_TASK"],
        ("Release", "Task"),
        ("POST", "/api/releases/{release_id}/tasks"),
        ("DELETE", "/api/releases/{release_id}/tasks/{task_id}"),
    ),
    kind(
        &["INCLUDES_COMMIT"],
        ("Release", "Commit"),
        ("POST", "/api/releases/{release_id}/commits"),
        ("DELETE", "/api/releases/{release_id}/commits/{commit_sha}"),
    ),
    kind(
        &["RESOLVED_BY"],
        ("Task", "Commit"),
        ("POST", "/api/tasks/{task_id}/commits"),
        ("DELETE", "/api/tasks/{task_id}/commits/{commit_sha}"),
    ),
    kind(
        &["RESULTED_IN"],
        ("Plan", "Commit"),
        ("POST", "/api/plans/{plan_id}/commits"),
        ("DELETE", "/api/plans/{plan_id}/commits/{commit_sha}"),
    ),
    kind(
        &["AFFECTS"],
        ("Decision", "*"),
        ("POST", "/api/decisions/{decision_id}/affects"),
        (
            "DELETE",
            "/api/decisions/{decision_id}/affects/{entity_type}/{entity_id}",
        ),
    ),
    kind(
        &["LINKED_TO"],
        ("Note", "*"),
        ("POST", "/api/notes/{note_id}/links"),
        (
            "DELETE",
            "/api/notes/{note_id}/links/{entity_type}/{entity_id}",
        ),
    ),
    kind(
        &["MEMBER_OF"],
        ("*", "Skill"),
        ("POST", "/api/skills/{skill_id}/members"),
        (
            "DELETE",
            "/api/skills/{skill_id}/members/{entity_type}/{entity_id}",
        ),
    ),
    kind(
        &["KNOWS"],
        ("Persona", "File"),
        ("POST", "/api/personas/{persona_id}/files"),
        ("DELETE", "/api/personas/{persona_id}/files"),
    ),
    kind(
        &["KNOWS"],
        ("Persona", "Function"),
        ("POST", "/api/personas/{persona_id}/functions"),
        ("DELETE", "/api/personas/{persona_id}/functions"),
    ),
    kind(
        &["USES"],
        ("Persona", "Note"),
        ("POST", "/api/personas/{persona_id}/notes/{note_id}"),
        ("DELETE", "/api/personas/{persona_id}/notes/{note_id}"),
    ),
    kind(
        &["USES"],
        ("Persona", "Decision"),
        ("POST", "/api/personas/{persona_id}/decisions/{decision_id}"),
        (
            "DELETE",
            "/api/personas/{persona_id}/decisions/{decision_id}",
        ),
    ),
    kind(
        &["MASTERS"],
        ("Persona", "Skill"),
        ("POST", "/api/personas/{persona_id}/skills/{skill_id}"),
        ("DELETE", "/api/personas/{persona_id}/skills/{skill_id}"),
    ),
    kind(
        &["FOLLOWS"],
        ("Persona", "Protocol"),
        ("POST", "/api/personas/{persona_id}/protocols/{protocol_id}"),
        (
            "DELETE",
            "/api/personas/{persona_id}/protocols/{protocol_id}",
        ),
    ),
    kind(
        &["SCOPED_TO"],
        ("Persona", "FeatureGraph"),
        (
            "POST",
            "/api/personas/{persona_id}/feature-graphs/{feature_graph_id}",
        ),
        (
            "DELETE",
            "/api/personas/{persona_id}/feature-graphs/{feature_graph_id}",
        ),
    ),
    kind(
        &["EXTENDS"],
        ("Persona", "Persona"),
        (
            "POST",
            "/api/personas/{persona_id}/extends/{parent_persona_id}",
        ),
        (
            "DELETE",
            "/api/personas/{persona_id}/extends/{parent_persona_id}",
        ),
    ),
    kind(
        &["BELONGS_TO_WORKSPACE"],
        ("Project", "Workspace"),
        ("POST", "/api/workspaces/{slug}/projects"),
        ("DELETE", "/api/workspaces/{slug}/projects/{project_id}"),
    ),
    kind(
        &["DEPENDS_ON_COMPONENT"],
        ("Component", "Component"),
        ("POST", "/api/components/{id}/dependencies"),
        ("DELETE", "/api/components/{id}/dependencies/{dep_id}"),
    ),
    kind(
        &["MAPS_TO_PROJECT"],
        ("Component", "Project"),
        ("PUT", "/api/components/{id}/project"),
        ("DELETE", "/api/components/{id}/project"),
    ),
    kind(
        &["IMPLEMENTS_RESOURCE", "USES_RESOURCE"],
        ("Project", "Resource"),
        ("POST", "/api/resources/{id}/projects"),
        (
            "DELETE",
            "/api/resources/{id}/projects/{relation}/{project_id}",
        ),
    ),
    kind(
        &["INCLUDES_ENTITY"],
        ("FeatureGraph", "*"),
        ("POST", "/api/feature-graphs/{id}/entities"),
        (
            "DELETE",
            "/api/feature-graphs/{id}/entities/{entity_type}/{entity_id}",
        ),
    ),
    kind(
        &["BELONGS_TO_SKILL"],
        ("Protocol", "Skill"),
        ("POST", "/api/protocols/{protocol_id}/link-skill"),
        ("DELETE", "/api/protocols/{protocol_id}/link-skill"),
    ),
    kind(
        &["ASSOCIATED_WITH"],
        ("ChatSession", "*"),
        ("POST", "/api/chat/sessions/{id}/associate"),
        (
            "DELETE",
            "/api/chat/sessions/{id}/associate/{entity_type}/{entity_id}",
        ),
    ),
];

/// What a project does with a resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceRelation {
    Implements,
    Uses,
}

impl ResourceRelation {
    pub const ALL: [Self; 2] = [Self::Implements, Self::Uses];

    /// `implements` or `uses`, in any case.
    pub fn read(text: &str) -> Option<Self> {
        let text = text.to_lowercase();
        Self::ALL.into_iter().find(|it| it.name() == text)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Implements => "implements",
            Self::Uses => "uses",
        }
    }

    pub fn edge(self) -> &'static str {
        match self {
            Self::Implements => "IMPLEMENTS_RESOURCE",
            Self::Uses => "USES_RESOURCE",
        }
    }
}

/// One link that was set by hand, by its two ends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HandLink {
    MilestoneTask {
        milestone: Uuid,
        task: Uuid,
    },
    WorkspaceMilestoneTask {
        milestone: Uuid,
        task: Uuid,
    },
    ReleaseTask {
        release: Uuid,
        task: Uuid,
    },
    TaskCommit {
        task: Uuid,
        commit: String,
    },
    PlanCommit {
        plan: Uuid,
        commit: String,
    },
    ProjectResource {
        project: Uuid,
        resource: Uuid,
        relation: ResourceRelation,
    },
    /// A component is in one project at most: which one does not have to be said.
    ComponentProject {
        component: Uuid,
    },
    SessionTask {
        session: Uuid,
        task: Uuid,
    },
    SessionPlan {
        session: Uuid,
        plan: Uuid,
    },
}

/// An end of a link: its label, the property that names it, and its name. Without a name, any will do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct End {
    pub label: &'static str,
    pub key: &'static str,
    pub name: Option<String>,
}

impl End {
    fn of(label: &'static str, id: &Uuid) -> Self {
        Self {
            label,
            key: "id",
            name: Some(id.to_string()),
        }
    }

    fn commit(hash: &str) -> Self {
        Self {
            label: "Commit",
            key: "hash",
            name: Some(hash.to_string()),
        }
    }
}

impl std::fmt::Display for End {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.name {
            Some(name) => write!(f, "{} {name}", self.label),
            None => write!(f, "any {}", self.label),
        }
    }
}

impl HandLink {
    /// Where the edge starts, its type, and where it goes.
    pub fn ends(&self) -> (End, &'static str, End) {
        match self {
            Self::MilestoneTask { milestone, task } => (
                End::of("Milestone", milestone),
                "INCLUDES_TASK",
                End::of("Task", task),
            ),
            Self::WorkspaceMilestoneTask { milestone, task } => (
                End::of("WorkspaceMilestone", milestone),
                "INCLUDES_TASK",
                End::of("Task", task),
            ),
            Self::ReleaseTask { release, task } => (
                End::of("Release", release),
                "INCLUDES_TASK",
                End::of("Task", task),
            ),
            Self::TaskCommit { task, commit } => {
                (End::of("Task", task), "RESOLVED_BY", End::commit(commit))
            }
            Self::PlanCommit { plan, commit } => {
                (End::of("Plan", plan), "RESULTED_IN", End::commit(commit))
            }
            Self::ProjectResource {
                project,
                resource,
                relation,
            } => (
                End::of("Project", project),
                relation.edge(),
                End::of("Resource", resource),
            ),
            Self::ComponentProject { component } => {
                let any = End {
                    label: "Project",
                    key: "id",
                    name: None,
                };
                (End::of("Component", component), "MAPS_TO_PROJECT", any)
            }
            Self::SessionTask { session, task } => (
                End::of("ChatSession", session),
                "ASSOCIATED_WITH",
                End::of("Task", task),
            ),
            Self::SessionPlan { session, plan } => (
                End::of("ChatSession", session),
                "ASSOCIATED_WITH",
                End::of("Plan", plan),
            ),
        }
    }

    /// What is answered to whoever takes away a link that is not there.
    pub fn absent(&self) -> String {
        let (from, _, to) = self.ends();
        format!("{from} is not linked to {to}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_relation_is_read_in_any_case() {
        assert_eq!(
            ResourceRelation::read("Implements"),
            Some(ResourceRelation::Implements)
        );
        assert_eq!(ResourceRelation::read("USES"), Some(ResourceRelation::Uses));
        assert_eq!(ResourceRelation::read("owns"), None);
    }

    #[test]
    fn a_link_that_is_not_there_names_both_ends() {
        let task = Uuid::new_v4();
        let link = HandLink::TaskCommit {
            task,
            commit: "abc".into(),
        };
        assert_eq!(
            link.absent(),
            format!("Task {task} is not linked to Commit abc")
        );
        let link = HandLink::ComponentProject { component: task };
        assert_eq!(
            link.absent(),
            format!("Component {task} is not linked to any Project")
        );
    }
}
