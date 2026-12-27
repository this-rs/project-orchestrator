//! What somebody links by hand is taken away the same way, on any backend.

use chrono::{DateTime, TimeZone, Utc};
use project_orchestrator::graph::links::{HandLink, ResourceRelation};
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::GraphStore;
use project_orchestrator::protocol::Protocol;
use project_orchestrator::skills::SkillNode;
use serde::Serialize;
use serde_json::{json, Value};
use uuid::Uuid;

fn at(seconds: i64) -> DateTime<Utc> {
    Utc.timestamp_opt(1_700_000_000 + seconds, 0).unwrap()
}

fn ids<T: Serialize>(of: &[T], key: &str) -> Vec<String> {
    let told = of.iter().map(|it| serde_json::to_value(it).unwrap());
    let mut told: Vec<String> = told
        .map(|it| it[key].as_str().expect(key).to_string())
        .collect();
    told.sort();
    told
}

/// Two of everything: the second is linked to all that the first is, and must keep it.
pub struct World {
    pub workspace: Uuid,
    pub projects: [Uuid; 2],
    plans: [Uuid; 2],
    tasks: [Uuid; 2],
    commits: [String; 2],
    milestone: Uuid,
    shared: Uuid,
    release: Uuid,
    resource: Uuid,
    pub components: [Uuid; 2],
    sessions: [Uuid; 2],
}

impl World {
    pub async fn new(store: &dyn GraphStore) -> Self {
        let workspace = WorkspaceNode {
            id: Uuid::new_v4(),
            name: "links".to_string(),
            slug: format!("links-{}", Uuid::new_v4()),
            description: None,
            created_at: at(0),
            updated_at: None,
            metadata: json!({}),
        };
        store.create_workspace(&workspace).await.unwrap();
        let projects = ["a", "b"].map(|n| {
            let name = format!("{n}-{}", Uuid::new_v4());
            super::code_graph::a_project(&name, "/nowhere")
        });
        for project in &projects {
            store.create_project(project).await.unwrap();
        }
        let of = projects[0].id;
        let plans = [0, 1].map(|_| super::analysis::a_plan(of));
        let tasks = [0, 1].map(|n| TaskNode::new(format!("task {n}")));
        let commits = [0, 1].map(|n| CommitNode {
            hash: format!("{:032x}{n:08x}", of.as_u128()),
            message: format!("commit {n}"),
            author: "someone".to_string(),
            timestamp: at(n),
        });
        let sessions = [0, 1].map(|n| super::knowledge::a_session(None, "talk", n));
        for plan in &plans {
            store.create_plan(plan).await.unwrap();
        }
        for (plan, task) in plans.iter().zip(&tasks) {
            store.create_task(plan.id, task).await.unwrap();
        }
        for commit in &commits {
            store.create_commit(commit).await.unwrap();
        }
        for session in &sessions {
            store.create_chat_session(session).await.unwrap();
        }
        let milestone = MilestoneNode {
            id: Uuid::new_v4(),
            project_id: of,
            title: "own".to_string(),
            description: None,
            status: MilestoneStatus::Open,
            target_date: None,
            closed_at: None,
            created_at: at(0),
        };
        store.create_milestone(&milestone).await.unwrap();
        let shared: WorkspaceMilestoneNode = serde_json::from_value(json!({
            "id": Uuid::new_v4(), "workspace_id": workspace.id, "title": "shared", "status": "open",
            "created_at": at(0), "tags": [],
        }))
        .unwrap();
        store.create_workspace_milestone(&shared).await.unwrap();
        let release: ReleaseNode = serde_json::from_value(json!({
            "id": Uuid::new_v4(), "project_id": of, "version": "1.0.0", "status": "planned",
            "created_at": at(0),
        }))
        .unwrap();
        store.create_release(&release).await.unwrap();
        let resource: ResourceNode = serde_json::from_value(json!({
            "id": Uuid::new_v4(), "workspace_id": workspace.id, "name": "contract",
            "resource_type": "api_contract", "file_path": "api.yaml", "created_at": at(0),
        }))
        .unwrap();
        store.create_resource(&resource).await.unwrap();
        let components = ["api", "db"].map(|name| ComponentNode {
            id: Uuid::new_v4(),
            workspace_id: workspace.id,
            name: name.to_string(),
            component_type: ComponentType::Service,
            description: None,
            runtime: None,
            config: json!({}),
            created_at: at(0),
            tags: Vec::new(),
        });
        for component in &components {
            store.create_component(component).await.unwrap();
        }
        Self {
            workspace: workspace.id,
            projects: projects.map(|it| it.id),
            plans: plans.map(|it| it.id),
            tasks: tasks.map(|it| it.id),
            commits: commits.map(|it| it.hash),
            milestone: milestone.id,
            shared: shared.id,
            release: release.id,
            resource: resource.id,
            components: components.map(|it| it.id),
            sessions: sessions.map(|it| it.id),
        }
    }

    /// Every link that can be set between them, `n` saying which of the two is linked.
    pub fn links(&self, n: usize) -> Vec<HandLink> {
        let (task, plan) = (self.tasks[n], self.plans[n]);
        let (project, session) = (self.projects[n], self.sessions[n]);
        let mut links = vec![
            HandLink::MilestoneTask {
                milestone: self.milestone,
                task,
            },
            HandLink::WorkspaceMilestoneTask {
                milestone: self.shared,
                task,
            },
            HandLink::ReleaseTask {
                release: self.release,
                task,
            },
            HandLink::ComponentProject {
                component: self.components[n],
            },
        ];
        links.extend(
            ResourceRelation::ALL.map(|relation| HandLink::ProjectResource {
                project,
                resource: self.resource,
                relation,
            }),
        );
        // Each with both: a link is the one between its two ends, not all those of one.
        for commit in self.commits.clone() {
            links.push(HandLink::TaskCommit {
                task,
                commit: commit.clone(),
            });
            links.push(HandLink::PlanCommit { plan, commit });
        }
        for (task, plan) in self.tasks.into_iter().zip(self.plans) {
            links.push(HandLink::SessionTask { session, task });
            links.push(HandLink::SessionPlan { session, plan });
        }
        links
    }

    pub async fn set(&self, store: &dyn GraphStore, link: &HandLink) {
        let set = match link {
            HandLink::MilestoneTask { milestone, task } => {
                store.add_task_to_milestone(*milestone, *task).await
            }
            HandLink::WorkspaceMilestoneTask { milestone, task } => {
                store
                    .add_task_to_workspace_milestone(*milestone, *task)
                    .await
            }
            HandLink::ReleaseTask { release, task } => {
                store.add_task_to_release(*release, *task).await
            }
            HandLink::TaskCommit { task, commit } => store.link_commit_to_task(commit, *task).await,
            HandLink::PlanCommit { plan, commit } => store.link_commit_to_plan(commit, *plan).await,
            HandLink::ProjectResource {
                project,
                resource,
                relation: ResourceRelation::Implements,
            } => {
                store
                    .link_project_implements_resource(*project, *resource)
                    .await
            }
            HandLink::ProjectResource {
                project, resource, ..
            } => store.link_project_uses_resource(*project, *resource).await,
            HandLink::ComponentProject { component } => {
                store
                    .map_component_to_project(*component, self.projects[0])
                    .await
            }
            HandLink::SessionTask { session, task } => store
                .create_associated_with(*session, "Task", *task, "manual")
                .await
                .map(|linked| assert!(linked)),
            HandLink::SessionPlan { session, plan } => store
                .create_associated_with(*session, "Plan", *plan, "manual")
                .await
                .map(|linked| assert!(linked)),
        };
        set.unwrap();
    }

    /// All that is read of these links, from both ends when both say it.
    pub async fn seen(&self, store: &dyn GraphStore) -> Value {
        let mut seen = serde_json::Map::new();
        let held = store.get_milestone_tasks(self.milestone).await.unwrap();
        seen.insert("milestone".into(), json!(ids(&held, "id")));
        let held = store.get_workspace_milestone_tasks(self.shared).await;
        let held: Vec<TaskNode> = held.unwrap().into_iter().map(|it| it.task).collect();
        seen.insert("workspace milestone".into(), json!(ids(&held, "id")));
        let held = store.get_release_tasks(self.release).await.unwrap();
        seen.insert("release".into(), json!(ids(&held, "id")));
        let made = store.get_resource_implementers(self.resource).await;
        seen.insert("implementers".into(), json!(ids(&made.unwrap(), "id")));
        let used = store.get_resource_consumers(self.resource).await;
        seen.insert("consumers".into(), json!(ids(&used.unwrap(), "id")));
        let topology = store.get_workspace_topology(self.workspace).await.unwrap();
        let mapped = topology.iter().map(|(c, project, _)| (&c.name, project));
        seen.insert("components".into(), json!(mapped.collect::<Vec<_>>()));
        for n in [0, 1] {
            let led = store.get_task_commits(self.tasks[n]).await.unwrap();
            seen.insert(format!("commits of task {n}"), json!(ids(&led, "hash")));
            let led = store.get_plan_commits(self.plans[n]).await.unwrap();
            seen.insert(format!("commits of plan {n}"), json!(ids(&led, "hash")));
            let about = store.get_session_links(self.sessions[n]).await.unwrap();
            let (tasks, plans) = (about.linked_tasks, about.linked_plans);
            let about = json!([ids(&tasks, "id"), ids(&plans, "id")]);
            seen.insert(format!("session {n}"), about);
            let talks = store.get_sessions_for_task(self.tasks[n]).await.unwrap();
            seen.insert(format!("talks of task {n}"), json!(talks.len()));
            let talks = store.get_sessions_for_plan(self.plans[n]).await.unwrap();
            seen.insert(format!("talks of plan {n}"), json!(talks.len()));
        }
        Value::Object(seen)
    }
}

/// Each link is taken away alone: what is read is then what it was before that link was set, whatever else is linked to
/// either end. Taking it away again says that it was not there, and changes nothing. It can be set again.
pub async fn check_what_is_linked_by_hand_is_taken_away(store: &dyn GraphStore) {
    let world = World::new(store).await;
    for link in world.links(0).iter().chain(&world.links(1)) {
        assert!(
            !store.unlink(link).await.unwrap(),
            "{link:?} is not set yet"
        );
    }
    for link in world.links(1) {
        world.set(store, &link).await;
    }
    for link in world.links(0) {
        let before = world.seen(store).await;
        for _ in 0..2 {
            world.set(store, &link).await;
            // Said twice, it is there once.
            world.set(store, &link).await;
            assert_ne!(world.seen(store).await, before, "{link:?} is read");
            assert!(store.unlink(&link).await.unwrap(), "{link:?} was there");
            assert_eq!(world.seen(store).await, before, "{link:?} is not read");
            assert!(!store.unlink(&link).await.unwrap(), "{link:?} is gone");
            assert_eq!(world.seen(store).await, before);
        }
        // It stays while the next ones come and go.
        world.set(store, &link).await;
    }
    // Nothing goes with an end that is not there.
    let whole = world.seen(store).await;
    let nobody = Uuid::new_v4();
    for link in [
        HandLink::MilestoneTask {
            milestone: nobody,
            task: world.tasks[0],
        },
        HandLink::TaskCommit {
            task: world.tasks[0],
            commit: "unknown".to_string(),
        },
        HandLink::SessionPlan {
            session: nobody,
            plan: world.plans[0],
        },
        HandLink::ComponentProject { component: nobody },
    ] {
        assert!(!store.unlink(&link).await.unwrap(), "{link:?}");
    }
    assert_eq!(world.seen(store).await, whole);
}

/// A component is in one project: mapped to another, it leaves the first, and the topology shows it once.
pub async fn check_a_component_is_in_one_project(store: &dyn GraphStore) {
    let world = World::new(store).await;
    let [api, _] = world.components;
    let projects = store.list_projects().await.unwrap();
    let named = |id: Uuid| {
        let project = projects.iter().find(|it| it.id == id).expect("a project");
        project.name.clone()
    };
    let mapped = || async {
        let topology = store.get_workspace_topology(world.workspace).await.unwrap();
        let of_api = topology.into_iter().filter(|(c, _, _)| c.id == api);
        of_api.map(|(_, project, _)| project).collect::<Vec<_>>()
    };
    let [first, second] = world.projects;
    for project in [first, second, second, first] {
        store.map_component_to_project(api, project).await.unwrap();
        assert_eq!(mapped().await, [Some(named(project))]);
    }
    // Nowhere else: it stays where it is.
    let nobody = Uuid::new_v4();
    store.map_component_to_project(api, nobody).await.unwrap();
    assert_eq!(mapped().await, [Some(named(first))]);
    let link = HandLink::ComponentProject { component: api };
    assert!(store.unlink(&link).await.unwrap());
    assert_eq!(mapped().await, [None]);
}

/// A protocol is of one skill: given to another, or to none, it leaves the first, and the notes about it do not reach
/// what the first one knows.
pub async fn check_a_protocol_is_of_one_skill(store: &dyn GraphStore) {
    use project_orchestrator::notes::EntityType;
    let c = super::code_graph::CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id;
    let skills = ["one", "other"].map(|n| SkillNode::new(Some(project), c.name(n)));
    let a_note = |text: &str| super::knowledge::a_full_note(project, text);
    // What each skill knows is about a file of its own.
    for (skill, file) in skills.iter().zip([&c.engine, &c.readme]) {
        store.create_skill(skill).await.unwrap();
        let member = a_note("member");
        store.create_note(&member).await.unwrap();
        let linked = store.link_note_to_entity(member.id, &EntityType::File, file, None, None);
        linked.await.unwrap();
        let added = store.add_skill_member(skill.id, "note", member.id);
        added.await.unwrap();
    }
    let mut protocol = Protocol::new(Some(project), c.name("protocol"), Uuid::new_v4());
    for of in [Some(0), Some(1), None] {
        protocol.skill_id = of.map(|n: usize| skills[n].id);
        store.upsert_protocol(&protocol).await.unwrap();
        let kept = store.get_protocol(protocol.id).await.unwrap().unwrap();
        assert_eq!(kept.skill_id, protocol.skill_id);

        let about = a_note("about the protocol");
        store.create_note(&about).await.unwrap();
        let id = protocol.id.to_string();
        let linked = store.link_note_to_entity(about.id, &EntityType::Protocol, &id, None, None);
        linked.await.unwrap();
        let reached = store
            .propagate_note_via_protocol(about.id, &id)
            .await
            .unwrap();
        assert_eq!(reached, usize::from(of.is_some()), "{of:?}");
        let anchors = store.get_note_anchors(about.id).await.unwrap();
        let files: Vec<&str> = anchors
            .iter()
            .filter(|it| it.entity_type == EntityType::File)
            .map(|it| it.entity_id.as_str())
            .collect();
        let wanted = of.map(|n: usize| [&c.engine, &c.readme][n].as_str());
        assert_eq!(files, wanted.into_iter().collect::<Vec<_>>(), "{of:?}");
    }
}
