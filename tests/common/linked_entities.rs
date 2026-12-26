//! One entity of every kind a note can be linked to outside the code: a project with its plan, a
//! workspace, a protocol, and what hangs from them.

use chrono::{DateTime, TimeZone, Utc};
use project_orchestrator::neo4j::document::Document;
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::GraphStore;
use project_orchestrator::notes::{EntityType, Note, NoteType};
use project_orchestrator::protocol::{Protocol, ProtocolRun, ProtocolState};
use project_orchestrator::skills::SkillNode;
use uuid::Uuid;

use super::documents::a_document;

fn at(seconds: i64) -> DateTime<Utc> {
    Utc.timestamp_opt(1_700_000_000 + seconds, 0).unwrap()
}

pub struct LinkedEntities {
    pub project: ProjectNode,
    pub plan: PlanNode,
    pub task: TaskNode,
    pub step: StepNode,
    pub constraint: ConstraintNode,
    pub decision: DecisionNode,
    pub commit: CommitNode,
    pub release: ReleaseNode,
    pub milestone: MilestoneNode,
    pub workspace: WorkspaceNode,
    pub workspace_milestone: WorkspaceMilestoneNode,
    pub resource: ResourceNode,
    pub component: ComponentNode,
    pub feature_graph: FeatureGraphNode,
    pub skill: SkillNode,
    pub protocol: Protocol,
    pub state: ProtocolState,
    pub run: ProtocolRun,
    pub session: ChatSessionNode,
    pub document: Document,
    pub process: ProcessNode,
    pub other_note: Note,
}

/// The kinds, each one before what it hangs from: deleted in this order, each entity goes alone.
pub const KINDS: [EntityType; 21] = [
    EntityType::Step,
    EntityType::Decision,
    EntityType::Task,
    EntityType::Constraint,
    EntityType::Plan,
    EntityType::Commit,
    EntityType::Release,
    EntityType::Milestone,
    EntityType::WorkspaceMilestone,
    EntityType::Resource,
    EntityType::Component,
    EntityType::Workspace,
    EntityType::FeatureGraph,
    EntityType::Skill,
    EntityType::ProtocolRun,
    EntityType::ProtocolState,
    EntityType::Protocol,
    EntityType::ChatSession,
    EntityType::Document,
    EntityType::Process,
    EntityType::Note,
];

impl LinkedEntities {
    pub fn new(label: &str) -> Self {
        let unique = Uuid::new_v4().simple();
        let project = ProjectNode {
            id: Uuid::new_v4(),
            name: format!("{label} {unique}"),
            slug: format!("{label}-{unique}"),
            root_path: String::new(),
            description: None,
            created_at: at(0),
            last_synced: None,
            analytics_computed_at: None,
            last_co_change_computed_at: None,
            default_note_energy: None,
            scaffolding_override: None,
            sharing_policy: None,
            profile: Default::default(),
            watch_enabled: true,
        };
        let workspace = WorkspaceNode {
            id: Uuid::new_v4(),
            name: format!("{label} ws {unique}"),
            slug: format!("{label}-ws-{unique}"),
            description: None,
            created_at: at(0),
            updated_at: None,
            metadata: serde_json::json!({}),
        };
        let state_id = Uuid::new_v4();
        let protocol = Protocol::new(Some(project.id), format!("{label} {unique}"), state_id);
        let state = ProtocolState {
            id: state_id,
            ..ProtocolState::new(protocol.id, "start")
        };
        Self {
            plan: PlanNode {
                id: Uuid::new_v4(),
                title: "plan".into(),
                description: "d".into(),
                status: PlanStatus::Draft,
                created_at: at(1),
                created_by: "test".into(),
                priority: 0,
                project_id: Some(project.id),
                execution_context: None,
                persona: None,
            },
            task: TaskNode {
                title: Some("task".into()),
                created_at: at(2),
                ..TaskNode::new("d".into())
            },
            step: StepNode {
                id: Uuid::new_v4(),
                order: 0,
                description: "step".into(),
                status: StepStatus::Pending,
                verification: None,
                created_at: at(3),
                updated_at: None,
                completed_at: None,
                execution_context: None,
                persona: None,
            },
            constraint: ConstraintNode {
                id: Uuid::new_v4(),
                constraint_type: ConstraintType::Style,
                description: "constraint".into(),
                enforced_by: None,
            },
            decision: DecisionNode {
                id: Uuid::new_v4(),
                description: "decision".into(),
                rationale: "why".into(),
                alternatives: vec![],
                chosen_option: None,
                decided_by: "test".into(),
                decided_at: at(4),
                status: DecisionStatus::Accepted,
                embedding: None,
                embedding_model: None,
                scar_intensity: 0.0,
                sharing_consent: Default::default(),
            },
            commit: CommitNode {
                hash: format!("{:040x}", Uuid::new_v4().as_u128()),
                message: "commit".into(),
                author: "test".into(),
                timestamp: at(5),
            },
            release: ReleaseNode {
                id: Uuid::new_v4(),
                version: "1.0.0".into(),
                title: None,
                description: None,
                status: ReleaseStatus::Planned,
                target_date: None,
                released_at: None,
                created_at: at(6),
                project_id: project.id,
            },
            milestone: MilestoneNode {
                id: Uuid::new_v4(),
                title: "milestone".into(),
                description: None,
                status: MilestoneStatus::Open,
                target_date: None,
                closed_at: None,
                created_at: at(7),
                project_id: project.id,
            },
            workspace_milestone: WorkspaceMilestoneNode {
                id: Uuid::new_v4(),
                workspace_id: workspace.id,
                title: "workspace milestone".into(),
                description: None,
                status: MilestoneStatus::Open,
                target_date: None,
                closed_at: None,
                created_at: at(8),
                tags: vec![],
            },
            resource: ResourceNode {
                id: Uuid::new_v4(),
                workspace_id: Some(workspace.id),
                project_id: None,
                name: "resource".into(),
                resource_type: ResourceType::ApiContract,
                file_path: "api.yaml".into(),
                url: None,
                format: None,
                version: None,
                description: None,
                created_at: at(9),
                updated_at: None,
                metadata: serde_json::json!({}),
            },
            component: ComponentNode {
                id: Uuid::new_v4(),
                workspace_id: workspace.id,
                name: "component".into(),
                component_type: ComponentType::Service,
                description: None,
                runtime: None,
                config: serde_json::json!({}),
                created_at: at(10),
                tags: vec![],
            },
            feature_graph: FeatureGraphNode {
                id: Uuid::new_v4(),
                name: "feature graph".into(),
                description: None,
                project_id: project.id,
                created_at: at(11),
                updated_at: at(11),
                entity_count: None,
                entry_function: None,
                build_depth: None,
                include_relations: None,
                filter_community: None,
            },
            skill: SkillNode::new(Some(project.id), format!("{label} {unique}")),
            run: ProtocolRun::new(protocol.id, state_id, "start"),
            session: serde_json::from_value(serde_json::json!({
                "id": Uuid::new_v4(),
                "cwd": "/tmp",
                "title": "session",
                "model": "m",
                "created_at": at(12),
                "updated_at": at(12),
            }))
            .unwrap(),
            document: a_document(Some(project.id), "document", 13),
            process: ProcessNode {
                id: format!("process {unique}"),
                label: "process".into(),
                process_type: "intra_community".into(),
                step_count: 0,
                entry_point_id: String::new(),
                terminal_id: String::new(),
                communities: vec![],
                project_id: Some(project.id),
            },
            other_note: Note::new(
                Some(project.id),
                NoteType::Tip,
                "another note".into(),
                "test".into(),
            ),
            project,
            workspace,
            protocol,
            state,
        }
    }

    pub async fn create(&self, store: &dyn GraphStore) {
        store.create_project(&self.project).await.unwrap();
        for kind in KINDS.iter().rev() {
            self.create_one(store, kind).await;
        }
    }

    /// Creates the entity of this kind, under the identifier it has here.
    pub async fn create_one(&self, store: &dyn GraphStore, kind: &EntityType) {
        let (project, plan) = (self.project.id, self.plan.id);
        let created = match kind {
            EntityType::Step => store.create_step(self.task.id, &self.step).await,
            EntityType::Decision => {
                let of_project = Some(project);
                store
                    .create_decision_global(&self.decision, of_project)
                    .await
            }
            EntityType::Task => store.create_task(plan, &self.task).await,
            EntityType::Constraint => store.create_constraint(plan, &self.constraint).await,
            EntityType::Plan => store.create_plan(&self.plan).await,
            EntityType::Commit => store.create_commit(&self.commit).await,
            EntityType::Release => store.create_release(&self.release).await,
            EntityType::Milestone => store.create_milestone(&self.milestone).await,
            EntityType::WorkspaceMilestone => {
                let milestone = &self.workspace_milestone;
                store.create_workspace_milestone(milestone).await
            }
            EntityType::Resource => store.create_resource(&self.resource).await,
            EntityType::Component => store.create_component(&self.component).await,
            EntityType::Workspace => store.create_workspace(&self.workspace).await,
            EntityType::FeatureGraph => store.create_feature_graph(&self.feature_graph).await,
            EntityType::Skill => store.create_skill(&self.skill).await,
            EntityType::ProtocolRun => store.create_protocol_run(&self.run).await,
            EntityType::ProtocolState => store.upsert_protocol_state(&self.state).await,
            EntityType::Protocol => store.upsert_protocol(&self.protocol).await,
            EntityType::ChatSession => store.create_chat_session(&self.session).await,
            EntityType::Document => store.create_document(&self.document, &[]).await,
            EntityType::Process => {
                let process = std::slice::from_ref(&self.process);
                store.batch_upsert_processes(process).await
            }
            EntityType::Note => store.create_note(&self.other_note).await,
            _ => panic!("no {kind} here"),
        };
        created.unwrap_or_else(|e| panic!("{kind}: {e:#}"));
    }

    /// Deletes the entity of this kind, and what hangs from it.
    pub async fn delete_one(
        &self,
        store: &dyn GraphStore,
        kind: &EntityType,
    ) -> anyhow::Result<()> {
        match kind {
            EntityType::Step => store.delete_step(self.step.id).await,
            EntityType::Decision => store.delete_decision(self.decision.id).await,
            EntityType::Task => store.delete_task(self.task.id).await.map(|_| ()),
            EntityType::Constraint => store.delete_constraint(self.constraint.id).await,
            EntityType::Plan => store.delete_plan(self.plan.id).await,
            EntityType::Commit => store.delete_commit(&self.commit.hash).await,
            EntityType::Release => store.delete_release(self.release.id).await,
            EntityType::Milestone => store.delete_milestone(self.milestone.id).await,
            EntityType::WorkspaceMilestone => {
                let id = self.workspace_milestone.id;
                store.delete_workspace_milestone(id).await
            }
            EntityType::Resource => store.delete_resource(self.resource.id).await,
            EntityType::Component => store.delete_component(self.component.id).await,
            EntityType::Workspace => store.delete_workspace(self.workspace.id).await,
            EntityType::FeatureGraph => {
                let id = self.feature_graph.id;
                store.delete_feature_graph(id).await.map(|_| ())
            }
            EntityType::Skill => store.delete_skill(self.skill.id).await.map(|_| ()),
            EntityType::ProtocolRun => store.delete_protocol_run(self.run.id).await.map(|_| ()),
            EntityType::ProtocolState => {
                store.delete_protocol_state(self.state.id).await.map(|_| ())
            }
            EntityType::Protocol => store.delete_protocol(self.protocol.id).await.map(|_| ()),
            EntityType::ChatSession => store.delete_chat_session(self.session.id).await.map(|_| ()),
            EntityType::Document => store.delete_document(self.document.id).await.map(|_| ()),
            EntityType::Process => {
                let of_project = store.delete_project_processes(self.project.id).await;
                of_project.map(|_| ())
            }
            EntityType::Note => store.delete_note(self.other_note.id).await.map(|_| ()),
            _ => panic!("no {kind} here"),
        }
    }

    /// Deletes everything.
    pub async fn remove(&self, store: &dyn GraphStore) {
        for kind in &KINDS {
            self.delete_one(store, kind).await.unwrap();
        }
        let project = &self.project;
        store.delete_project(project.id, &project.name).await.ok();
    }

    pub fn id(&self, kind: &EntityType) -> String {
        let id = match kind {
            EntityType::Project => self.project.id,
            EntityType::Step => self.step.id,
            EntityType::Decision => self.decision.id,
            EntityType::Task => self.task.id,
            EntityType::Constraint => self.constraint.id,
            EntityType::Plan => self.plan.id,
            EntityType::Commit => return self.commit.hash.clone(),
            EntityType::Release => self.release.id,
            EntityType::Milestone => self.milestone.id,
            EntityType::WorkspaceMilestone => self.workspace_milestone.id,
            EntityType::Resource => self.resource.id,
            EntityType::Component => self.component.id,
            EntityType::Workspace => self.workspace.id,
            EntityType::FeatureGraph => self.feature_graph.id,
            EntityType::Skill => self.skill.id,
            EntityType::ProtocolRun => self.run.id,
            EntityType::ProtocolState => self.state.id,
            EntityType::Protocol => self.protocol.id,
            EntityType::ChatSession => self.session.id,
            EntityType::Document => self.document.id,
            EntityType::Process => return self.process.id.clone(),
            EntityType::Note => self.other_note.id,
            _ => panic!("no {kind} here"),
        };
        id.to_string()
    }
}
