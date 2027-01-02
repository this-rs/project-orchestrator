//! The sweeps of the conversations that an operator runs, on every store that keeps them. They write on
//! every session of the base, so nothing else may use it meanwhile.
use chrono::Utc;
use project_orchestrator::chat::anchor::{
    AnchorActor, AnchorOp, AnchorRole, AnchorTargetType, NewAnchor,
};
use project_orchestrator::chat::types::SpawnedBy;
use project_orchestrator::neo4j::models::{ChatSessionNode, ProjectNode};
use project_orchestrator::neo4j::GraphStore;
use serde_json::json;
use uuid::Uuid;

use super::code_graph::a_project;

/// A project; two sessions that carry its slug, one that carries the slug of no project; and a session
/// written before the one that it says it was started from.
pub struct Swept {
    pub project: ProjectNode,
    pub session: Uuid,
    pub changed: Uuid,
    pub lost: Uuid,
    pub parent: Uuid,
    pub child: Uuid,
}

fn a_session(id: Uuid, slug: Option<&str>, spawned_by: Option<&SpawnedBy>) -> ChatSessionNode {
    serde_json::from_value(json!({
        "id": id,
        "cwd": "/tmp",
        "model": "m",
        "project_slug": slug,
        "spawned_by": spawned_by.map(SpawnedBy::to_json_string),
        "created_at": Utc::now(),
        "updated_at": Utc::now(),
    }))
    .unwrap()
}

impl Swept {
    pub async fn write(store: &dyn GraphStore) -> Self {
        let [session, changed, lost, parent, child] = [(); 5].map(|_| Uuid::new_v4());
        let project = a_project(&format!("swept-{session}"), "/swept");
        store.create_project(&project).await.unwrap();
        let nobodys = format!("of-nobody-{lost}");
        let from = SpawnedBy::Conversation {
            parent_session_id: parent,
            tool_use_id: None,
        };
        for one in [
            a_session(session, Some(&project.slug), None),
            a_session(changed, Some(&project.slug), None),
            a_session(lost, Some(&nobodys), None),
            a_session(child, None, Some(&from)),
            a_session(parent, None, None),
        ] {
            store.create_chat_session(&one).await.unwrap();
        }
        Self {
            project,
            session,
            changed,
            lost,
            parent,
            child,
        }
    }

    pub async fn delete(self, store: &dyn GraphStore) {
        for id in [
            self.child,
            self.parent,
            self.lost,
            self.changed,
            self.session,
        ] {
            assert!(store.delete_chat_session(id).await.unwrap());
        }
        let (id, name) = (self.project.id, &self.project.name);
        store.delete_project(id, name).await.unwrap();
    }
}

/// Each sweep finds what is here, once: a second one has nothing left to do.
pub async fn the_sweeps_reach_every_session(store: &dyn GraphStore) {
    let world = Swept::write(store).await;

    let first = store.backfill_project_anchors().await.unwrap();
    assert!(
        first.created >= 1 && first.skipped_unresolved >= 1,
        "{first:?}"
    );
    let anchors = store.list_session_anchors(world.session).await.unwrap();
    assert_eq!(anchors.len(), 1);
    assert!(anchors[0].inferred && anchors[0].by == AnchorActor::System);
    assert_eq!(anchors[0].target_id, world.project.id.to_string());
    let second = store.backfill_project_anchors().await.unwrap();
    assert_eq!(second.created, 0, "{second:?}");
    assert!(second.already_present >= 1, "{second:?}");
    assert_eq!(
        store.list_session_anchors(world.session).await.unwrap(),
        anchors
    );
    let journal = store.list_anchor_events(world.session).await.unwrap();
    assert_eq!(journal.len(), 1);
    let lost = store.list_session_anchors(world.lost).await.unwrap();
    assert!(lost.is_empty());

    assert!(store.backfill_spawned_by_edges().await.unwrap() >= 1);
    let of_parent = world.parent.to_string();
    let tree = store.get_session_tree(&of_parent).await.unwrap();
    let tree: Vec<String> = tree.into_iter().map(|one| one.session_id).collect();
    assert_eq!(tree, [of_parent, world.child.to_string()]);
    assert_eq!(store.backfill_spawned_by_edges().await.unwrap(), 0);

    // What someone anchored, or changed since, stays.
    let theirs = NewAnchor::new(
        AnchorTargetType::Project,
        world.project.id.to_string(),
        [AnchorRole::Mention],
        AnchorActor::User,
        "somebody",
    );
    let theirs = AnchorOp::Add(theirs);
    store.apply_anchor_op(world.lost, theirs).await.unwrap();
    let swept = store.list_session_anchors(world.changed).await.unwrap();
    let change = AnchorOp::Promote {
        anchor_id: swept[0].id,
        role: AnchorRole::Mention,
        expected_version: 1,
        by: AnchorActor::User,
        actor: "somebody".into(),
    };
    store.apply_anchor_op(world.changed, change).await.unwrap();
    assert!(store.revert_inferred_anchors().await.unwrap() >= 1);
    let left = store.list_session_anchors(world.session).await.unwrap();
    assert!(left.is_empty());
    let journal = store.list_anchor_events(world.session).await.unwrap();
    assert!(journal.is_empty());
    for (session, events) in [(world.lost, 1), (world.changed, 2)] {
        let left = store.list_session_anchors(session).await.unwrap();
        assert_eq!(left.len(), 1);
        let journal = store.list_anchor_events(session).await.unwrap();
        assert_eq!(journal.len(), events);
    }
    assert_eq!(store.revert_inferred_anchors().await.unwrap(), 0);
    assert!(store
        .get_chat_session(world.session)
        .await
        .unwrap()
        .is_some());
    world.delete(store).await;
}
