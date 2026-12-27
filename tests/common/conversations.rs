//! What a store keeps of a conversation, on any backend: what it is told once it is open, what it was
//! started from, its events, its anchors, its segments, and the settings of the models.

use std::collections::HashMap;

use chrono::{DateTime, Duration, SubsecRound, TimeZone, Utc};
use project_orchestrator::chat::anchor::*;
use project_orchestrator::chat::provider::cognitive::segment::{Boundary, Segment};
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::GraphStore;
use serde_json::json;
use uuid::Uuid;

use super::knowledge::a_session;

fn at(seconds: i64) -> DateTime<Utc> {
    Utc.timestamp_opt(1_700_000_000 + seconds, 0).unwrap()
}

async fn opened(store: &dyn GraphStore, seconds: i64, spawned_by: Option<String>) -> Uuid {
    let mut session = a_session(None, "opened", seconds);
    session.spawned_by = spawned_by;
    store.create_chat_session(&session).await.unwrap();
    session.id
}

async fn closed(store: &dyn GraphStore, sessions: &[Uuid]) {
    for id in sessions {
        assert!(store.delete_chat_session(*id).await.unwrap());
    }
}

/// The conversations of a project, or of the projects of a workspace, the last one touched first. One that
/// another started is told only when it is asked for.
pub async fn check_the_conversations_of_a_project(store: &dyn GraphStore) {
    let id = Uuid::new_v4();
    let workspace = WorkspaceNode {
        id,
        name: format!("talks {id}"),
        slug: format!("talks-{id}"),
        description: None,
        created_at: at(0),
        updated_at: None,
        metadata: json!({}),
    };
    store.create_workspace(&workspace).await.unwrap();
    let projects = ["in", "out"].map(|name| {
        let project = json!({"id": Uuid::new_v4(), "name": format!("{name} {id}"),
                             "slug": format!("{name}-{id}"), "root_path": "", "created_at": at(0)});
        serde_json::from_value::<ProjectNode>(project).unwrap()
    });
    for project in &projects {
        store.create_project(project).await.unwrap();
    }
    let added = store.add_project_to_workspace(id, projects[0].id);
    added.await.unwrap();
    let rows = store.list_project_workspace_rows().await.unwrap();
    let mut rows = rows
        .into_iter()
        .filter(|r| projects.iter().any(|p| p.id == r.project_id));
    let row = rows.next().unwrap();
    let told = (
        row.project_id,
        row.project_slug,
        row.workspace_id,
        row.workspace_slug,
    );
    let slug = &projects[0].slug;
    assert_eq!(
        told,
        (projects[0].id, slug.clone(), id, workspace.slug.clone())
    );
    assert!(rows.next().is_none(), "the other project has no workspace");

    let mut sessions = [
        a_session(Some(slug), "of the project", 1),
        a_session(Some(slug), "says who started it", 5),
        a_session(Some(slug), "linked to who started it", 4),
        a_session(None, "of the workspace", 2),
        a_session(Some(&projects[1].slug), "of the other", 3),
        a_session(Some(slug), "a twin", 0),
        a_session(Some(slug), "a twin", 0),
    ];
    sessions[1].spawned_by = Some(json!({"type": "runner", "run_id": id}).to_string());
    sessions[3].workspace_slug = Some(workspace.slug.clone());
    if sessions[5].id < sessions[6].id {
        sessions.swap(5, 6);
    }
    for session in &sessions {
        store.create_chat_session(session).await.unwrap();
    }
    let (child, parent) = (sessions[2].id.to_string(), sessions[0].id.to_string());
    store
        .create_spawned_by_relation(&child, &parent, "conversation", None, None)
        .await
        .unwrap();
    let list = |project: Option<&'static str>, limit, offset, detached| {
        let slug = project.map(|name| format!("{name}-{id}"));
        let workspace = project.is_none().then(|| workspace.slug.clone());
        let sessions = &sessions;
        async move {
            let (told, total) = store
                .list_chat_sessions(
                    slug.as_deref(),
                    workspace.as_deref(),
                    limit,
                    offset,
                    detached,
                )
                .await
                .unwrap();
            let place = |s: &ChatSessionNode| sessions.iter().position(|mine| mine == s);
            let told = told.iter().map(|s| place(s).expect("as it was written"));
            (told.collect::<Vec<_>>(), total)
        }
    };
    assert_eq!(list(Some("in"), 10, 0, false).await, (vec![0, 5, 6], 3));
    assert_eq!(
        list(Some("in"), 10, 0, true).await,
        (vec![1, 2, 0, 5, 6], 5)
    );
    assert_eq!(list(Some("in"), 2, 1, true).await, (vec![2, 0], 5));
    assert_eq!(list(None, 10, 0, false).await, (vec![3, 0, 5, 6], 4));
    assert_eq!(list(None, 10, 0, true).await, (vec![1, 2, 3, 0, 5, 6], 6));
    assert_eq!(list(Some("out"), 10, 0, false).await, (vec![4], 1));
    assert_eq!(list(Some("nowhere"), 10, 0, true).await, (vec![], 0));

    closed(store, &sessions.map(|s| s.id)).await;
    for project in &projects {
        let deleted = store.delete_project(project.id, &project.name);
        deleted.await.unwrap();
    }
    store.delete_workspace(id).await.unwrap();
}

/// What is told to a conversation changes that and nothing else, and dates it. One that is not there is
/// told nothing.
pub async fn check_a_conversation_keeps_what_it_is_told(store: &dyn GraphStore) {
    let begun = Utc::now() - Duration::minutes(1);
    let nobody = Uuid::new_v4();
    // Each time, a conversation of 2023, what is told to it, then what it must read.
    let fresh = |change: fn(&mut ChatSessionNode)| async move {
        let mut session = a_session(None, "a title", 0);
        change(&mut session);
        store.create_chat_session(&session).await.unwrap();
        session
    };
    let reads = |mut wanted: ChatSessionNode, dated: bool| async move {
        let read = store.get_chat_session(wanted.id).await.unwrap().unwrap();
        assert_eq!(read.updated_at > begun, dated, "{read:?}");
        wanted.updated_at = read.updated_at;
        assert_eq!(read, wanted);
        closed(store, &[wanted.id]).await;
    };
    let text = |s: &str| Some(s.to_string());

    // What a turn leaves: a whole number is still a cost, and what is not a number is not one.
    let mut s = fresh(|_| ()).await;
    let told = (text("cli"), text("named"), text("talk"), text("first"));
    let updated = store
        .update_chat_session(s.id, told.0, told.1, Some(3), Some(5.0), told.2, told.3)
        .await
        .unwrap()
        .unwrap();
    s.cli_session_id = text("cli");
    s.title = text("named");
    (s.message_count, s.total_cost_usd) = (3, Some(5.0));
    s.conversation_id = text("talk");
    s.preview = text("first");
    s.updated_at = updated.updated_at;
    assert_eq!(updated, s);
    let not_a_number = Some(f64::NAN);
    let updated = store
        .update_chat_session(s.id, None, text(""), None, not_a_number, None, None)
        .await
        .unwrap();
    s.title = None;
    s.updated_at = updated.unwrap().updated_at;
    reads(s, true).await;
    let updated = store.update_chat_session(nobody, None, text("t"), None, None, None, None);
    assert!(updated.await.unwrap().is_none());

    let mut s = fresh(|_| ()).await;
    store
        .update_chat_session_permission_mode(s.id, "plan")
        .await
        .unwrap();
    store
        .update_chat_session_model(s.id, "another")
        .await
        .unwrap();
    store
        .update_chat_session_file_scope_lifted(s.id, true)
        .await
        .unwrap();
    s.permission_mode = text("plan");
    s.model = "another".to_string();
    s.file_scope_lifted = true;
    reads(s, true).await;
    store
        .update_chat_session_permission_mode(nobody, "plan")
        .await
        .unwrap();
    store.update_chat_session_model(nobody, "m").await.unwrap();
    store
        .update_chat_session_file_scope_lifted(nobody, true)
        .await
        .unwrap();

    // The first project, the first person: neither is taken from the conversation after.
    let mut s = fresh(|s| s.project_slug = Some("  ".to_string())).await;
    let bound = |slug: &'static str| store.bind_chat_session_project(s.id, slug);
    assert!(bound("mine").await.unwrap());
    assert!(!bound("theirs").await.unwrap());
    let owned = |by: &'static str| store.update_chat_session_owner(s.id, by);
    assert!(owned(" me ").await.unwrap());
    assert!(!owned("you").await.unwrap());
    assert!(owned("  ").await.is_err());
    s.project_slug = text("mine");
    s.owner = text("me");
    reads(s, true).await;
    assert!(!store
        .bind_chat_session_project(nobody, "mine")
        .await
        .unwrap());
    assert!(!store.update_chat_session_owner(nobody, "me").await.unwrap());

    // What its children cost is not its own cost.
    let s = fresh(|_| ()).await;
    for (more, total) in [(0.25, 0.25), (0.5, 0.75), (-1.0, 0.75), (f64::NAN, 0.75)] {
        let told = store.add_chat_session_children_cost(s.id, more).await;
        assert_eq!(told.unwrap(), total);
    }
    let cost = |id| store.get_chat_session_children_cost(id);
    assert_eq!(cost(s.id).await.unwrap(), 0.75);
    reads(s, false).await;
    let told = store.add_chat_session_children_cost(nobody, 1.0).await;
    assert_eq!((told.unwrap(), cost(nobody).await.unwrap()), (0.0, 0.0));

    let s = fresh(|_| ()).await;
    let fingerprint = |id| store.get_chat_session_fingerprint(id);
    assert_eq!(fingerprint(s.id).await.unwrap(), None);
    for (told, read) in [
        ("{}", text("{}")),
        ("", None),
        ("{\"a\":1}", text("{\"a\":1}")),
    ] {
        store
            .set_chat_session_fingerprint(s.id, told)
            .await
            .unwrap();
        assert_eq!(fingerprint(s.id).await.unwrap(), read);
    }
    reads(s, true).await;
    store
        .set_chat_session_fingerprint(nobody, "{}")
        .await
        .unwrap();
    assert_eq!(fingerprint(nobody).await.unwrap(), None);

    // A shell is at home until it is seen elsewhere, and is never told to be back.
    let s = fresh(|_| ()).await;
    let moved = |id| store.get_chat_session_shell_moved(id);
    assert_eq!(moved(s.id).await.unwrap(), Some(false));
    store.set_chat_session_shell_moved(s.id).await.unwrap();
    assert_eq!(moved(s.id).await.unwrap(), Some(true));
    reads(s, false).await;
    store.set_chat_session_shell_moved(nobody).await.unwrap();
    assert_eq!(moved(nobody).await.unwrap(), None);

    let mut s = fresh(|_| ()).await;
    let routed = |id, mode, pool, by| store.update_chat_session_routing(id, mode, pool, by);
    assert!(routed(s.id, Some("full"), Some("[]"), Some("a rule"))
        .await
        .unwrap());
    assert!(routed(s.id, Some("mixed"), None, Some("person"))
        .await
        .unwrap());
    s.routing_mode = text("mixed");
    s.routed_by = text("person");
    reads(s, true).await;
    assert!(!routed(nobody, Some("full"), None, None).await.unwrap());

    // What the engine reports when it opens: what is not told stays.
    let resumable = |s: &mut ChatSessionNode| {
        s.cli_session_id = Some("cli".to_string());
        s.capabilities = Some("{}".to_string());
        s.resume_token = Some("token".to_string());
        s.routed_by = Some("default".to_string());
        s.engine = Some("legacy".to_string());
    };
    let mut s = fresh(resumable).await;
    let reported = |id, able, token| store.update_chat_session_harness(id, able, token);
    reported(s.id, Some("{\"b\":2}"), None).await.unwrap();
    reported(s.id, None, Some("")).await.unwrap();
    s.capabilities = text("{\"b\":2}");
    s.resume_token = None;
    reads(s, true).await;
    reported(nobody, Some("{}"), None).await.unwrap();

    // Another provider takes nothing of the first one, which comes back whole when the other fails.
    let mut s = fresh(resumable).await;
    let before = s.clone();
    let taken =
        |id| store.update_chat_session_provider(id, "other", "its model", "person", "agent");
    assert!(taken(s.id).await.unwrap());
    s.provider_id = text("other");
    s.model = "its model".to_string();
    s.routed_by = text("person");
    s.engine = text("agent");
    (s.resume_token, s.capabilities, s.cli_session_id) = (None, None, None);
    let read = store.get_chat_session(s.id).await.unwrap().unwrap();
    s.updated_at = read.updated_at;
    assert_eq!(read, s);
    let back = store.restore_chat_session_provider(&before, "first").await;
    assert!(back.unwrap());
    let first = ChatSessionNode {
        provider_id: text("first"),
        ..before.clone()
    };
    reads(first, true).await;
    assert!(!taken(nobody).await.unwrap());
    let gone = store.restore_chat_session_provider(&before, "first").await;
    assert!(!gone.unwrap());
}

/// The children of a conversation, its tree and its root follow the links between conversations. What a
/// conversation says of its origin makes it a child only where it has no link, and never a branch.
pub async fn check_the_lineage_of_a_conversation(store: &dyn GraphStore) {
    let says = |parent: Uuid| {
        let origin = json!({"type": "conversation", "parent_session_id": parent});
        Some(origin.to_string())
    };
    let root = opened(store, 0, None).await;
    let late = Uuid::new_v4();
    // It names a conversation that opens after it: no link.
    let orphan = opened(store, 1, says(late)).await;
    let mut parent = a_session(None, "late", 2);
    parent.id = late;
    store.create_chat_session(&parent).await.unwrap();
    // It says nothing of its origin: only a link tells it.
    let linked = opened(store, 4, None).await;
    let named = opened(store, 3, says(root)).await;
    let grandchild = opened(store, 5, says(linked)).await;
    let (run, task) = (Uuid::new_v4(), Uuid::new_v4());
    let link = |child: Uuid, parent: Uuid, kind: &'static str, run, task| async move {
        let (child, parent) = (child.to_string(), parent.to_string());
        let linked = store.create_spawned_by_relation(&child, &parent, kind, run, task);
        linked.await.unwrap();
    };
    link(linked, root, "pipeline", Some(run), Some(task)).await;
    // A run is told once: what comes after without one does not take it away.
    link(linked, root, "conversation", None, None).await;
    // Nobody to link.
    link(Uuid::new_v4(), root, "conversation", None, None).await;

    let children = |of: Uuid| async move {
        let children = store.get_session_children(of).await.unwrap();
        children.iter().map(|s| s.id).collect::<Vec<_>>()
    };
    assert_eq!(children(root).await, [named, linked]);
    assert_eq!(children(linked).await, [grandchild]);
    assert_eq!(children(late).await, [orphan]);
    assert!(children(Uuid::new_v4()).await.is_empty());
    let nobody = Uuid::new_v4();
    let asked = [root, linked, late, orphan, nobody];
    let many = store.count_session_children(&asked).await.unwrap();
    assert_eq!(many, HashMap::from([(root, 2), (linked, 1), (late, 1)]));
    assert!(store.count_session_children(&[]).await.unwrap().is_empty());

    let tree = |of: Uuid| async move {
        let nodes = store.get_session_tree(&of.to_string()).await.unwrap();
        let told = |n: SessionTreeNode| {
            let parent = n.parent_session_id;
            (
                n.depth,
                n.session_id,
                parent,
                n.spawn_type,
                n.run_id,
                n.task_id,
                n.created_at,
            )
        };
        nodes.into_iter().map(told).collect::<Vec<_>>()
    };
    let (r, l) = (Some(root.to_string()), Some(linked.to_string()));
    let pipeline = Some("pipeline".to_string());
    let whole = [
        (0, root.to_string(), None, None, None, None, Some(at(0))),
        (
            1,
            named.to_string(),
            r.clone(),
            None,
            None,
            None,
            Some(at(3)),
        ),
        (
            1,
            linked.to_string(),
            r,
            pipeline,
            Some(run),
            Some(task),
            Some(at(4)),
        ),
        (2, grandchild.to_string(), l, None, None, None, Some(at(5))),
    ];
    assert_eq!(tree(root).await, whole);
    assert_eq!(
        tree(late).await.len(),
        1,
        "it says that it is a child: no branch"
    );
    assert!(tree(Uuid::new_v4()).await.is_empty());

    let root_of = |of: Uuid| async move { store.get_session_root(&of.to_string()).await.unwrap() };
    assert_eq!(root_of(grandchild).await, Some(root.to_string()));
    assert_eq!(root_of(root).await, Some(root.to_string()));
    assert_eq!(root_of(orphan).await, Some(orphan.to_string()));
    assert_eq!(root_of(Uuid::new_v4()).await, None);

    // The tree is cut where a conversation goes.
    closed(store, &[linked]).await;
    assert_eq!(children(root).await, [named]);
    assert!(children(linked).await.is_empty());
    assert_eq!(root_of(grandchild).await, Some(grandchild.to_string()));
    closed(store, &[root, late, orphan, named, grandchild]).await;
}

/// The root of a conversation is at most ten links above it, its tree at most ten below.
pub async fn check_a_lineage_is_followed_ten_links_away(store: &dyn GraphStore) {
    let mut line = vec![opened(store, 0, None).await];
    for link in 1..=11 {
        let parent = json!({"type": "conversation", "parent_session_id": line[link - 1]});
        line.push(opened(store, link as i64, Some(parent.to_string())).await);
    }
    let root_of = |of: Uuid| async move { store.get_session_root(&of.to_string()).await.unwrap() };
    assert_eq!(root_of(line[10]).await, Some(line[0].to_string()));
    assert_eq!(root_of(line[11]).await, None);
    let tree = store.get_session_tree(&line[0].to_string()).await.unwrap();
    let depths: Vec<u32> = tree.iter().map(|n| n.depth).collect();
    assert_eq!(depths, (0..=10).collect::<Vec<u32>>());
    closed(store, &line).await;
}

/// The conversations of a run are those that a link gives to it, or else those that say so.
pub async fn check_the_conversations_of_a_run(store: &dyn GraphStore) {
    let (linked_run, said_run, task) = (Uuid::new_v4(), Uuid::new_v4(), Uuid::new_v4());
    let says =
        |run: Uuid| Some(json!({"type": "runner", "run_id": run, "task_id": task}).to_string());
    let parent = opened(store, 0, None).await;
    let second = opened(store, 3, None).await;
    let first = opened(store, 2, None).await;
    let only_says = opened(store, 1, says(linked_run)).await;
    let said = opened(store, 4, says(said_run)).await;
    for (child, task) in [(first, Some(task)), (second, None)] {
        let (child, parent) = (child.to_string(), parent.to_string());
        store
            .create_spawned_by_relation(&child, &parent, "pipeline", Some(linked_run), task)
            .await
            .unwrap();
    }
    let of = |run| async move {
        let told = store.get_run_sessions(run).await.unwrap();
        serde_json::to_value(told).unwrap()
    };
    let session = |id: Uuid, kind: &str, task: Option<Uuid>, seconds| {
        json!({"session_id": id, "title": "opened", "model": "m", "spawn_type": kind,
               "task_id": task, "created_at": at(seconds)})
    };
    let linked = [
        session(first, "pipeline", Some(task), 2),
        session(second, "pipeline", None, 3),
    ];
    assert_eq!(of(linked_run).await, json!(linked));
    assert_eq!(
        of(said_run).await,
        json!([session(said, "runner", Some(task), 4)])
    );
    assert_eq!(of(Uuid::new_v4()).await, json!([]));
    closed(store, &[parent, first, second, only_says, said]).await;
}

/// The events of a conversation are read in their order, from anywhere in it. Of several conversations,
/// what waits for a person is read at once, and what the person wrote is not told.
pub async fn check_the_events_of_a_conversation(store: &dyn GraphStore) {
    let mut ids = [Uuid::new_v4(), Uuid::new_v4()];
    ids.sort_by_key(Uuid::to_string);
    for id in ids {
        let mut session = a_session(None, "eventful", 0);
        session.id = id;
        store.create_chat_session(&session).await.unwrap();
    }
    let event = |session_id: Uuid, seq: i64, event_type: &str| ChatEventRecord {
        id: Uuid::new_v4(),
        session_id,
        seq,
        event_type: event_type.to_string(),
        data: json!({"n": seq, "é": "…"}).to_string(),
        created_at: at(100 - seq),
    };
    let kinds = [
        "user_message",
        "assistant_text",
        "permission_request",
        "permission_decision",
        "ask_user_question",
        "input_request",
        "session_error",
        "result",
    ];
    let events: Vec<_> = (1..).zip(kinds).map(|(n, k)| event(ids[0], n, k)).collect();
    let other = [event(ids[1], 7, "permission_request")];
    // Written in any order, in two writes.
    let mut shuffled = events.clone();
    shuffled.reverse();
    let last = shuffled.split_off(5);
    for events in [shuffled, last, other.to_vec(), vec![]] {
        let session = events.first().map_or(ids[0], |e| e.session_id);
        store.store_chat_events(session, events).await.unwrap();
    }
    let told = |events: Vec<ChatEventRecord>| serde_json::to_value(events).unwrap();
    let wanted = |events: &[ChatEventRecord]| serde_json::to_value(events).unwrap();
    let after = |seq, limit| store.get_chat_events(ids[0], seq, limit);
    assert_eq!(told(after(0, 100).await.unwrap()), wanted(&events));
    assert_eq!(told(after(3, 2).await.unwrap()), wanted(&events[3..5]));
    assert!(after(8, 100).await.unwrap().is_empty());
    let page = |offset, limit| store.get_chat_events_paginated(ids[0], offset, limit);
    assert_eq!(told(page(0, 3).await.unwrap()), wanted(&events[..3]));
    assert_eq!(told(page(6, 5).await.unwrap()), wanted(&events[6..]));
    assert!(page(8, 5).await.unwrap().is_empty());
    assert_eq!(store.count_chat_events(ids[0]).await.unwrap(), 8);
    assert_eq!(store.get_latest_chat_event_seq(ids[0]).await.unwrap(), 8);
    assert_eq!(store.get_latest_chat_event_seq(ids[1]).await.unwrap(), 7);

    let mut waiting: Vec<ChatEventRecord> = [0, 2, 3, 4, 6].map(|n| events[n].clone()).to_vec();
    waiting[0].data = String::new();
    waiting.extend(other);
    let nobody = Uuid::new_v4();
    let read = store.get_attention_events(&[ids[1], nobody, ids[0]]).await;
    assert_eq!(told(read.unwrap()), wanted(&waiting));
    assert!(store.get_attention_events(&[]).await.unwrap().is_empty());
    let ends = |session| store.get_turn_results(session);
    assert_eq!(told(ends(ids[0]).await.unwrap()), wanted(&events[7..]));
    assert!(ends(ids[1]).await.unwrap().is_empty());
    assert!(ends(nobody).await.unwrap().is_empty());

    // Nothing is kept for a conversation that is not there.
    let lost = store.store_chat_events(nobody, vec![event(nobody, 1, "result")]);
    lost.await.unwrap();
    assert_eq!(store.count_chat_events(nobody).await.unwrap(), 0);
    assert_eq!(store.get_latest_chat_event_seq(nobody).await.unwrap(), 0);

    store.delete_chat_events(ids[0]).await.unwrap();
    assert_eq!(store.count_chat_events(ids[0]).await.unwrap(), 0);
    assert_eq!(store.count_chat_events(ids[1]).await.unwrap(), 1);
    store.delete_chat_events(ids[1]).await.unwrap();
    closed(store, &ids).await;
}

/// The anchors of a conversation change under the version that was read. An entity tells who is anchored
/// on it, page by page.
pub async fn check_the_anchors_of_a_conversation(store: &dyn GraphStore) {
    let file = format!("src/{}.rs", Uuid::new_v4());
    let on = |target: &str, role| {
        let by = AnchorActor::User;
        AnchorOp::Add(NewAnchor::new(
            AnchorTargetType::File,
            target,
            [role],
            by,
            "me",
        ))
    };
    let mut sessions = Vec::new();
    for n in 0..3 {
        sessions.push(opened(store, n, None).await);
    }
    let session = sessions[0];
    let set = |of| store.get_anchor_set(of);
    let empty = set(session).await.unwrap().unwrap();
    assert_eq!((empty.version, empty.anchors.len()), (0, 0));
    assert!(set(Uuid::new_v4()).await.unwrap().is_none());

    let first = store
        .apply_anchor_op_if(session, on(&file, AnchorRole::Focus), Some(0))
        .await
        .unwrap();
    assert_eq!(first.version, 1);
    let late = store.apply_anchor_op_if(session, on("late", AnchorRole::Mention), Some(0));
    let refused = late.await.unwrap_err();
    assert_eq!(
        refused.downcast_ref::<AnchorError>(),
        Some(&AnchorError::SetVersionConflict {
            expected: 0,
            actual: 1
        })
    );
    let second = store
        .apply_anchor_op_if(session, on("other", AnchorRole::Mention), None)
        .await
        .unwrap();
    assert_eq!(second.version, 2);
    // Neo4j keeps their dates to the microsecond.
    let kept = |anchors: &[Anchor]| -> Vec<Anchor> {
        let to_the_micro = |a: &Anchor| Anchor {
            created_at: a.created_at.trunc_subsecs(6),
            updated_at: a.updated_at.trunc_subsecs(6),
            ..a.clone()
        };
        anchors.iter().map(to_the_micro).collect()
    };
    let now = set(session).await.unwrap().unwrap();
    let mut there = vec![first.change.anchor, second.change.anchor];
    assert_eq!((now.version, kept(&now.anchors)), (2, kept(&there)));

    // Whatever changes it, the set has its next version, and the journal its next entry.
    let (anchor_id, by, actor) = (there[1].id, AnchorActor::User, "me".to_string());
    let focus = AnchorOp::Promote {
        anchor_id,
        role: AnchorRole::Focus,
        expected_version: 1,
        by,
        actor: actor.clone(),
    };
    let promoted = store.apply_anchor_op_if(session, focus, Some(2));
    assert_eq!(promoted.await.unwrap().version, 3);
    let gone = AnchorOp::Remove {
        anchor_id,
        expected_version: 2,
        by,
        actor,
    };
    let removed = store.apply_anchor_op_if(session, gone, None);
    assert_eq!(removed.await.unwrap().version, 4);
    let journal = store.list_anchor_events(session).await.unwrap();
    let ranks: Vec<_> = journal.iter().map(|it| it.seq).collect();
    assert_eq!(ranks, [1, 2, 3, 4]);

    there.truncate(1);
    for id in &sessions[1..] {
        let added = store.apply_anchor_op_if(*id, on(&file, AnchorRole::Focus), None);
        there.push(added.await.unwrap().change.anchor);
    }
    there.sort_by_key(|a| a.id.to_string());
    let page = |state, limit, cursor: Option<String>| {
        let file = file.clone();
        async move {
            let kind = AnchorTargetType::File;
            let page = store.list_sessions_for_target(kind, &file, state, limit, cursor.as_deref());
            page.await.unwrap()
        }
    };
    let begin = page(None, 2, None).await;
    assert_eq!(kept(&begin.items), kept(&there[..2]));
    let end = page(None, 2, begin.next_cursor).await;
    assert_eq!(
        (kept(&end.items), end.next_cursor),
        (kept(&there[2..]), None)
    );
    let gone = store.set_anchor_state(
        there[1].session_id,
        there[1].id,
        AnchorState::Dangling,
        None,
        AnchorActor::System,
        "me",
    );
    gone.await.unwrap();
    let live = page(Some(AnchorState::Live), 10, None).await;
    let left = [there[0].id, there[2].id];
    assert_eq!(live.items.iter().map(|a| a.id).collect::<Vec<_>>(), left);
    assert_eq!(
        page(Some(AnchorState::Dangling), 10, None)
            .await
            .items
            .len(),
        1
    );
    closed(store, &sessions).await;
    assert!(page(None, 10, None).await.items.is_empty());
}

/// Where a task ran is told in its order, to the microsecond, whether the task is there or not.
pub async fn check_where_a_task_ran(store: &dyn GraphStore) {
    let (task, plan) = (Uuid::new_v4(), Uuid::new_v4());
    let event = |kind, micros: i64, full: bool| ExecutionPlaceEvent {
        id: Uuid::new_v4(),
        placement_id: Uuid::new_v4(),
        kind,
        task_id: task,
        plan_id: plan,
        requested_by: "session:1".to_string(),
        owner: "me".to_string(),
        actor: full.then(|| "me".to_string()),
        session_id: full.then(Uuid::new_v4),
        path: "/work/x".to_string(),
        repository: "/work".to_string(),
        base_ref: "main".to_string(),
        base_sha: "abc".to_string(),
        branch: "task/x".to_string(),
        detail: full.then(|| "kept: two changes".to_string()),
        at: at(0) + Duration::microseconds(micros),
    };
    let mut twins = [
        event(ExecutionPlaceEventKind::Launched, 500, true),
        event(ExecutionPlaceEventKind::Confirmed, 500, true),
    ];
    twins.sort_by_key(|e| e.id.to_string());
    let asked = event(ExecutionPlaceEventKind::Requested, 1, false);
    let kept = event(ExecutionPlaceEventKind::Kept, 1_000_000, true);
    for e in [&kept, &twins[1], &asked, &twins[0]] {
        store.create_execution_place_event(e).await.unwrap();
    }
    let read = store.list_execution_place_events(task).await.unwrap();
    let [first, second] = twins;
    assert_eq!(read, [asked, first, second, kept]);
    let none = store.list_execution_place_events(plan).await.unwrap();
    assert!(none.is_empty());
}

/// A setting has one value in its scope. Those of a scope are told by the beginning of their name, and one
/// name in every scope.
pub async fn check_the_settings_of_the_models(store: &dyn GraphStore) {
    let mine = Uuid::new_v4();
    let [here, there] = ["here", "there"].map(|s| format!("{s}:{mine}"));
    let [a, b, other] = ["pool/a", "pool/b", "poo"].map(|k| format!("{k}{mine}"));
    let put = |scope: &str, key: &str, value: &str| {
        let told = (scope.to_string(), key.to_string(), value.to_string());
        async move {
            store
                .put_llm_setting(&told.0, &told.1, &told.2)
                .await
                .unwrap()
        }
    };
    put(&here, &b, "2").await;
    put(&here, &a, "0").await;
    put(&here, &a, "1").await;
    put(&here, &other, "{\"é\":[]}").await;
    put(&there, &a, "").await;
    let get = |scope: &str, key: &str| {
        let of = (scope.to_string(), key.to_string());
        async move { store.get_llm_setting(&of.0, &of.1).await.unwrap() }
    };
    assert_eq!(get(&here, &a).await.as_deref(), Some("1"));
    assert_eq!(get(&here, &other).await.as_deref(), Some("{\"é\":[]}"));
    assert_eq!(get(&there, &a).await.as_deref(), Some(""));
    assert_eq!(get(&there, &b).await, None);
    let pair = |key: &String, value: &str| (key.clone(), value.to_string());
    let list = |scope: &str, prefix: &str| {
        let of = (scope.to_string(), prefix.to_string());
        async move { store.list_llm_settings(&of.0, &of.1).await.unwrap() }
    };
    let everything = [pair(&other, "{\"é\":[]}"), pair(&a, "1"), pair(&b, "2")];
    let mut by_name = everything.to_vec();
    by_name.sort();
    assert_eq!(list(&here, "").await, by_name);
    assert_eq!(list(&here, "pool/").await, everything[1..]);
    assert!(list(&here, "nothing").await.is_empty());
    let mut everywhere = store.llm_settings_by_key(&a).await.unwrap();
    everywhere.sort();
    assert_eq!(everywhere, [pair(&here, "1"), pair(&there, "")]);
    for (scope, key) in [(&here, &a), (&here, &b), (&here, &other), (&there, &a)] {
        assert!(store.delete_llm_setting(scope, key).await.unwrap());
        assert!(!store.delete_llm_setting(scope, key).await.unwrap());
    }
    assert!(list(&here, "").await.is_empty());
}

/// The segments of a conversation are told by subject then by turn, its boundaries by turn. What is put
/// replaces what was there, and two conversations can have the same segments.
pub async fn check_the_segments_of_a_conversation(store: &dyn GraphStore) {
    let segment = |id: &str, dimension: &str, start: u32| -> Segment {
        serde_json::from_value(json!({
            "id": id, "dimension": dimension, "start_turn": start, "last_turn": start + 1,
            "observations": 2, "closed": start == 0, "fingerprint": ["a", "é"],
            "opened_by": (start > 0).then(|| json!({"kind": "switch", "from": "x", "to": "y"})),
        }))
        .unwrap()
    };
    let boundary = |dimension: &str, turn: u32, from: &str, to: &str| -> Boundary {
        let reason = json!({"kind": "drift", "distance_permille": 700,
                            "threshold_permille": 600, "confirmations": 2});
        serde_json::from_value(
            json!({"dimension": dimension, "at_turn": turn, "from": from,
                                      "to": to, "reason": reason}),
        )
        .unwrap()
    };
    let [mine, theirs] = [(); 2].map(|_| Uuid::new_v4().to_string());
    // The subjects are in the order of the model, which is not that of their names.
    let ordered = [
        segment("seg-1", "topic", 0),
        segment("seg-2", "topic", 4),
        segment("seg-3", "problem", 0),
        segment("seg-4", "problem", 2),
    ];
    let cuts = [
        boundary("problem", 2, "seg-3", "seg-4"),
        boundary("topic", 4, "seg-1", "seg-2"),
        boundary("problem", 4, "seg-4", "seg-9"),
    ];
    let mut shuffled = ordered.to_vec();
    shuffled.rotate_left(3);
    for conversation in [&mine, &theirs] {
        store.put_segments(conversation, &shuffled).await.unwrap();
        let cuts = [cuts[2].clone(), cuts[1].clone(), cuts[0].clone()];
        store.put_boundaries(conversation, &cuts).await.unwrap();
    }
    assert_eq!(store.get_segments(&mine).await.unwrap(), ordered);
    assert_eq!(store.get_boundaries(&mine).await.unwrap(), cuts);

    let mut grown = ordered[1].clone();
    grown.last_turn = 9;
    let kept = [ordered[0].clone(), grown];
    store.put_segments(&mine, &kept).await.unwrap();
    store.put_boundaries(&mine, &cuts[1..2]).await.unwrap();
    assert_eq!(store.get_segments(&mine).await.unwrap(), kept);
    assert_eq!(store.get_boundaries(&mine).await.unwrap(), cuts[1..2]);
    assert_eq!(store.get_segments(&theirs).await.unwrap(), ordered);
    assert_eq!(store.get_boundaries(&theirs).await.unwrap(), cuts);
    for conversation in [&mine, &theirs] {
        store.put_segments(conversation, &[]).await.unwrap();
        store.put_boundaries(conversation, &[]).await.unwrap();
        assert!(store.get_segments(conversation).await.unwrap().is_empty());
        assert!(store.get_boundaries(conversation).await.unwrap().is_empty());
    }
}
