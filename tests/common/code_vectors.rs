//! What the vectors tell, on any backend: the files and the functions near a question, the notes near a
//! file, the conversations near another. And what the end of a task tells of the notes that served it.

use chrono::{DateTime, Duration, TimeZone, Utc};
use project_orchestrator::episodes::models::{Episode, SessionTrace};
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::{AgentExecutionNode, GraphStore};
use project_orchestrator::neurons::synaptic_shadow::{
    SynapseShadowTrace, TaskClosure, CLOSURE_KEY,
};
use project_orchestrator::notes::{EntityType, Note, NoteStatus};
use project_orchestrator::runner::{RunnerState, TriggerSource};
use uuid::Uuid;

use super::analysis::a_plan;
use super::code_graph::{a_file, a_function, CodeBase};
use super::knowledge::{a_dated_decision, a_full_note, a_session};
use super::vectors::{close, Around};
use super::whole;

fn at(seconds: i64) -> DateTime<Utc> {
    Utc.timestamp_opt(1_700_000_000 + seconds, 0).unwrap()
}

/// A file and a function are found by what they are about, the nearest first: those of a project, or of
/// the whole base. A vector given again takes the place of the first.
pub async fn check_the_code_is_found_by_its_vectors(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let around = Around::new();
    let missing = format!("{}.gone", c.engine);
    for (file, cos) in [
        (&c.engine, 0.1),
        (&c.engine, 0.9),
        (&c.usage, 0.5),
        (&c.elsewhere, 1.0),
        (&missing, 0.99),
    ] {
        let given = store.set_file_embedding(file, &around.at(cos), "m").await;
        given.unwrap();
    }
    let question = &around.question;
    let files = |limit: usize, project: Option<Uuid>| async move {
        let found = store.vector_search_files(question, limit, project).await;
        found.unwrap()
    };
    let mine = Some(c.project.id);
    let found = files(10, mine).await;
    assert!(
        close(found[0].1, 0.9) && close(found[1].1, 0.5),
        "{found:?}"
    );
    let paths = |found: Vec<(String, f64)>| found.into_iter().map(|(p, _)| p).collect::<Vec<_>>();
    assert_eq!(paths(found), [&*c.engine, &*c.usage]);
    assert_eq!(paths(files(1, mine).await), [&*c.engine]);
    assert_eq!(paths(files(2, None).await), [&*c.elsewhere, &*c.engine]);

    let (start, report) = (c.start().name, c.report().name);
    let functions = |limit: usize, project: Option<Uuid>| async move {
        let found = store.vector_search_functions(question, limit, project);
        found.await.unwrap()
    };
    // A file and its functions together, as a sync gives them; `report` is of another file.
    let together = [
        (start.clone(), around.at(0.3)),
        (report.clone(), around.at(0.99)),
    ];
    let (engine, whole_file) = (&c.engine, around.at(0.9));
    let given = store.set_code_embeddings(engine, &whole_file, &together, "m");
    given.await.unwrap();
    let found = functions(10, mine).await;
    assert_eq!((found.len(), &found[0].0), (1, &start));
    assert!(close(found[0].2, 0.3), "{found:?}");
    assert!(close(files(1, mine).await[0].1, 0.9));

    for (name, file, cos) in [
        (&start, &c.engine, 0.8),
        (&report, &c.usage, 0.6),
        // Neither the function of another file, nor one that is not there.
        (&report, &c.engine, 0.99),
        (&start, &missing, 0.99),
    ] {
        let vector = around.at(cos);
        let given = store.set_function_embedding(name, file, &vector, "m").await;
        given.unwrap();
    }
    let found = functions(10, mine).await;
    assert!(
        close(found[0].2, 0.8) && close(found[1].2, 0.6),
        "{found:?}"
    );
    let told = |found: Vec<(String, String, f64)>| {
        let told = found.into_iter().map(|(name, path, _)| (name, path));
        told.collect::<Vec<_>>()
    };
    let (first, second) = ((start, c.engine.clone()), (report, c.usage.clone()));
    assert_eq!(told(found), [first.clone(), second.clone()]);
    assert_eq!(told(functions(1, mine).await), std::slice::from_ref(&first));
    assert!(functions(10, Some(c.other.id)).await.is_empty());
    assert_eq!(told(functions(2, None).await), [first, second]);

    // Synchronised again, they are about the same thing; a file that goes is not found any more.
    c.parsed().sync(store).await.unwrap();
    assert_eq!(files(10, mine).await.len(), 2);
    assert_eq!(functions(10, mine).await.len(), 2);
    store.delete_file(&c.engine).await.unwrap();
    assert_eq!(paths(files(10, mine).await), [&*c.usage]);
    assert_eq!(functions(10, mine).await.len(), 1);
}

/// A note goes to the files nearest to it, a file to the notes nearest to it: the few first, those that are
/// near enough, and only once.
pub async fn check_a_note_goes_to_the_files_near_it(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let around = Around::new();
    let note = |content: &str| a_full_note(c.project.id, content);
    let written = |note: Note, cos: Option<f32>| {
        let vector = cos.map(|cos| around.at(cos));
        async move {
            store.create_note(&note).await.unwrap();
            if let Some(vector) = vector {
                let given = store.set_note_embedding(note.id, &vector, "m").await;
                given.unwrap();
            }
            note.id
        }
    };
    let files_of = |note: Uuid| async move {
        let anchors = store.get_note_anchors(note).await.unwrap();
        assert!(anchors.iter().all(|a| a.entity_type == EntityType::File));
        let mut files: Vec<_> = anchors.into_iter().map(|a| a.entity_id).collect();
        files.sort();
        files
    };
    // Four files: a note goes to three of them at most.
    let near = [
        (&c.engine, 1.0),
        (&c.usage, 0.8),
        (&c.model, 0.6),
        (&c.readme, 0.4),
    ];
    for (file, cos) in near {
        let given = store.set_file_embedding(file, &around.at(cos), "m").await;
        given.unwrap();
    }
    let asks = written(note("asks"), Some(1.0)).await;
    let anchor = |note: Uuid, floor: f64| store.semantic_anchor_note(note, c.project.id, floor);
    assert_eq!(anchor(asks, 0.85).await.unwrap(), 2);
    let mut expected = [c.engine.clone(), c.usage.clone()];
    expected.sort();
    assert_eq!(files_of(asks).await, expected);
    // Those that it has keep their place among the three.
    assert_eq!(anchor(asks, 0.1).await.unwrap(), 1);
    assert_eq!(anchor(asks, 0.1).await.unwrap(), 0);
    assert_eq!(files_of(asks).await.len(), 3);
    let silent = written(note("without a vector"), None).await;
    for unknown in [silent, Uuid::new_v4()] {
        assert_eq!(anchor(unknown, 0.1).await.unwrap(), 0);
    }
    let elsewhere = store.semantic_anchor_note(asks, c.other.id, 0.1).await;
    assert_eq!(elsewhere.unwrap(), 0);

    // From the files, now: five notes each at most, of any project, those in use. The three other files
    // are about something else.
    store.delete_note(asks).await.unwrap();
    for file in [&c.usage, &c.model, &c.readme] {
        let vector = Around::new().question;
        let given = store.set_file_embedding(file, &vector, "m").await;
        given.unwrap();
    }
    let mut others = Vec::new();
    for cos in [0.9, 0.8, 0.7, 0.6, 0.5, 0.4] {
        others.push(written(note("near"), Some(cos)).await);
    }
    let review = Note {
        status: NoteStatus::NeedsReview,
        project_id: Some(c.other.id),
        ..note("of another project")
    };
    let review = written(review, Some(1.0)).await;
    let propagate = |floor: f64| store.propagate_semantic_links(c.project.id, floor);
    assert_eq!(propagate(0.92).await.unwrap(), 2);
    assert_eq!(files_of(review).await, std::slice::from_ref(&c.engine));
    assert_eq!(files_of(others[0]).await, std::slice::from_ref(&c.engine));
    assert!(files_of(others[1]).await.is_empty());
    assert_eq!(propagate(0.65).await.unwrap(), 3);
    assert_eq!(propagate(0.65).await.unwrap(), 0);
    let of_engine = store.get_notes_for_entity(&EntityType::File, &c.engine);
    let mut of_engine: Vec<_> = of_engine.await.unwrap().iter().map(|n| n.id).collect();
    of_engine.sort();
    let mut expected = [review, others[0], others[1], others[2], others[3]];
    expected.sort();
    assert_eq!(of_engine, expected);
}

/// The episode of a conversation, at its end.
pub fn an_episode(project: Uuid, session: Uuid, embedding: Option<Vec<f32>>) -> Episode {
    let mut episode: Episode = serde_json::from_value(serde_json::json!({
        "id": Uuid::new_v4(),
        "project_id": project,
        "stimulus": {"request": "r", "trigger": "user_request", "timestamp": at(1)},
        "process": {},
        "outcome": {},
        "validation": {"feedback_type": "implicit_positive"},
        "collected_at": at(1),
    }))
    .unwrap();
    episode.session = Some(SessionTrace {
        session_id: session,
        message_count: 1,
        close_reason: "closed".into(),
        total_cost_usd: None,
        agent_id: None,
    });
    episode.embedding = embedding;
    episode
}

/// The conversations of a project are found by what they were about, the nearest first. One that is
/// closed again keeps the vector that it had; one that goes is not found any more.
pub async fn check_the_conversations_are_found_by_their_vectors(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.create(store).await.unwrap();
    let around = Around::new();
    let (mine, theirs) = (&c.project, &c.other);
    let mut kept = Vec::new();
    for (project, cos) in [(mine, 0.5), (mine, 0.9), (theirs, 1.0)] {
        let session = a_session(Some(&project.slug), "s", 1);
        store.create_chat_session(&session).await.unwrap();
        let episode = an_episode(project.id, session.id, Some(around.at(cos)));
        assert!(store.save_session_episode(&episode).await.unwrap());
        kept.push(episode);
    }
    let silent = a_session(Some(&mine.slug), "silent", 2);
    store.create_chat_session(&silent).await.unwrap();
    let without = an_episode(mine.id, silent.id, None);
    assert!(store.save_session_episode(&without).await.unwrap());

    // Told without a question, the last collected first, and without their vector.
    let told = |limit: usize| async move {
        let told = store.list_session_episodes(mine.id, limit).await.unwrap();
        assert!(told.iter().all(|e| e.embedding.is_none()));
        told.iter().map(|e| e.id).collect::<Vec<_>>()
    };
    let mut of_mine = [&kept[0], &kept[1], &without];
    of_mine.sort_by_key(|e| std::cmp::Reverse((e.collected_at, e.id)));
    let of_mine = of_mine.map(|e| e.id);
    assert_eq!(told(10).await, of_mine);
    assert_eq!(told(2).await, of_mine[..2]);

    let question = &around.question;
    let search = |limit: usize| async move {
        let found = store.search_episodes_by_embedding(mine.id, question, limit);
        found.await.unwrap()
    };
    let found = search(5).await;
    assert!(
        close(found[0].1, 0.9) && close(found[1].1, 0.5),
        "{found:?}"
    );
    assert!(found.iter().all(|(e, _)| e.embedding.is_none()));
    let ids = |found: Vec<(Episode, f64)>| found.iter().map(|(e, _)| e.id).collect::<Vec<_>>();
    assert_eq!(ids(found), [kept[1].id, kept[0].id]);
    assert_eq!(ids(search(1).await), [kept[1].id]);
    assert!(search(0).await.is_empty());
    let nothing = store.search_episodes_by_embedding(mine.id, &[], 5).await;
    assert!(nothing.unwrap().is_empty());

    let session = kept[1].session.as_ref().unwrap().session_id;
    let again = an_episode(mine.id, session, None);
    assert!(store.save_session_episode(&again).await.unwrap());
    assert_eq!(ids(search(1).await), [again.id]);
    store.delete_chat_session(session).await.unwrap();
    assert_eq!(ids(search(5).await), [kept[0].id]);
}

/// What the notes of a turn were worth is judged once the task has ended: completed, and not started again.
pub async fn check_the_end_of_a_task_judges_its_notes(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.create(store).await.unwrap();
    let plan = a_plan(c.project.id);
    store.create_plan(&plan).await.unwrap();
    let run = RunnerState::new(Uuid::new_v4(), plan.id, 1, TriggerSource::Manual);
    store.create_plan_run(&run).await.unwrap();
    let task = |status: TaskStatus| {
        let plan = plan.id;
        async move {
            let task = TaskNode {
                status,
                ..TaskNode::new("t".into())
            };
            store.create_task(plan, &task).await.unwrap();
            task.id
        }
    };
    let quiet = task(TaskStatus::Completed).await;
    let restarted = task(TaskStatus::Completed).await;
    let open = task(TaskStatus::Failed).await;
    // An attempt of the task, by a session, from this hour to that one.
    let attempt = |task: Uuid, session: Uuid, from: i64, to: Option<i64>| async move {
        let launched = AgentExecutionNode {
            session_id: Some(session),
            started_at: at(from * 3600),
            ..AgentExecutionNode::new(run.run_id, task)
        };
        store.create_agent_execution(&launched).await.unwrap();
        if let Some(to) = to {
            let closed = AgentExecutionNode {
                completed_at: Some(at(to * 3600)),
                ..launched
            };
            store.update_agent_execution(&closed).await.unwrap();
        }
    };
    let [s_quiet, s_restarted, s_both, s_open, s_recent, s_running] =
        [(); 6].map(|_| Uuid::new_v4());
    attempt(quiet, s_quiet, 0, Some(1)).await;
    attempt(restarted, s_restarted, 0, Some(1)).await;
    attempt(restarted, Uuid::new_v4(), 1, None).await;
    // Of two tasks of one session, one was started again.
    attempt(quiet, s_both, 0, Some(1)).await;
    attempt(restarted, s_both, 0, Some(1)).await;
    attempt(open, s_open, 0, Some(1)).await;
    attempt(quiet, s_recent, 0, Some(2)).await;
    attempt(quiet, s_running, 0, None).await;

    let sessions = [s_quiet, s_restarted, s_both, s_open, s_recent, s_running];
    let mut traces = Vec::new();
    for (n, session) in sessions.into_iter().enumerate() {
        // The last one first: they are told in the order of their dates.
        let trace = a_trace(session, c.project.id, 10 - n as i64);
        store.record_synapse_shadow_trace(&trace, 50).await.unwrap();
        traces.push(trace.id);
    }
    let closures = |limit: usize| {
        let traces = traces.clone();
        async move {
            let found = store.shadow_trace_closures(at(2 * 3600), limit).await;
            let mut found = found.unwrap();
            found.retain(|(id, _)| traces.contains(id));
            found
        }
    };
    let expected = [
        (traces[2], TaskClosure::Restarted),
        (traces[1], TaskClosure::Restarted),
        (traces[0], TaskClosure::Quiet),
    ];
    assert_eq!(closures(10_000).await, expected);
    // Judged once.
    let judged = store.claim_shadow_trace_reward(traces[1], CLOSURE_KEY);
    assert!(judged.await.unwrap());
    assert_eq!(closures(10_000).await, [expected[0], expected[2]]);
}

/// What a turn of a session did with the notes: one of them, taken at this second.
pub fn a_trace(session: Uuid, project: Uuid, seconds: i64) -> SynapseShadowTrace {
    use project_orchestrator::neurons::synaptic_shadow::*;
    let note = Uuid::new_v4();
    SynapseShadowTrace {
        id: Uuid::new_v4(),
        schema_version: TRACE_SCHEMA_VERSION,
        layer_version: LAYER_VERSION.to_string(),
        session_id: session,
        project_id: project,
        requested_mode: SynapticLayerMode::On,
        effective_mode: SynapticLayerMode::Shadow,
        session_started_at: at(0),
        created_at: at(seconds),
        seeds: vec![ShadowSeed {
            note_id: note,
            affinity: 1.0,
        }],
        selected: vec![ShadowSelection {
            note_id: note,
            score: 1.0,
            hops: 0,
            via: None,
            tokens: 10,
            explored: false,
            created_at: Some(at(0) - Duration::days(1)),
        }],
        tokens_used: 10,
        token_budget: 1200,
        stopped_by: StopReason::BelowThreshold,
        weights_fingerprint: "f".repeat(64),
        config_fingerprint: "c".repeat(64),
        edges_read: 3,
        rewarded: vec![],
    }
}

/// A project of so many files, each about something else, and one function in each.
pub async fn many_files(store: &dyn GraphStore, project: Uuid, count: usize) -> Vec<String> {
    let mut paths = Vec::with_capacity(count);
    for n in 0..count {
        let path = format!("/vectors/{project}/f{n:05}.rs");
        let file = a_file(&path, "rust", project);
        store.upsert_file(&file).await.unwrap();
        store.link_file_to_project(&path, project).await.unwrap();
        let function = a_function(&path, &format!("f{n}"), (1, 2));
        store.upsert_function(&function).await.unwrap();
        paths.push(path);
    }
    paths
}

/// A decision is found by what it is about, the nearest first: those of a project, or of the whole base.
/// A vector given again takes the place of the first.
pub async fn check_the_decisions_are_found_by_their_vectors(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.create(store).await.unwrap();
    let around = Around::new();
    let mut tasks = Vec::new();
    for project in [&c.project, &c.other] {
        let plan = a_plan(project.id);
        store.create_plan(&plan).await.unwrap();
        let task = TaskNode::new("decides".to_string());
        store.create_task(plan.id, &task).await.unwrap();
        tasks.push((plan.id, task.id));
    }
    let [near, far, elsewhere, without] =
        [("near", 0), ("far", 0), ("elsewhere", 1), ("without", 0)]
            .map(|(name, of)| (a_dated_decision(name, 0), tasks[of].1));
    let all = [&near, &far, &elsewhere, &without];
    for (decision, task) in all {
        store.create_decision(*task, decision).await.unwrap();
    }
    let vector = |id| store.get_decision_embedding(id);
    assert_eq!(vector(near.0.id).await.unwrap(), None);
    for (id, cos) in [
        (near.0.id, 0.1),
        (near.0.id, 0.9),
        (far.0.id, 0.5),
        (elsewhere.0.id, 1.0),
        (Uuid::new_v4(), 0.99),
    ] {
        let given = store.set_decision_embedding(id, &around.at(cos), "m").await;
        given.unwrap();
    }
    assert_eq!(vector(near.0.id).await.unwrap(), Some(around.at(0.9)));
    let waiting = store.get_decisions_without_embedding().await.unwrap();
    let waiting: Vec<_> = waiting
        .into_iter()
        .filter(|(id, ..)| all.iter().any(|(d, _)| d.id == *id))
        .collect();
    let told = |d: &DecisionNode| (d.id, d.description.clone(), d.rationale.clone());
    assert_eq!(waiting, [told(&without.0)]);

    let question = &around.question;
    let found = |limit: usize, project: Option<Uuid>| async move {
        let project = project.map(|p| p.to_string());
        let found = store.search_decisions_by_vector(question, limit, project.as_deref());
        let found = found.await.unwrap();
        found
            .into_iter()
            .map(|(d, score)| (d.description, score))
            .collect::<Vec<_>>()
    };
    let mine = Some(c.project.id);
    let of_mine = found(10, mine).await;
    assert!(
        close(of_mine[0].1, 0.9) && close(of_mine[1].1, 0.5),
        "{of_mine:?}"
    );
    let names = |found: Vec<(String, f64)>| found.into_iter().map(|(d, _)| d).collect::<Vec<_>>();
    assert_eq!(names(of_mine), ["near", "far"]);
    assert_eq!(names(found(1, mine).await), ["near"]);
    assert_eq!(names(found(2, None).await), ["elsewhere", "near"]);

    for (decision, _) in all {
        store.delete_decision(decision.id).await.unwrap();
    }
    for (plan, _) in tasks {
        store.delete_plan(plan).await.unwrap();
    }
    for project in [&c.project, &c.other] {
        store
            .delete_project(project.id, &project.name)
            .await
            .unwrap();
    }
}

/// The notes and the decisions that have a vector and no link to another wait for one. Linked by how near
/// they are, each is told from the other; the notes of a project make a graph of them.
pub async fn check_what_waits_for_a_synapse(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.create(store).await.unwrap();
    let mine = c.project.id;
    let around = Around::new();
    let dated = |content: &str, seconds| Note {
        created_at: at(seconds),
        ..a_full_note(mine, content)
    };
    let mut notes = ["b", "a", "archived", "no vector"].map(|n| dated(n, 0));
    notes[0].tags = vec!["é".to_string()];
    notes[1].created_at = at(1);
    let theirs = a_full_note(c.other.id, "theirs");
    for note in notes.iter().chain([&theirs]) {
        store.create_note(note).await.unwrap();
    }
    let decision = a_dated_decision("decided", 0);
    store.create_decision_global(&decision, None).await.unwrap();
    let [b, a, archived, without] = [0, 1, 2, 3].map(|n: usize| notes[n].id);
    for (id, cos) in [(b, 1.0), (a, 0.5), (archived, 0.4), (theirs.id, 0.3)] {
        store
            .set_note_embedding(id, &around.at(cos), "m")
            .await
            .unwrap();
    }
    store
        .set_decision_embedding(decision.id, &around.at(0.2), "m")
        .await
        .unwrap();
    store
        .update_note(archived, None, None, Some(NoteStatus::Archived), None, None)
        .await
        .unwrap();

    let points = |limit| store.get_note_embeddings_for_project(mine, limit);
    let mut told = points(10).await.unwrap();
    let mut wanted = [b, a];
    wanted.sort();
    assert_eq!(told.iter().map(|p| p.id).collect::<Vec<_>>(), wanted);
    told.sort_by_key(|p| p.content_preview.clone());
    assert_eq!(told[1].embedding, around.at(1.0));
    let of_b = (&*told[1].note_type, &*told[1].importance, told[1].energy);
    assert_eq!(of_b, ("tip", "critical", 1.0));
    assert_eq!(
        (&told[1].tags, &*told[1].content_preview),
        (&notes[0].tags, "b")
    );
    assert_eq!(points(1).await.unwrap().len(), 1);

    let all = [b, a, archived, without, theirs.id];
    let ids = |notes: Vec<Note>| -> Vec<Uuid> {
        let ids = notes.into_iter().map(|n| n.id);
        ids.filter(|id| all.contains(id)).collect()
    };
    let lacking = whole(|| store.list_notes_without_embedding(1_000_000, 0)).await;
    assert_eq!(ids(lacking), [without]);
    let waiting = |limit, offset, project| async move {
        let waiting = store.list_notes_needing_synapses(limit, offset, project);
        let (notes, total) = waiting.await.unwrap();
        (ids(notes), total)
    };
    assert_eq!(waiting(10, 0, Some(mine)).await, (vec![b, a], 2));
    assert_eq!(waiting(1, 1, Some(mine)).await, (vec![a], 2));
    assert_eq!(waiting(0, 0, Some(mine)).await, (vec![], 2));
    let decisions = || async {
        let waiting = store.list_decisions_needing_synapses(1_000_000, 0).await;
        let (decisions, _) = waiting.unwrap();
        decisions.iter().any(|d| d.id == decision.id)
    };
    assert!(decisions().await);

    let near = [(a, 0.75), (decision.id, 0.6), (Uuid::new_v4(), 0.9)];
    let linked = store.create_cross_entity_synapses(b, &near).await;
    assert_eq!(linked.unwrap(), 4, "one each way");
    let again = store.create_cross_entity_synapses(a, &[(b, 0.5)]).await;
    assert_eq!(again.unwrap(), 2);
    assert_eq!(store.create_cross_entity_synapses(b, &[]).await.unwrap(), 0);
    let told = |id| store.get_cross_entity_synapses(id);
    let decided = (decision.id, 0.6, "Decision".to_string());
    let note = |id, weight| (id, weight, "Note".to_string());
    assert_eq!(told(b).await.unwrap(), [decided, note(a, 0.5)]);
    assert_eq!(told(decision.id).await.unwrap(), [note(b, 0.6)]);
    assert!(told(without).await.unwrap().is_empty());
    assert_eq!(waiting(10, 0, Some(mine)).await, (vec![], 0));
    assert!(!decisions().await);
    let graph = |least| async move {
        let mut graph = store.get_synapse_graph(mine, least).await.unwrap();
        graph.sort_by(|x, y| x.0.cmp(&y.0));
        graph
    };
    let (from, to) = (a.min(b).to_string(), a.max(b).to_string());
    let both = [(from.clone(), to.clone(), 0.5), (to, from, 0.5)];
    assert_eq!(graph(0.4).await, both);
    assert!(graph(0.5).await.is_empty(), "stronger than");

    store.delete_decision(decision.id).await.unwrap();
    for id in all {
        store.delete_note(id).await.unwrap();
    }
}
