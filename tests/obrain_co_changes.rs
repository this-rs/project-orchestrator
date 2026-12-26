//! What the commits and the tasks say of the files, on obrain (`src/obrain/code/changements.rs`): what
//! only this backend does. A computation of the co-changes that is cut is, once the base is reopened,
//! done or not started, and the next one counts no commit twice. The behaviour shared with Neo4j is in
//! `tests/store_conformance.rs` (`code_graph_checks!`).
#![cfg(feature = "obrain-backend")]

mod common;

use std::collections::BTreeSet;
use std::path::Path;

use chrono::{DateTime, Utc};
use common::code_graph::{a_file, touched, CodeBase};
use obrain_common::types::{NodeId, Timestamp, Value, ZonedDatetime};
use obrain_engine::ObrainDB;
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::obrain::{
    etiquettes, Creation, Interruption, ObrainGraphStore, MARQUEUR_PO, SCHEMA_PO,
};
use uuid::Uuid;

async fn open(path: &Path) -> ObrainGraphStore {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || ObrainGraphStore::open(path, Creation::Permise))
        .await
        .unwrap()
        .unwrap()
}

async fn reopened(store: ObrainGraphStore, path: &Path) -> ObrainGraphStore {
    store.close().await.unwrap();
    drop(store);
    open(path).await
}

/// Work straight on a closed base, as a migration would.
async fn on_the_engine(base: &Path, f: impl FnOnce(&ObrainDB) + Send + 'static) {
    let base = base.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let db = ObrainDB::open(&base).unwrap();
        f(&db);
        db.commit_wal().unwrap();
        db.close().unwrap();
        std::fs::write(base.join(MARQUEUR_PO), SCHEMA_PO).unwrap();
    })
    .await
    .unwrap()
}

/// The node of `label` whose property `key` is this one.
fn node_of(db: &ObrainDB, label: &str, key: &str, value: &str) -> NodeId {
    let is = |n: &NodeId| {
        let held = db.get_node(*n).and_then(|n| n.get_property(key).cloned());
        held.is_some_and(|v| v.as_str() == Some(value))
    };
    let mut nodes = etiquettes::noeuds(db, label).into_iter();
    nodes.find(is).expect("the node is on disk")
}

/// The edges of these types, without the date that each computation gives them.
fn edges(store: &ObrainGraphStore, relations: &[&str]) -> BTreeSet<String> {
    let of = |line: &String| relations.iter().any(|r| line.contains(&format!(")-[{r} ")));
    let undated = |line: String| {
        let kept = line.split(' ').filter(|word| {
            let dated = word.contains("last_at=") || word.contains("computed_at=");
            !dated
        });
        kept.collect::<Vec<_>>().join(" ")
    };
    let lines = store.graphe_de_code_pour_essai().into_iter().filter(of);
    lines.map(undated).collect()
}

const TOUCHES: &[&str] = &["TOUCHES"];
const DIRECT: &[&str] = &["CO_CHANGED"];
const TRANSITIVE: &[&str] = &["CO_CHANGED_TRANSITIVE"];

async fn dated(store: &ObrainGraphStore, project: Uuid) -> Option<DateTime<Utc>> {
    let project = store.get_project(project).await.unwrap().unwrap();
    project.last_co_change_computed_at
}

/// The base with its files, and these commits.
async fn with_commits(store: &ObrainGraphStore, base: &CodeBase, lists: &[&[&String]]) {
    base.create(store).await.unwrap();
    store
        .batch_upsert_files(&base.parsed().files)
        .await
        .unwrap();
    base.commit(store, 1, lists).await.unwrap();
}

fn a_plan_and_its_task(project: Uuid) -> (PlanNode, TaskNode) {
    let plan = PlanNode {
        id: Uuid::new_v4(),
        title: "plan".into(),
        description: String::new(),
        status: PlanStatus::Draft,
        created_at: Utc::now(),
        created_by: "test".into(),
        priority: 0,
        project_id: Some(project),
        execution_context: None,
        persona: None,
    };
    let task = TaskNode {
        id: Uuid::new_v4(),
        title: Some("task".into()),
        description: String::new(),
        status: TaskStatus::Pending,
        assigned_to: None,
        interrupted_at: None,
        interrupted_reason: None,
        priority: None,
        tags: vec![],
        acceptance_criteria: vec![],
        affected_files: vec![],
        estimated_complexity: None,
        actual_complexity: None,
        due_date: None,
        estimated_minutes: None,
        created_at: Utc::now(),
        updated_at: None,
        started_at: None,
        completed_at: None,
        frustration_score: 0.0,
        execution_context: None,
        persona: None,
        prompt_cache: None,
    };
    (plan, task)
}

/// Runs `write` on a copy of the base that `prepare` made, stopped before its n-th engine write, for
/// every n; hands the reopened base to `check`. Answers how many stops there were.
async fn stopped_everywhere<P, W, C>(prepare: P, write: W, check: C) -> usize
where
    P: AsyncFn(&ObrainGraphStore),
    W: AsyncFn(&ObrainGraphStore) -> anyhow::Result<()>,
    C: AsyncFn(usize, &ObrainGraphStore),
{
    let dir = tempfile::tempdir().unwrap();
    for step in 1.. {
        let path = dir.path().join(format!("base-{step}"));
        let store = open(&path).await;
        prepare(&store).await;
        store.interrompre_au_prochain(Interruption::AvantEtape(step));
        let Err(err) = write(&store).await else {
            return step - 1;
        };
        assert!(
            format!("{err:#}").contains("interruption injectée"),
            "{err:#}"
        );
        let store = reopened(store, &path).await;
        let report = store.rapport_d_ouverture();
        assert!(report.en_quarantaine.is_empty(), "step {step}: {report:?}");
        check(step, &store).await;
        // Finished once: the next opening has nothing to repair.
        let store = reopened(store, &path).await;
        assert_eq!(store.rapport_d_ouverture(), &Default::default());
        store.close().await.unwrap();
        drop(store);
        std::fs::remove_dir_all(&path).unwrap();
    }
    unreachable!()
}

/// The files of a commit, recorded then recorded again with other figures: each is whole or absent, then
/// the former or the new one; the same call ends what the stop left.
#[tokio::test]
async fn a_file_of_a_commit_whose_record_is_cut_is_whole_or_absent() {
    let base = CodeBase::new();
    let first = base.a_commit(1).hash;
    let record = async |s: &ObrainGraphStore, figure: i64| {
        let files = [&base.engine, &base.usage, &base.model];
        let files = files.map(|f| touched(f, Some(figure), Some(figure + 1)));
        s.create_commit_touches(&first, &files).await
    };
    let recorded = async |figure| {
        let store = ObrainGraphStore::open_temporary().unwrap();
        with_commits(&store, &base, &[&[]]).await;
        record(&store, figure).await.unwrap();
        edges(&store, TOUCHES)
    };
    let (once, twice) = (recorded(1).await, recorded(7).await);
    assert_eq!((once.len(), twice.len()), (3, 3));
    let created = stopped_everywhere(
        async |s| with_commits(s, &base, &[&[]]).await,
        async |s| record(s, 1).await,
        async |step, s| {
            assert!(edges(s, TOUCHES).is_subset(&once), "step {step}");
            record(s, 1).await.unwrap();
            assert_eq!(edges(s, TOUCHES), once, "step {step}");
        },
    );
    let changed = stopped_everywhere(
        async |s| {
            with_commits(s, &base, &[&[]]).await;
            record(s, 1).await.unwrap();
        },
        async |s| record(s, 7).await,
        async |step, s| {
            let left = edges(s, TOUCHES);
            assert_eq!(left.len(), 3, "step {step}");
            assert!(left.is_subset(&(&once | &twice)), "step {step}");
            record(s, 7).await.unwrap();
            assert_eq!(edges(s, TOUCHES), twice, "step {step}");
        },
    );
    let (created, changed) = (created.await, changed.await);
    assert!(created > 12 && changed > 12, "{created}, {changed}");
}

/// A computation adds to what is there: cut, it is done or not started, with the date that the next one
/// starts from. So the next one counts every commit once.
#[tokio::test]
async fn a_computation_that_is_cut_is_done_or_not_started() {
    let base = CodeBase::new();
    let project = base.project.id;
    let (engine, usage) = (&base.engine, &base.usage);
    let (model, readme) = (&base.model, &base.readme);
    let compute = async |s: &ObrainGraphStore| {
        let since = dated(s, project).await;
        s.compute_co_changed(project, since, 1, 3).await
    };
    // Two pairs. Then the first once more, two new ones, and room for three: the second one goes.
    let before = async |s: &ObrainGraphStore| {
        with_commits(
            s,
            &base,
            &[&[engine, usage], &[engine, usage], &[model, usage]],
        )
        .await;
        assert_eq!(compute(s).await.unwrap(), 2);
        // After the date of the computation, that the next one starts from.
        for (n, files) in [
            (4, [engine, usage]),
            (5, [engine, model]),
            (6, [readme, usage]),
        ] {
            let commit = CommitNode {
                timestamp: Utc::now() + chrono::Duration::seconds(n),
                ..base.a_commit(n)
            };
            s.create_commit(&commit).await.unwrap();
            let files = files.map(|f| touched(f, None, None));
            s.create_commit_touches(&commit.hash, &files).await.unwrap();
        }
    };
    let (former, new) = {
        let store = ObrainGraphStore::open_temporary().unwrap();
        before(&store).await;
        let former = edges(&store, DIRECT);
        assert_eq!(compute(&store).await.unwrap(), 3);
        (former, edges(&store, DIRECT))
    };
    assert_eq!((former.len(), new.len()), (2, 3));
    assert!(new.iter().any(|e| e.contains("count=Int64(3)")), "{new:?}");
    let model_and_usage = former.iter().find(|e| e.contains("model.py")).unwrap();
    assert!(!new.contains(model_and_usage), "the cap took it out");
    let seen = std::cell::Cell::new((0, 0));
    let steps = stopped_everywhere(
        before,
        async |s| compute(s).await.map(drop),
        async |step, s| {
            let left = edges(s, DIRECT);
            let done = left == new;
            assert!(done || left == former, "step {step}: {left:?}");
            let (undone, finished) = seen.get();
            seen.set((undone + usize::from(!done), finished + usize::from(done)));
            // Its date goes with it.
            let last = dated(s, project).await.unwrap();
            let pairs = s.get_co_change_graph(project, 1, 100).await.unwrap();
            let latest = pairs.iter().filter_map(|p| p.last_at.clone()).max();
            let latest: DateTime<Utc> = latest.unwrap().parse().unwrap();
            assert_eq!(last, latest, "step {step}");
            // The commits after that date: all of the new ones when it was not done. Dated ahead, they
            // would be counted again when it was: that is what the date is for in production.
            if !done {
                assert_eq!(compute(s).await.unwrap(), 3, "step {step}");
            }
            assert_eq!(edges(s, DIRECT), new, "step {step}");
        },
    )
    .await;
    let (undone, finished) = seen.get();
    assert_eq!(undone, 1, "only before the first write");
    assert!(finished > 10 && steps == undone + finished, "{steps}");
}

/// The transitive pairs are computed from nothing: cut, they are the former ones, none, or the new ones.
/// Computed again on the same co-changes, they are not written again.
#[tokio::test]
async fn the_transitive_pairs_are_whole_or_absent() {
    let base = CodeBase::new();
    let project = base.project.id;
    let (engine, usage) = (&base.engine, &base.usage);
    let (model, readme) = (&base.model, &base.readme);
    let compute =
        async |s: &ObrainGraphStore| s.compute_co_changed_transitive(project, 3, 0.1).await;
    // readme — usage — engine, then — model as well.
    let before = async |s: &ObrainGraphStore| {
        with_commits(s, &base, &[&[readme, usage], &[usage, engine]]).await;
        s.compute_co_changed(project, None, 1, 500).await.unwrap();
        assert_eq!(compute(s).await.unwrap(), 1);
        base.commit(s, 3, &[&[engine, model], &[engine, model]])
            .await
            .unwrap();
        let since = Some(base.a_commit(2).timestamp);
        s.compute_co_changed(project, since, 1, 500).await.unwrap();
    };
    let (former, new) = {
        let store = ObrainGraphStore::open_temporary().unwrap();
        before(&store).await;
        let former = edges(&store, TRANSITIVE);
        assert_eq!(compute(&store).await.unwrap(), 3);
        let new = edges(&store, TRANSITIVE);
        // The same again: not one engine write.
        store.interrompre_au_prochain(Interruption::AvantEtape(1));
        assert_eq!(compute(&store).await.unwrap(), 3);
        assert_eq!(edges(&store, TRANSITIVE), new);
        (former, new)
    };
    // The greatest count is two: the former pair has another score.
    assert_eq!((former.len(), new.len()), (1, 3));
    assert!(former.is_disjoint(&new));
    let steps = stopped_everywhere(
        before,
        async |s| compute(s).await.map(drop),
        async |step, s| {
            let left = edges(s, TRANSITIVE);
            let expected = if step == 1 {
                former.clone()
            } else {
                BTreeSet::new()
            };
            assert_eq!(left, expected, "step {step}");
            assert_eq!(
                s.rapport_d_ouverture().suppressions_achevees,
                usize::from(step > 1)
            );
            assert_eq!(edges(s, DIRECT).len(), 3);
            assert_eq!(compute(s).await.unwrap(), 3);
            assert_eq!(edges(s, TRANSITIVE), new, "step {step}");
        },
    )
    .await;
    assert!(steps > 15, "{steps}");
}

/// A pair that Neo4j drew from the other file, with a date of its own: read from both sides, added to,
/// not doubled. A file that two projects had in turn has one pair in each: the strongest is told.
#[tokio::test]
async fn a_pair_is_one_whoever_drew_it_and_one_per_project() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let base = CodeBase::new();
    let project = base.project.id;
    let (engine, usage) = (base.engine.clone(), base.usage.clone());
    let store = open(&path).await;
    with_commits(&store, &base, &[&[&engine, &usage]]).await;
    store.close().await.unwrap();
    drop(store);
    let (from, to) = (usage.clone(), engine.clone());
    on_the_engine(&path, move |db| {
        let node = |path: &str| node_of(db, "File", "path", path);
        let edge = db.create_edge(node(&from), node(&to), "CO_CHANGED");
        let at = Timestamp::from_micros(1_700_000_000_000_000);
        let at = Value::ZonedDatetime(ZonedDatetime::from_timestamp_offset(at, 0));
        db.set_edge_property(edge, "last_at", at);
        db.set_edge_property(edge, "count", Value::from(5_i64));
        db.set_edge_property(edge, "project_id", Value::from(project.to_string()));
    })
    .await;
    let store = open(&path).await;
    let pairs = store.get_co_change_graph(project, 1, 10).await.unwrap();
    assert_eq!(pairs.len(), 1);
    let pair = (&pairs[0].file_a, &pairs[0].file_b, pairs[0].count);
    assert_eq!(pair, (&engine, &usage, 5));
    let last_at = pairs[0].last_at.as_deref();
    assert_eq!(last_at, Some("2023-11-14T22:13:20Z"));
    for (path, other) in [(&engine, &usage), (&usage, &engine)] {
        let with = store.get_file_co_changers(path, 1, 10).await.unwrap();
        assert_eq!((with.len(), &with[0].path, with[0].count), (1, other, 5));
    }
    let counted = store.compute_co_changed(project, None, 1, 500).await;
    assert_eq!(counted.unwrap(), 1);
    assert_eq!(edges(&store, DIRECT).len(), 1, "the same edge");
    let pairs = store.get_co_change_graph(project, 1, 10).await.unwrap();
    assert_eq!(pairs[0].count, 6);

    // The other project takes the two files, then counts.
    let there = base.other.id;
    let files = [&engine, &usage].map(|f| a_file(f, "rust", there));
    store.batch_upsert_files(&files).await.unwrap();
    let counted = store.compute_co_changed(there, None, 1, 500).await;
    assert_eq!(counted.unwrap(), 1);
    assert_eq!(edges(&store, DIRECT).len(), 2);
    for (project, count) in [(project, 6), (there, 1)] {
        let pairs = store.get_co_change_graph(project, 1, 10).await.unwrap();
        assert_eq!((pairs.len(), pairs[0].count), (1, count));
    }
    let with = store.get_file_co_changers(&engine, 1, 10).await.unwrap();
    assert_eq!((with.len(), with[0].count), (1, 6));
    store.close().await.unwrap();
}

/// A commit that opening could not read: what would miss it refuses, by name, and nothing else does.
#[tokio::test]
async fn what_an_unreadable_commit_touched_is_not_told_without_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let base = CodeBase::new();
    let project = base.project.id;
    let (engine, usage) = (&base.engine, &base.usage);
    let store = open(&path).await;
    with_commits(
        &store,
        &base,
        &[&[engine, usage], &[usage], &[&base.readme]],
    )
    .await;
    store.close().await.unwrap();
    drop(store);
    let unreadable = base.a_commit(2).hash;
    let hash = unreadable.clone();
    on_the_engine(&path, move |db| {
        let commit = node_of(db, "Commit", "hash", &hash);
        db.set_node_property(commit, "timestamp", Value::from("not a date"));
    })
    .await;
    let store = open(&path).await;
    assert_eq!(store.rapport_d_ouverture().en_quarantaine.len(), 1);
    let refused = [
        store.get_file_history(usage, None).await.map(drop),
        store.get_commit_files(&unreadable).await.map(drop),
        store
            .compute_co_changed(project, None, 1, 500)
            .await
            .map(drop),
        store
            .create_commit_touches(&unreadable, &[touched(engine, None, None)])
            .await,
    ];
    for refused in refused {
        let err = format!("{:#}", refused.unwrap_err());
        assert!(err.contains("quarantaine"), "{err}");
    }
    assert!(dated(&store, project).await.is_none());
    for path in [engine, &base.readme] {
        let history = store.get_file_history(path, None).await.unwrap();
        assert_eq!(history.len(), 1);
    }
    let counted = store.compute_co_changed(base.other.id, None, 1, 500).await;
    assert_eq!(counted.unwrap(), 0);
    store.close().await.unwrap();
}

/// The limits: a commit of more than fifty files pairs none; a negative cap keeps every pair; a negative
/// limit answers nothing; deletions are recorded without additions.
#[tokio::test]
async fn the_limits_of_what_is_counted_and_told() {
    let store = ObrainGraphStore::open_temporary().unwrap();
    let base = CodeBase::new();
    base.create(&store).await.unwrap();
    let project = base.project.id;
    let paths: Vec<String> = (10..61)
        .map(|k| format!("{}/{k}.rs", base.readme))
        .collect();
    let files: Vec<FileNode> = paths.iter().map(|p| a_file(p, "rust", project)).collect();
    store.batch_upsert_files(&files).await.unwrap();
    let all: Vec<&String> = paths.iter().collect();
    base.commit(&store, 1, &[&all, &all[..50]]).await.unwrap();
    let counted = store.compute_co_changed(project, None, 1, -1).await;
    assert_eq!(counted.unwrap(), 50 * 49 / 2);
    let pairs = store.get_co_change_graph(project, 1, 10_000).await.unwrap();
    assert_eq!(pairs.len(), 50 * 49 / 2);
    assert!(pairs.iter().all(|p| p.count == 1), "one of the two commits");
    let last = store
        .get_file_co_changers(&paths[50], 1, 100)
        .await
        .unwrap();
    assert!(last.is_empty());

    assert!(store
        .get_co_change_graph(project, 1, -1)
        .await
        .unwrap()
        .is_empty());
    let first = &paths[0];
    assert!(store
        .get_file_co_changers(first, 1, -1)
        .await
        .unwrap()
        .is_empty());
    assert!(store
        .get_file_history(first, Some(-1))
        .await
        .unwrap()
        .is_empty());
    let hash = base.a_commit(1).hash;
    store
        .create_commit_touches(&hash, &[touched(first, Some(-1), Some(4))])
        .await
        .unwrap();
    let files = store.get_commit_files(&hash).await.unwrap();
    assert_eq!((files[0].additions, files[0].deletions), (None, Some(4)));
}

/// The files of a task are on disk, and hold back neither its deletion nor theirs.
#[tokio::test]
async fn the_files_of_a_task_are_on_disk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let base = CodeBase::new();
    let store = open(&path).await;
    base.write(&store).await.unwrap();
    let (plan, task) = a_plan_and_its_task(base.project.id);
    store.create_plan(&plan).await.unwrap();
    store.create_task(plan.id, &task).await.unwrap();
    let files = [base.usage.clone(), base.engine.clone()];
    store.link_task_to_files(task.id, &files).await.unwrap();
    let store = reopened(store, &path).await;
    assert_eq!(store.rapport_d_ouverture(), &Default::default());
    let details = store.get_task_with_full_details(task.id).await.unwrap();
    let files = details.unwrap().modifies_files;
    assert_eq!(files, [base.engine.clone(), base.usage.clone()]);
    assert_eq!(edges(&store, &["MODIFIES"]).len(), 2);
    store.delete_task(task.id).await.unwrap();
    assert!(edges(&store, &["MODIFIES"]).is_empty());
    assert!(store.get_file(&base.engine).await.unwrap().is_some());
    store.close().await.unwrap();
}
