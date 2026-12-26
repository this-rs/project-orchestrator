//! The analysis of the code, on any backend: what it takes of the graph, what it writes on the files and
//! the functions, the scores and the reports that are read back. On the small code base of
//! `code_graph.rs`. The rules themselves are tested in `src/graph/`.

use chrono::Utc;
use project_orchestrator::graph::health::{self, Balance, Experience};
use project_orchestrator::graph::models::*;
use project_orchestrator::graph::scores::{self, RiskSignals, Signals};
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::GraphStore;
use project_orchestrator::notes::{EntityType, Note, NoteStatus};
use project_orchestrator::skills::{SkillNode, SkillStatus};
use uuid::Uuid;

use super::code_graph::{a_call, a_file, a_function, a_struct, id_of, touched, CodeBase};
use super::knowledge::{a_dated_decision, a_full_note, a_session};
use super::personas::a_persona;

type Pairs = Vec<(String, String)>;

fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "{a} against {b}");
}

fn pairs(of: &[(&String, &String)]) -> Pairs {
    let mut pairs: Pairs = of
        .iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect();
    pairs.sort();
    pairs
}

fn sorted<T: Ord>(mut of: Vec<T>) -> Vec<T> {
    of.sort();
    of
}

/// The function `helper` of this file.
fn helper(c: &CodeBase, file: &str) -> FunctionNode {
    let lines = if file == c.engine { (72, 75) } else { (22, 25) };
    a_function(file, &c.name("helper"), lines)
}

pub fn ranked(
    path: &str,
    ranks: (f64, f64),
    community: (u32, &str),
    clustering: f64,
) -> FileAnalyticsUpdate {
    FileAnalyticsUpdate {
        path: path.to_string(),
        pagerank: ranks.0,
        betweenness: ranks.1,
        community_id: community.0,
        community_label: community.1.to_string(),
        clustering_coefficient: clustering,
        component_id: 0,
    }
}

/// A card that says something of everything.
pub fn a_card(path: &str, ranks: (f64, f64), shape: u64) -> ContextCard {
    ContextCard {
        path: path.to_string(),
        cc_pagerank: ranks.0,
        cc_betweenness: ranks.1,
        cc_clustering: 0.25,
        cc_community_id: 3,
        cc_community_label: "core".to_string(),
        cc_imports_out: 1,
        cc_imports_in: 2,
        cc_calls_out: 3,
        cc_calls_in: 4,
        cc_structural_dna: vec![0.5, 1.0],
        cc_wl_hash: shape,
        cc_fingerprint: vec![0.125, 0.0, 2.0],
        cc_co_changers_top5: vec!["a.rs".to_string(), "b \"c\".rs".to_string()],
        cc_version: 1,
        cc_computed_at: "2026-12-23T00:00:00Z".to_string(),
    }
}

pub fn a_plan(project: Uuid) -> PlanNode {
    PlanNode {
        id: Uuid::new_v4(),
        title: "plan".into(),
        description: "d".into(),
        status: PlanStatus::InProgress,
        created_at: Utc::now(),
        created_by: "test".into(),
        priority: 0,
        project_id: Some(project),
        execution_context: None,
        persona: None,
    }
}

async fn noted(store: &dyn GraphStore, note: &Note, on: &[(EntityType, &String)]) {
    store.create_note(note).await.unwrap();
    for (kind, id) in on {
        store
            .link_note_to_entity(note.id, kind, id, None, None)
            .await
            .unwrap();
    }
}

async fn forget(store: &dyn GraphStore, notes: &[&Note]) {
    for note in notes {
        store.delete_note(note.id).await.unwrap();
    }
}

/// The imports and the calls inside a project, its types that follow one of another file, its symbols in
/// the order of the code.
pub async fn check_the_analysis_takes_the_code(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id;
    // One file imports, and one function calls, what is of the other project; one file imports itself.
    for imported in [&c.elsewhere, &c.usage] {
        store
            .create_import_relationship(&c.usage, imported, "x")
            .await
            .unwrap();
    }
    let out = a_call(&c.run(), &c.name("caller"), 0.5, "fuzzy-global");
    store
        .batch_create_call_relationships(&[out], None)
        .await
        .unwrap();
    let imports = store.get_project_import_edges(project).await.unwrap();
    assert_eq!(
        sorted(imports),
        pairs(&[(&c.usage, &c.engine), (&c.model, &c.engine)])
    );
    let of = [c.usage.clone(), c.engine.clone(), c.elsewhere.clone()];
    let among = store.get_import_edges_among(project, &of).await.unwrap();
    assert_eq!(among, pairs(&[(&c.usage, &c.engine)]));
    let among = store.get_import_edges_among(project, &[]).await.unwrap();
    assert!(among.is_empty());

    let [run, report, start] = [c.run(), c.report(), c.start()].map(|f| id_of(&f));
    let [near_run, near_start] = [&c.usage, &c.engine].map(|f| id_of(&helper(&c, f)));
    let calls = store.get_project_call_edges(project).await.unwrap();
    let inside = [
        (&run, &start),
        (&run, &near_run),
        (&report, &run),
        (&start, &near_start),
    ];
    assert_eq!(sorted(calls), pairs(&inside));
    let of = [run.clone(), start.clone()];
    let among = store.get_call_edges_among(project, &of).await.unwrap();
    assert_eq!(among, pairs(&inside[..1]));

    // Two classes of the usage follow one of the model: the two files are linked twice.
    let [truck, van] = [("Truck", (50, 55)), ("Van", (60, 65))]
        .map(|(name, lines)| a_struct(&c.usage, &c.name(name), lines));
    store
        .batch_upsert_structs(&[truck.clone(), van.clone()])
        .await
        .unwrap();
    let car = c.name("Car");
    let id = project.to_string();
    let follow = |class: &StructNode| {
        let file = class.file_path.clone();
        (class.name.clone(), file, car.clone(), id.clone())
    };
    store
        .batch_create_extends_relationships(&[follow(&truck), follow(&van)])
        .await
        .unwrap();
    let extended = store.get_project_extends_edges(project).await.unwrap();
    let twice = (&c.usage, &c.model);
    assert_eq!(sorted(extended), pairs(&[twice, twice]));
    let implemented = store.get_project_implements_edges(project).await.unwrap();
    assert_eq!(implemented, pairs(&[(&c.model, &c.engine)]));
    let in_file = |file: &String, name: &str| format!("{file}:{}", c.name(name));
    let line = |from: String, relation: &str, to: String| (from, to, relation.to_string());
    let followed = store.get_project_inheritance_edges(project).await.unwrap();
    let expected = vec![
        line(
            in_file(&c.model, "Car"),
            "EXTENDS",
            in_file(&c.model, "Base"),
        ),
        line(
            in_file(&c.model, "SportsCar"),
            "EXTENDS",
            in_file(&c.model, "Car"),
        ),
        line(
            in_file(&c.usage, "Truck"),
            "EXTENDS",
            in_file(&c.model, "Car"),
        ),
        line(
            in_file(&c.usage, "Van"),
            "EXTENDS",
            in_file(&c.model, "Car"),
        ),
        line(
            in_file(&c.model, "Car"),
            "IMPLEMENTS",
            in_file(&c.engine, "Pilot"),
        ),
    ];
    assert_eq!(sorted(followed), sorted(expected));

    let symbols = store.list_project_symbols(project, 50).await.unwrap();
    let told: Vec<_> = symbols
        .iter()
        .map(|(_, name, kind, file, _, line)| (file.as_str(), line.unwrap(), kind.as_str(), name))
        .collect();
    let (engine, model, usage) = (c.engine.as_str(), c.model.as_str(), c.usage.as_str());
    let names = [
        "Engine",
        "Mode",
        "Pilot",
        "build",
        "tune",
        "start",
        "helper",
        "Base",
        "Car",
        "SportsCar",
        "run",
        "report",
        "helper",
        "Truck",
        "Van",
    ]
    .map(|n| c.name(n));
    let places = [
        (engine, 3, "struct"),
        (engine, 10, "enum"),
        (engine, 15, "trait"),
        (engine, 22, "function"),
        (engine, 44, "function"),
        (engine, 62, "function"),
        (engine, 72, "function"),
        (model, 1, "struct"),
        (model, 7, "struct"),
        (model, 14, "struct"),
        (usage, 5, "function"),
        (usage, 14, "function"),
        (usage, 22, "function"),
        (usage, 50, "struct"),
        (usage, 60, "struct"),
    ];
    let expected = places.iter().zip(&names);
    let expected: Vec<_> = expected.map(|((f, l, k), n)| (*f, *l, *k, n)).collect();
    assert_eq!(told, expected);
    assert_eq!(symbols[5].0, start);
    assert!(symbols[5].4.is_some(), "it says who sees it");
    let first = store.list_project_symbols(project, 3).await.unwrap();
    assert_eq!(first, symbols[..3]);
}

/// What an analysis wrote of the files and of the functions, read back: of one node, of the project, by
/// community. The next analysis takes its place.
pub async fn check_the_analysis_is_written_on_the_code(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id;
    let (core, models) = ((1, "core"), (2, "models"));
    let files = [
        ranked(&c.engine, (0.4, 0.9), core, 0.5),
        ranked(&c.usage, (0.3, 0.9), core, 0.25),
        ranked(&c.model, (0.2, 0.1), models, 0.0),
        ranked("/nowhere/at/all.rs", (1.0, 1.0), models, 0.0),
    ];
    store.batch_update_file_analytics(&files).await.unwrap();
    let start = c.start();
    let elsewhere = a_function(&c.elsewhere, &start.name, (1, 5));
    let functions = [(&c.run(), 0.5), (&start, 0.3), (&elsewhere, 0.6)].map(|(f, pagerank)| {
        FunctionAnalyticsUpdate {
            id: id_of(f),
            pagerank,
            betweenness: pagerank / 2.0,
            community_id: 7,
            clustering_coefficient: 0.125,
            component_id: 1,
        }
    });
    store
        .batch_update_function_analytics(&functions)
        .await
        .unwrap();

    let of = |id: String, kind: &'static str| async move {
        let row = store.get_node_analytics(&id, kind).await.unwrap()?;
        Some((
            row.pagerank,
            row.betweenness,
            row.community_id,
            row.community_label,
        ))
    };
    let label = |label: &str| Some(label.to_string());
    let engine = of(c.engine.clone(), "file").await;
    assert_eq!(engine, Some((Some(0.4), Some(0.9), Some(1), label("core"))));
    let readme = of(c.readme.clone(), "file").await;
    assert_eq!(readme, Some((None, None, None, None)), "never analysed");
    assert_eq!(of("/nowhere/at/all.rs".to_string(), "file").await, None);
    // Of the two functions of this name, the most central.
    let central = of(start.name.clone(), "function").await;
    assert_eq!(central, Some((Some(0.6), Some(0.3), Some(7), None)));

    let metrics = |id: String, kind: &'static str, project: Uuid| async move {
        store
            .get_node_gds_metrics(&id, kind, project)
            .await
            .unwrap()
    };
    let mine = metrics(start.name.clone(), "function", project)
        .await
        .unwrap();
    assert_eq!(
        (mine.pagerank, mine.clustering_coefficient),
        (Some(0.3), Some(0.125))
    );
    // `run` calls it, and it calls a helper: that a file holds it is no call.
    assert_eq!((mine.in_degree, mine.out_degree), (1, 1));
    assert_eq!(
        (mine.node_path, mine.node_type.as_str()),
        (start.name.clone(), "function")
    );
    let engine = metrics(c.engine.clone(), "file", project).await.unwrap();
    // The two files that import it: neither the project that holds it, nor a commit that changes it.
    assert_eq!((engine.in_degree, engine.fabric_pagerank), (2, None));
    store
        .create_import_relationship(&c.engine, &c.usage, "x")
        .await
        .unwrap();
    c.commit(store, 1, &[&[&c.engine, &c.usage]]).await.unwrap();
    store
        .compute_co_changed(project, None, 1, 100)
        .await
        .unwrap();
    let usage = metrics(c.usage.clone(), "file", project).await.unwrap();
    assert_eq!((usage.in_degree, usage.out_degree), (1, 1));
    assert!(metrics(c.engine.clone(), "file", c.other.id)
        .await
        .is_none());

    let ranks = |kind: &'static str| async move {
        let ranks = store.get_project_percentiles(project, kind).await;
        ranks.unwrap()
    };
    let of_files = ranks("file").await;
    assert_eq!((of_files.pagerank_p50, of_files.pagerank_p95), (0.3, 0.4));
    near(of_files.betweenness_mean, 1.9 / 3.0);
    let of_functions = ranks("function").await;
    let between = (of_functions.pagerank_p50, of_functions.betweenness_p80);
    assert_eq!(between, (0.5, 0.25));
    near(of_functions.betweenness_mean, 0.2);
    let values = store.get_all_pagerank_values(project).await.unwrap();
    assert_eq!(values, [0.2, 0.3, 0.4]);
    let bridges = store.get_top_bridges_by_betweenness(project, 2).await;
    let bridges = bridges.unwrap().into_iter();
    let bridges: Vec<_> = bridges.map(|b| (b.path, b.community_label)).collect();
    assert_eq!(
        bridges,
        [
            (c.usage.clone(), label("core")),
            (c.engine.clone(), label("core"))
        ]
    );
    let communities = || async {
        let found = store.get_project_communities(project).await.unwrap();
        let told = |r: CommunityRow| (r.community_id, r.community_label, r.file_count, r.key_files);
        found.into_iter().map(told).collect::<Vec<_>>()
    };
    let row = |id: i64, label: &str, files: &[&String]| {
        let files: Vec<String> = files.iter().map(|f| f.to_string()).collect();
        (id, label.to_string(), files.len(), files)
    };
    assert_eq!(
        communities().await,
        [
            row(1, "core", &[&c.engine, &c.usage]),
            row(2, "models", &[&c.model])
        ]
    );
    let asked = [
        c.model.clone(),
        c.engine.clone(),
        c.usage.clone(),
        c.readme.clone(),
    ];
    let affected = store.get_affected_communities(&asked).await.unwrap();
    assert_eq!(affected, ["core", "models"]);
    assert!(store
        .get_affected_communities(&[])
        .await
        .unwrap()
        .is_empty());

    // The next analysis finds the usage at the head of the models.
    let next = [ranked(&c.usage, (0.5, 0.0), models, 0.0)];
    store.batch_update_file_analytics(&next).await.unwrap();
    let the_models = row(2, "models", &[&c.usage, &c.model]);
    assert_eq!(
        communities().await,
        [the_models.clone(), row(1, "core", &[&c.engine])]
    );
    let next = [ranked(&c.readme, (0.0, 0.0), core, 0.0)];
    store.batch_update_file_analytics(&next).await.unwrap();
    let the_core = row(1, "core", &[&c.engine, &c.readme]);
    assert_eq!(communities().await, [the_models, the_core], "as large");
    // The one of all the layers is apart.
    let fabric = FabricFileAnalyticsUpdate {
        path: c.engine.clone(),
        fabric_pagerank: 0.7,
        fabric_betweenness: 0.6,
        fabric_community_id: 5,
        fabric_community_label: "all".to_string(),
        fabric_clustering_coefficient: 0.0,
    };
    store
        .batch_update_fabric_file_analytics(&[fabric])
        .await
        .unwrap();
    let engine = metrics(c.engine.clone(), "file", project).await.unwrap();
    assert_eq!(
        (engine.pagerank, engine.fabric_pagerank),
        (Some(0.4), Some(0.7))
    );
    assert_eq!(
        (engine.fabric_betweenness, engine.fabric_community_id),
        (Some(0.6), Some(5))
    );
    assert_eq!(engine.fabric_community_label, label("all"));
}

/// The shape of the surroundings of each file: its lists of numbers, the files that share it, how far each is
/// from the others of its community.
pub async fn check_the_files_have_a_shape(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id.to_string();
    let dna = [(&c.engine, vec![1.0, 0.5]), (&c.usage, vec![0.0, 0.25])];
    let updates = dna.clone().map(|(path, dna)| StructuralDnaUpdate {
        path: path.clone(),
        dna,
    });
    store.batch_update_structural_dna(&updates).await.unwrap();
    let by_path = |mut found: Vec<(String, Vec<f64>)>| {
        found.sort_by(|a, b| a.0.cmp(&b.0));
        found
    };
    let read = store.get_project_structural_dna(&project).await.unwrap();
    assert_eq!(by_path(read), dna.map(|(path, dna)| (path.clone(), dna)));
    let of_file = |project: String, path: String| async move {
        store
            .get_file_structural_dna(&project, &path)
            .await
            .unwrap()
    };
    assert_eq!(
        of_file(project.clone(), c.engine.clone()).await,
        Some(vec![1.0, 0.5])
    );
    assert_eq!(of_file(project.clone(), c.readme.clone()).await, None);
    assert_eq!(
        of_file(c.other.id.to_string(), c.engine.clone()).await,
        None
    );

    let prints = [
        (&c.engine, vec![0.0, 0.0], 4),
        (&c.model, vec![6.0, 8.0], 0),
        (&c.usage, vec![3.0, 4.0], 3),
    ];
    let updates = prints
        .clone()
        .map(|(path, fingerprint, _)| StructuralFingerprintUpdate {
            path: path.clone(),
            fingerprint,
        });
    store
        .batch_update_structural_fingerprints(&updates)
        .await
        .unwrap();
    let read = store.get_project_structural_fingerprints(&project).await;
    let expected = prints.clone().map(|(path, print, _)| (path.clone(), print));
    assert_eq!(by_path(read.unwrap()), expected);

    // A shape is a whole number that may not fit in a signed one.
    let shape = u64::MAX - 1;
    let cards = [
        a_card(&c.engine, (0.4, 0.0), shape),
        a_card(&c.usage, (0.3, 0.0), shape),
        a_card(&c.model, (0.2, 0.0), 7),
        a_card(&c.readme, (0.1, 0.0), 0),
    ];
    store.batch_save_context_cards(&cards).await.unwrap();
    let mut signals = store.get_project_file_signals(&project).await.unwrap();
    signals.sort_by(|a, b| a.path.cmp(&b.path));
    let told = |s: &FileSignalRecord| (s.path.clone(), s.wl_hash, s.function_count);
    let told: Vec<_> = signals.iter().map(told).collect();
    let shapes = prints.clone().map(|(path, _, functions)| {
        let shape = if *path == c.model { 7 } else { shape };
        (path.clone(), shape, functions)
    });
    assert_eq!(told, shapes);
    let alike = |at_least: usize| {
        let project = project.clone();
        async move {
            let found = store
                .find_isomorphic_groups(&project, at_least)
                .await
                .unwrap();
            let told = |g: IsomorphicGroup| (g.wl_hash, g.size, sorted(g.members));
            found.into_iter().map(told).collect::<Vec<_>>()
        }
    };
    let both = (shape, 2, vec![c.engine.clone(), c.usage.clone()]);
    assert_eq!(alike(2).await, std::slice::from_ref(&both));
    assert_eq!(alike(1).await, [both, (7, 1, vec![c.model.clone()])]);

    let communities = [
        ranked(&c.engine, (0.4, 0.0), (1, "core"), 0.0),
        ranked(&c.usage, (0.3, 0.0), (1, "core"), 0.0),
        ranked(&c.readme, (0.1, 0.0), (1, "core"), 0.0),
        ranked(&c.model, (0.2, 0.0), (2, "models"), 0.0),
    ];
    store
        .batch_update_file_analytics(&communities)
        .await
        .unwrap();
    let found = store.get_project_communities(c.project.id).await.unwrap();
    let told = |r: &CommunityRow| (r.community_id, r.file_count, r.unique_fingerprints);
    let told: Vec<_> = found.iter().map(told).collect();
    assert_eq!(told, [(1, 3, 1), (2, 1, 1)], "the readme has no shape");
    let drift = |warning: Option<f64>, critical: Option<f64>| async move {
        let report = store
            .compute_structural_drift(c.project.id, warning, critical)
            .await;
        report.unwrap()
    };
    let report = drift(None, None).await;
    let told: Vec<_> = report
        .drifting_files
        .iter()
        .map(|d| (&d.file_path, d.drift_distance, d.community_label.as_str()))
        .collect();
    // Each of the two is half of five away from the middle.
    assert_eq!(
        told,
        [
            (&c.engine, 2.5, "core"),
            (&c.usage, 2.5, "core"),
            (&c.model, 0.0, "models")
        ]
    );
    assert_eq!((report.warning_count, report.critical_count), (2, 0));
    assert_eq!(drift(Some(1.0), Some(2.0)).await.critical_count, 2);
}

/// What is counted of each file, then what follows of it, by the rules of `scores.rs`: how much it changes,
/// how much is known of it, how risky it is.
pub async fn check_the_files_are_scored(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id;
    c.commit(
        store,
        1,
        &[&[&c.engine, &c.usage], &[&c.engine], &[&c.engine, &c.model]],
    )
    .await
    .unwrap();
    let counted = c.a_commit(4);
    store.create_commit(&counted).await.unwrap();
    let lines = [touched(&c.engine, Some(10), Some(5))];
    store
        .create_commit_touches(&counted.hash, &lines)
        .await
        .unwrap();
    store
        .compute_co_changed(project, None, 1, 100)
        .await
        .unwrap();
    let churn = store.compute_churn_scores(project).await.unwrap();
    let told = |s: &FileChurnScore| {
        let counts = (s.commit_count, s.total_churn, s.co_change_count);
        (s.path.clone(), counts, s.churn_score)
    };
    let told: Vec<_> = churn.iter().map(told).collect();
    assert_eq!(
        told,
        [
            (c.engine.clone(), (4, 15, 2), 1.0),
            (c.usage.clone(), (1, 0, 1), 0.25),
            (c.model.clone(), (1, 0, 1), 0.25),
            (c.readme.clone(), (0, 0, 0), 0.0),
        ]
    );
    assert!(store.get_top_hotspots(project, 5).await.unwrap().is_empty());
    store.batch_update_churn_scores(&churn).await.unwrap();
    let hottest = store.get_top_hotspots(project, 2).await.unwrap();
    let hottest: Vec<_> = hottest
        .iter()
        .map(|s| (&s.path, s.commit_count, s.co_change_count, s.churn_score))
        .collect();
    assert_eq!(hottest, [(&c.engine, 4, 2, 1.0), (&c.usage, 1, 1, 0.25)]);

    let [on_engine, mut on_both, mut obsolete] =
        ["engine", "both", "obsolete"].map(|content| a_full_note(project, content));
    on_both.energy = 0.5;
    obsolete.status = NoteStatus::Obsolete;
    let file = |path| (EntityType::File, path);
    noted(store, &on_engine, &[file(&c.engine)]).await;
    noted(store, &on_both, &[file(&c.engine), file(&c.usage)]).await;
    noted(store, &obsolete, &[file(&c.model)]).await;
    let decision = a_dated_decision("which engine", 1);
    store.create_decision_global(&decision, None).await.unwrap();
    store
        .add_decision_affects(decision.id, "File", &c.engine, None)
        .await
        .unwrap();
    let known = store.compute_knowledge_density(project).await.unwrap();
    let told: Vec<_> = known
        .iter()
        .map(|s| (s.path.clone(), s.note_count, s.decision_count))
        .collect();
    assert_eq!(
        told,
        [
            (c.engine.clone(), 2, 1),
            (c.usage.clone(), 1, 0),
            (c.model.clone(), 0, 0),
            (c.readme.clone(), 0, 0),
        ]
    );
    near(known[0].knowledge_density, 1.0);
    near(known[1].knowledge_density, 0.5 / 3.5);
    near(known[3].knowledge_density, 0.0);
    store.batch_update_knowledge_density(&known).await.unwrap();
    let gaps = store.get_top_knowledge_gaps(project, 3).await.unwrap();
    let gaps: Vec<_> = gaps.iter().map(|s| (&s.path, s.note_count)).collect();
    assert_eq!(gaps, [(&c.readme, 0), (&c.model, 0), (&c.usage, 1)]);
    // The only note of the model is obsolete, and the only decision on the readme is deprecated.
    let mut deprecated = a_dated_decision("which readme", 2);
    deprecated.status = DecisionStatus::Deprecated;
    store
        .create_decision_global(&deprecated, None)
        .await
        .unwrap();
    store
        .add_decision_affects(deprecated.id, "File", &c.readme, None)
        .await
        .unwrap();
    for (path, density) in [
        (&c.engine, 1.0),
        (&c.usage, 1.0 / 3.0),
        (&c.model, 0.0),
        (&c.readme, 0.0),
    ] {
        let id = project.to_string();
        near(
            store.get_knowledge_density(path, &id).await.unwrap(),
            density,
        );
        let elsewhere = store
            .get_knowledge_density(path, &c.other.id.to_string())
            .await;
        near(elsewhere.unwrap(), 0.0);
    }
    store.delete_decision(deprecated.id).await.unwrap();

    // Of all the layers when they were analysed, else of the code alone.
    let ranks = [
        ranked(&c.engine, (0.1, 0.0), (1, "core"), 0.0),
        ranked(&c.usage, (0.3, 0.5), (1, "core"), 0.0),
        ranked(&c.model, (0.2, 0.25), (2, "models"), 0.0),
    ];
    store.batch_update_file_analytics(&ranks).await.unwrap();
    let fabric = FabricFileAnalyticsUpdate {
        path: c.engine.clone(),
        fabric_pagerank: 0.9,
        fabric_betweenness: 1.0,
        fabric_community_id: 1,
        fabric_community_label: "all".to_string(),
        fabric_clustering_coefficient: 0.0,
    };
    store
        .batch_update_fabric_file_analytics(&[fabric])
        .await
        .unwrap();
    let risks = store.compute_risk_scores(project).await.unwrap();
    let signals = |path: &String, (pagerank, betweenness), churn, density| RiskSignals {
        path: path.clone(),
        pagerank,
        churn,
        density,
        betweenness,
    };
    let expected = scores::risk(vec![
        signals(&c.readme, (0.0, 0.0), 0.0, 0.0),
        signals(&c.engine, (0.9, 1.0), 1.0, 1.0),
        signals(&c.model, (0.2, 0.25), 0.25, 0.0),
        signals(&c.usage, (0.3, 0.5), 0.25, 0.5 / 3.5),
    ]);
    let told = |s: &FileRiskScore| (s.path.clone(), s.risk_level.clone());
    let (found, wanted): (Vec<_>, Vec<_>) = (
        risks.iter().map(told).collect(),
        expected.iter().map(told).collect(),
    );
    assert_eq!(found, wanted);
    for (found, wanted) in risks.iter().zip(&expected) {
        near(found.risk_score, wanted.risk_score);
        near(found.factors.knowledge_gap, wanted.factors.knowledge_gap);
    }
    assert!(store.get_risk_summary(project).await.unwrap().is_null());
    store.batch_update_risk_scores(&risks).await.unwrap();
    let summary = store.get_risk_summary(project).await.unwrap();
    assert_eq!(summary["files_assessed"], 4);
    near(
        summary["max_risk_score"].as_f64().unwrap(),
        risks[0].risk_score,
    );
    let values = store.get_all_risk_score_values(project).await.unwrap();
    assert_eq!(values.len(), 4);
    assert!(values.is_sorted());
    // The model is alone in its community, and the readme in none.
    let vectors = store.get_community_risk_vectors(project).await.unwrap();
    assert_eq!(vectors.len(), 1);
    assert!(vectors[0].len() == 2 && vectors[0].is_sorted());

    store.delete_decision(decision.id).await.unwrap();
    forget(store, &[&on_engine, &on_both, &obsolete]).await;
}

/// The card of a file says all that it was given, until a change of the code puts it out of date with those
/// of the files next to it.
pub async fn check_the_files_have_a_card(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let (project, other) = (c.project.id.to_string(), c.other.id.to_string());
    let has = |project: String| async move { store.has_context_cards(&project).await.unwrap() };
    assert!(!has(project.clone()).await);
    let cards = [
        a_card(&c.engine, (0.4, 0.5), 42),
        a_card(&c.usage, (0.3, 0.0), 1),
        a_card(&c.model, (0.2, 0.0), 2),
        a_card("/nowhere/at/all.rs", (1.0, 1.0), 3),
    ];
    store.batch_save_context_cards(&cards).await.unwrap();
    assert!(has(project.clone()).await && !has(other.clone()).await);
    let card = |path: &String, project: &String| {
        let (path, project) = (path.clone(), project.clone());
        async move { store.get_context_card(&path, &project).await.unwrap() }
    };
    let read = card(&c.engine, &project).await.expect("it was given one");
    let as_json = |card: &ContextCard| serde_json::to_value(card).unwrap();
    assert_eq!(as_json(&read), as_json(&cards[0]));
    assert!(card(&c.engine, &other).await.is_none());
    assert!(card(&c.readme, &project).await.is_none());
    let asked = [c.usage.clone(), c.readme.clone(), c.engine.clone()];
    let several = store
        .get_context_cards_batch(&asked, &project)
        .await
        .unwrap();
    let several = sorted(several.into_iter().map(|c| c.path).collect());
    assert_eq!(several, [c.engine.clone(), c.usage.clone()]);

    let versions = || async {
        let mut versions = Vec::new();
        for path in [&c.engine, &c.usage, &c.model] {
            versions.push(card(path, &project).await.unwrap().cc_version);
        }
        versions
    };
    assert_eq!(versions().await, [1, 1, 1]);
    // The usage imports the engine, which the model imports.
    let changed = [c.usage.clone(), "/nowhere/at/all.rs".to_string()];
    store
        .invalidate_context_cards(&changed, &other)
        .await
        .unwrap();
    assert_eq!(versions().await, [1, 1, 1], "it is not of that project");
    store
        .invalidate_context_cards(&changed, &project)
        .await
        .unwrap();
    assert_eq!(versions().await, [-1, -1, 1]);
    assert!(has(project.clone()).await, "one of them is up to date");
    store.batch_save_context_cards(&cards).await.unwrap();
    assert_eq!(versions().await, [1, 1, 1]);
    let marked = store
        .invalidate_computed_properties(c.project.id, std::slice::from_ref(&c.model))
        .await;
    assert!(marked.unwrap() >= 2);
    assert_eq!(versions().await, [-1, 1, -1]);
    let none = store
        .invalidate_computed_properties(c.project.id, &[])
        .await;
    assert_eq!(none.unwrap(), 0);

    // A file of another project keeps its card, even next to one that changed.
    let theirs = a_card(&c.elsewhere, (0.1, 0.0), 4);
    store
        .batch_save_context_cards(std::slice::from_ref(&theirs))
        .await
        .unwrap();
    store
        .create_import_relationship(&c.usage, &c.elsewhere, "x")
        .await
        .unwrap();
    let changed = std::slice::from_ref(&c.usage);
    store
        .invalidate_context_cards(changed, &project)
        .await
        .unwrap();
    store
        .invalidate_computed_properties(c.project.id, changed)
        .await
        .unwrap();
    assert_eq!(card(&c.elsewhere, &other).await.unwrap().cc_version, 1);
    assert_eq!(versions().await, [-1, -1, -1]);
    assert!(!has(project.clone()).await, "none is up to date");

    // What changes with a file, or may well be linked to it, follows its changes as well.
    store.batch_save_context_cards(&cards).await.unwrap();
    let together: &[&String] = &[&c.usage, &c.readme];
    c.commit(store, 1, &[together]).await.unwrap();
    store
        .compute_co_changed(c.project.id, None, 1, 100)
        .await
        .unwrap();
    let foreseen = LinkPrediction {
        source: c.model.clone(),
        target: c.readme.clone(),
        plausibility: 0.9,
        signals: Vec::new(),
        suggested_relation: "IMPORTS".to_string(),
    };
    store
        .write_predicted_links(&project, &[foreseen])
        .await
        .unwrap();
    let changed = std::slice::from_ref(&c.readme);
    store
        .invalidate_context_cards(changed, &project)
        .await
        .unwrap();
    assert_eq!(versions().await, [1, 1, 1], "nothing imports it");
    store
        .invalidate_computed_properties(c.project.id, changed)
        .await
        .unwrap();
    assert_eq!(versions().await, [1, -1, -1]);
}

/// How central a file is, how near it are those that change with it, and the score of the most central.
pub async fn check_what_is_near_a_file(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id.to_string();
    assert_eq!(
        store
            .get_avg_multi_signal_score(c.project.id)
            .await
            .unwrap(),
        0.0
    );
    let ranks = [
        (&c.engine, (0.4, 0.5)),
        (&c.usage, (0.3, 0.25)),
        (&c.model, (0.2, 0.0)),
    ];
    let cards = ranks.map(|(path, ranks)| a_card(path, ranks, 0));
    store.batch_save_context_cards(&cards).await.unwrap();
    for (path, project, rank) in [
        (&c.engine, &project, 0.4),
        (&c.readme, &project, 0.0),
        (&c.engine, &c.other.id.to_string(), 0.0),
    ] {
        near(store.get_node_pagerank(path, project).await.unwrap(), rank);
    }
    let with_usage: [&[&String]; 3] = [
        &[&c.usage, &c.engine],
        &[&c.usage, &c.model],
        &[&c.usage, &c.readme],
    ];
    c.commit(store, 1, &with_usage).await.unwrap();
    store
        .compute_co_changed(c.project.id, None, 1, 100)
        .await
        .unwrap();
    // One import away; two, through the engine; out of reach.
    let close = store
        .get_bridge_proximity(&c.usage, &project)
        .await
        .unwrap();
    let expected = [
        (c.engine.clone(), 1.0),
        (c.model.clone(), 0.5),
        (c.readme.clone(), 0.0),
    ];
    assert_eq!(close, expected);
    let alone = store
        .get_bridge_proximity(&c.usage, &c.other.id.to_string())
        .await;
    assert!(alone.unwrap().is_empty());

    let churn = [FileChurnScore {
        path: c.usage.clone(),
        commit_count: 3,
        total_churn: 0,
        co_change_count: 3,
        churn_score: 0.8,
    }];
    store.batch_update_churn_scores(&churn).await.unwrap();
    let signals = |path: &String, (pagerank, betweenness), churn| Signals {
        path: path.clone(),
        pagerank,
        betweenness,
        churn,
        knowledge: 0.0,
    };
    let signals = ranks.map(|(path, ranks)| {
        let churn = if path == &c.usage { 0.8 } else { 0.0 };
        signals(path, ranks, churn)
    });
    let neighbours = |path: &str| if path == c.engine { 2 } else { 1 };
    let expected = scores::multi_signal(signals.to_vec(), neighbours);
    let score = store
        .get_avg_multi_signal_score(c.project.id)
        .await
        .unwrap();
    near(score, expected);
}

/// The processes that an analysis found, with their steps in order. A step goes with its function; the next
/// analysis starts by deleting them all.
pub async fn check_the_processes_of_the_code(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id;
    let [run, report, start] = [c.run(), c.report(), c.start()].map(|f| id_of(&f));
    let end = id_of(&helper(&c, &c.engine));
    let process = |name: &str, project: Uuid, steps: &[&String]| ProcessNode {
        id: c.name(name),
        label: format!("Process: {name}"),
        process_type: "cross_community".to_string(),
        step_count: steps.len() as u32,
        entry_point_id: steps[0].to_string(),
        terminal_id: steps[steps.len() - 1].to_string(),
        communities: vec![1, 2],
        project_id: Some(project),
    };
    let long = process("long", project, &[&run, &start, &end]);
    let mut short = process("short", project, &[&report, &run]);
    let caller = id_of(&c.caller());
    let other = process("other", c.other.id, &[&caller]);
    store
        .batch_upsert_processes(&[short.clone(), long.clone(), other.clone()])
        .await
        .unwrap();
    let step = |process: &ProcessNode, function: &str, place| {
        (process.id.clone(), function.to_string(), place)
    };
    let steps = [
        // Not in their order, one of them twice, and two that are nowhere.
        step(&long, &end, 3),
        step(&long, &run, 9),
        step(&long, &start, 2),
        step(&long, &run, 1),
        step(&long, "/nowhere/at/all.rs:f:1", 4),
        (c.name("nothing"), run.clone(), 1),
        step(&short, &report, 1),
        step(&short, &run, 2),
        step(&other, &caller, 1),
    ];
    store.batch_create_step_relationships(&steps).await.unwrap();
    let listed = |project: Uuid| async move { store.list_processes(project).await.unwrap() };
    let as_listed = |p: &ProcessNode, steps: usize| {
        serde_json::json!({
            "id": p.id,
            "label": p.label,
            "process_type": p.process_type,
            "entry_point": p.entry_point_id,
            "terminal": p.terminal_id,
            "step_count": steps,
        })
    };
    assert_eq!(
        listed(project).await,
        [as_listed(&long, 3), as_listed(&short, 2)]
    );
    let detail = |id: String| async move { store.get_process_detail(&id).await.unwrap() };
    let whole = detail(long.id.clone()).await.expect("it is there");
    assert_eq!(whole["label"], serde_json::json!(long.label));
    let expected = [
        (&run, "run", &c.usage, 1),
        (&start, "start", &c.engine, 2),
        (&end, "helper", &c.engine, 3),
    ];
    let expected = expected.map(|(id, name, file, place)| {
        serde_json::json!({
            "function_id": id,
            "name": c.name(name),
            "file_path": file,
            "order": place,
        })
    });
    assert_eq!(whole["steps"], serde_json::json!(expected));
    assert!(detail(c.name("nothing")).await.is_none());

    // Written again, it keeps its steps.
    short.label = "Another name".to_string();
    store
        .batch_upsert_processes(std::slice::from_ref(&short))
        .await
        .unwrap();
    assert_eq!(listed(project).await[1], as_listed(&short, 2));
    store.delete_file(&c.usage).await.unwrap();
    assert_eq!(
        listed(project).await,
        [as_listed(&long, 2), as_listed(&short, 0)]
    );
    let empty = detail(short.id.clone()).await.unwrap();
    assert_eq!(empty["steps"], serde_json::json!([]));

    assert_eq!(store.delete_project_processes(project).await.unwrap(), 2);
    assert_eq!(store.delete_project_processes(project).await.unwrap(), 0);
    assert!(listed(project).await.is_empty());
    assert_eq!(listed(c.other.id).await, [as_listed(&other, 1)]);

    // One that the next analysis finds in another project leaves the first.
    let moved = ProcessNode {
        project_id: Some(project),
        ..other
    };
    store
        .batch_upsert_processes(std::slice::from_ref(&moved))
        .await
        .unwrap();
    assert!(listed(c.other.id).await.is_empty());
    assert_eq!(listed(project).await, [as_listed(&moved, 1)]);
    assert_eq!(store.delete_project_processes(c.other.id).await.unwrap(), 0);
    assert_eq!(store.delete_project_processes(project).await.unwrap(), 1);
}

/// Two files are linked when strong synapses link a note of the one to a note of the other.
pub async fn check_synapses_link_the_files(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id;
    let [on_engine, on_usage] = ["engine", "usage"].map(|content| a_full_note(project, content));
    let of_other = a_full_note(c.other.id, "elsewhere");
    let file = |path| (EntityType::File, path);
    // A file of another project is what a file is linked to, never what is linked.
    noted(store, &on_engine, &[file(&c.engine), file(&c.elsewhere)]).await;
    noted(store, &on_usage, &[file(&c.usage)]).await;
    noted(store, &of_other, &[file(&c.elsewhere)]).await;
    store
        .create_synapses(on_engine.id, &[(on_usage.id, 0.8), (of_other.id, 0.5)])
        .await
        .unwrap();
    // Too weak.
    store
        .create_synapses(on_usage.id, &[(of_other.id, 0.2)])
        .await
        .unwrap();
    let mut linked = store.get_project_synapse_edges(project).await.unwrap();
    linked.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    let mut expected = vec![
        (c.engine.clone(), c.usage.clone(), 0.8),
        (c.engine.clone(), c.elsewhere.clone(), 0.5),
        (c.usage.clone(), c.engine.clone(), 0.8),
        (c.usage.clone(), c.elsewhere.clone(), 0.8),
    ];
    expected.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    assert_eq!(linked, expected);
    forget(store, &[&on_engine, &on_usage, &of_other]).await;
}

/// How a project goes, counted, then told by the rules of `health.rs`: its balance, its synapses, its state
/// before a maintenance, the help that its tasks need.
pub async fn check_a_project_is_measured(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id;
    let nothing = store
        .compute_scaffolding_level(project, None)
        .await
        .unwrap();
    assert_eq!(
        (nothing.task_success_rate, nothing.tasks_analyzed),
        (1.0, 0)
    );

    let [scarred, fine, mut dead] =
        ["scarred", "fine", "dead"].map(|content| a_full_note(project, content));
    dead.status = NoteStatus::Archived;
    dead.energy = 0.01;
    let of_other = a_full_note(c.other.id, "elsewhere");
    let file = |path| (EntityType::File, path);
    noted(store, &scarred, &[file(&c.engine), file(&c.usage)]).await;
    noted(store, &fine, &[]).await;
    // It covers nothing: it is no longer current.
    noted(store, &dead, &[file(&c.model)]).await;
    noted(store, &of_other, &[]).await;
    store.apply_scars(&[scarred.id], 0.5).await.unwrap();
    // One is strong, one says next to nothing, one leaves the project.
    let synapses = [(fine.id, 0.8), (dead.id, 0.05), (of_other.id, 0.5)];
    store.create_synapses(scarred.id, &synapses).await.unwrap();
    for _ in 0..2 {
        store.track_reactivation(&[scarred.id]).await.unwrap();
    }
    let churn = [(&c.engine, 1.0), (&c.model, 0.6), (&c.usage, 0.5)].map(|(path, churn_score)| {
        FileChurnScore {
            path: path.clone(),
            commit_count: 1,
            total_churn: 0,
            co_change_count: 0,
            churn_score,
        }
    });
    store.batch_update_churn_scores(&churn).await.unwrap();
    let plan = a_plan(project);
    store.create_plan(&plan).await.unwrap();
    store.link_plan_to_project(plan.id, project).await.unwrap();
    let tasks: Vec<TaskNode> = (0..5).map(|_| TaskNode::new("d".into())).collect();
    for (n, task) in tasks.iter().enumerate() {
        store.create_task(plan.id, task).await.unwrap();
        let ended = match n {
            0..=2 => TaskStatus::Completed,
            3 => TaskStatus::Failed,
            _ => TaskStatus::InProgress,
        };
        store.update_task_status(task.id, ended).await.unwrap();
    }
    store.increment_frustration(tasks[3].id, 0.4).await.unwrap();
    store.increment_frustration(tasks[4].id, 1.0).await.unwrap();
    let decision = a_dated_decision("which", 1);
    store.create_decision(tasks[0].id, &decision).await.unwrap();
    store
        .add_decision_affects(decision.id, "File", &c.engine, None)
        .await
        .unwrap();
    store.apply_scars(&[decision.id], 0.5).await.unwrap();

    let balance = Balance {
        files: 4,
        notes: 2,
        files_with_decisions: 1,
        decisions: 1,
        synapses: 3,
        hotspots: 2,
        covered_hotspots: 1,
        scarred: 2,
    };
    let told = |report: HomeostasisReport| serde_json::to_value(report).unwrap();
    let report = store.compute_homeostasis(project, None).await.unwrap();
    let expected = health::homeostasis(&balance, None);
    let pain = expected.pain_score;
    assert_eq!(told(report), told(expected));
    let asked = [("note_density".to_string(), 5.0, 6.0)];
    let report = store.compute_homeostasis(project, Some(&asked)).await;
    assert_eq!(
        told(report.unwrap()),
        told(health::homeostasis(&balance, Some(&asked)))
    );

    let network = store.get_neural_metrics(project).await.unwrap();
    assert_eq!(
        (network.active_synapses, network.weak_synapses_ratio),
        (2, 0.0)
    );
    near(network.avg_energy, 0.8);
    assert_eq!(
        (network.dead_notes_count, network.total_notes_count),
        (1, 2)
    );
    near(network.avg_reactivation_rate, 2.0);

    let help = store
        .compute_scaffolding_level(project, None)
        .await
        .unwrap();
    let experience = Experience {
        ended: 4,
        completed: 3,
        frustration: 0.1,
        scars: 0.25,
        pain,
    };
    let expected = health::scaffolding(&experience, None);
    near(help.competence_score, expected.competence_score);
    assert_eq!((help.level, help.tasks_analyzed), (expected.level, 4));
    let forced = store
        .compute_scaffolding_level(project, Some(3))
        .await
        .unwrap();
    assert_eq!((forced.level, forced.is_overridden), (3, true));

    let long = a_function(&c.usage, &c.name("long"), (200, 320));
    let nearly = a_function(&c.usage, &c.name("nearly"), (400, 500));
    store.batch_upsert_functions(&[long, nearly]).await.unwrap();
    let coming = SkillNode::new(Some(project), c.name("coming"));
    let mut gone = SkillNode::new(Some(project), c.name("gone"));
    gone.status = SkillStatus::Archived;
    for skill in [&coming, &gone] {
        store.create_skill(skill).await.unwrap();
    }
    let state = store.compute_maintenance_snapshot(project).await.unwrap();
    // One function too long; the readme, that nothing is linked to.
    near(state.health_score, health::code_health(1, 1));
    assert_eq!(
        (state.active_synapses, state.note_count, state.skill_count),
        (5, 2, 1)
    );
    let mean = [scarred.id, fine.id].map(|id| store.get_note(id));
    let mut energy = 0.0;
    for note in mean {
        energy += note.await.unwrap().unwrap().energy / 2.0;
    }
    near(state.mean_energy, energy);

    store.delete_plan(plan.id).await.unwrap();
    for skill in [coming.id, gone.id] {
        store.delete_skill(skill).await.unwrap();
    }
    forget(store, &[&scarred, &fine, &dead, &of_other]).await;
}

/// The functions that too many others call, the files that nothing is linked to, the most closely knit, and
/// how well what a conversation discussed tells what the next one will.
pub async fn check_the_health_of_the_code(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id;
    let more = a_call(&c.report(), &c.name("start"), 0.9, "import-resolved");
    store
        .batch_create_call_relationships(&[more], Some(project))
        .await
        .unwrap();
    let report = |callers: usize| async move {
        store
            .get_code_health_report(project, callers)
            .await
            .unwrap()
    };
    let health = report(2).await;
    let god = |f: &GodFunction| (f.name.clone(), f.file.clone(), f.in_degree, f.out_degree);
    let gods: Vec<_> = health.god_functions.iter().map(god).collect();
    assert_eq!(gods, [(c.name("start"), c.engine.clone(), 2, 1)]);
    assert_eq!(health.god_function_count, 1);
    assert_eq!(health.orphan_files, std::slice::from_ref(&c.readme));
    assert_eq!(health.orphan_file_count, 1);
    assert!(health.coupling_metrics.is_none(), "never analysed");
    let accuracy = health.prediction_accuracy.unwrap();
    assert_eq!((accuracy.sessions_analyzed, accuracy.accuracy), (0, 0.0));
    let all: Vec<_> = report(1)
        .await
        .god_functions
        .iter()
        .map(|f| f.in_degree)
        .collect();
    assert_eq!(all, [2, 1, 1, 1]);

    let files = [
        ranked(&c.engine, (0.4, 0.0), (1, "core"), 0.5),
        ranked(&c.usage, (0.3, 0.0), (1, "core"), 0.5),
        ranked(&c.model, (0.2, 0.0), (1, "core"), 0.0),
    ];
    store.batch_update_file_analytics(&files).await.unwrap();
    let together: &[&String] = &[&c.engine, &c.usage];
    c.commit(store, 1, &[together, together]).await.unwrap();
    store
        .compute_co_changed(project, None, 1, 100)
        .await
        .unwrap();
    let slug = Some(c.project.slug.as_str());
    let conversations = [
        ("first", 1, vec![&c.usage, &c.model]),
        ("second", 2, vec![&c.engine, &c.readme]),
        ("third", 3, vec![&c.usage]),
        ("silent", 4, vec![]),
    ];
    let mut sessions = Vec::new();
    for (title, n, discussed) in conversations {
        let session = a_session(slug, title, n);
        store.create_chat_session(&session).await.unwrap();
        let discussed: Vec<_> = discussed
            .iter()
            .map(|f| ("File".to_string(), f.to_string()))
            .collect();
        store.add_discussed(session.id, &discussed).await.unwrap();
        sessions.push(session.id);
    }
    let health = report(2).await;
    let knit = health.coupling_metrics.unwrap();
    near(knit.avg_clustering_coefficient, 1.0 / 3.0);
    assert_eq!(knit.max_clustering_coefficient, 0.5);
    assert_eq!(knit.most_coupled_file.as_ref(), Some(&c.engine));
    // From the usage, the engine but not the readme; from the engine, the usage.
    let accuracy = health.prediction_accuracy.unwrap();
    assert_eq!(
        (accuracy.hits, accuracy.total, accuracy.sessions_analyzed),
        (2, 3, 2)
    );
    near(accuracy.accuracy, 2.0 / 3.0);
    for session in sessions {
        store.delete_chat_session(session).await.unwrap();
    }

    // The most called first, wherever it is.
    let to_run = |f: &FunctionNode| a_call(f, &c.name("run"), 0.5, "fuzzy-global");
    let calls = [to_run(&c.start()), to_run(&helper(&c, &c.engine))];
    store
        .batch_create_call_relationships(&calls, Some(project))
        .await
        .unwrap();
    let gods = report(2).await.god_functions;
    let gods: Vec<_> = gods.iter().map(|f| (&f.name, f.in_degree)).collect();
    assert_eq!(gods, [(&c.name("run"), 3), (&c.name("start"), 2)]);

    // The first of them are told, and how many there are.
    let alone = (0..25).map(|n| format!("{}.{n:02}", c.readme));
    let alone: Vec<_> = alone.map(|path| a_file(&path, "text", project)).collect();
    store.batch_upsert_files(&alone).await.unwrap();
    for file in &alone {
        store
            .link_file_to_project(&file.path, project)
            .await
            .unwrap();
    }
    let called: Vec<_> = (0..12)
        .map(|n| a_function(&c.model, &c.name(&format!("called{n}")), (100 + n, 100 + n)))
        .collect();
    store.batch_upsert_functions(&called).await.unwrap();
    let calls = called
        .iter()
        .map(|f| a_call(&c.run(), &f.name, 0.5, "fuzzy-global"));
    let calls: Vec<_> = calls.collect();
    store
        .batch_create_call_relationships(&calls, Some(project))
        .await
        .unwrap();
    let health = report(1).await;
    assert_eq!(
        (health.god_functions.len(), health.god_function_count),
        (10, 16)
    );
    assert_eq!(
        (health.orphan_files.len(), health.orphan_file_count),
        (20, 26)
    );
    let mut paths: Vec<_> = alone
        .iter()
        .map(|file| &file.path)
        .chain([&c.readme])
        .collect();
    paths.sort_unstable();
    assert_eq!(health.orphan_files.iter().collect::<Vec<_>>(), paths[..20]);
}

/// What the personas of a project learned: how much of its files they know, how differently, and how what they
/// know holds together.
pub async fn check_what_the_personas_learned(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id;
    let learned = || async { store.get_learning_health(project).await.unwrap() };
    let nothing = learned().await;
    assert_eq!((nothing.persona_count, nothing.total_knows), (0, 0));
    assert_eq!((nothing.knows_coverage, nothing.synapse_health), (0.0, 0.0));

    let [knows_two, knows_one] = ["two", "one"].map(|name| a_persona(project, name));
    let mut archived = a_persona(project, "archived");
    archived.status = PersonaStatus::Archived;
    for persona in [&knows_two, &knows_one, &archived] {
        store.create_persona(persona).await.unwrap();
    }
    let known = [
        (&knows_two, &c.engine, 0.9),
        (&knows_two, &c.usage, 0.5),
        (&knows_one, &c.usage, 0.1),
        // Not a file of the project.
        (&knows_one, &c.elsewhere, 0.5),
    ];
    for (persona, file, weight) in known {
        store
            .add_persona_file(persona.id, file, weight)
            .await
            .unwrap();
    }
    let notes = ["a", "b", "c"].map(|content| a_full_note(project, content));
    for (note, persona) in notes.iter().zip([&knows_two, &knows_two, &knows_one]) {
        noted(store, note, &[]).await;
        store
            .add_persona_note(persona.id, note.id, 0.5)
            .await
            .unwrap();
    }
    // The note at the end of the second is known by nobody.
    let unknown = a_full_note(project, "unknown");
    noted(store, &unknown, &[]).await;
    let synapses = [(notes[1].id, 0.8), (unknown.id, 0.8)];
    store.create_synapses(notes[0].id, &synapses).await.unwrap();
    // The engine changes with the usage, and with the readme that nobody knows.
    let lists: [&[&String]; 2] = [&[&c.engine, &c.usage], &[&c.engine, &c.readme]];
    c.commit(store, 1, &lists).await.unwrap();
    store
        .compute_co_changed(project, None, 1, 100)
        .await
        .unwrap();
    let health = learned().await;
    near(
        health.knows_convergence,
        health::variance(&[0.9, 0.5, 0.1, 0.5]),
    );
    near(health.knows_coverage, 2.0 / 4.0);
    // One pair of the three is linked, both ways.
    near(health.synapse_health, 2.0 / 3.0);
    assert_eq!(health.co_change_coverage, 1.0);
    assert_eq!((health.persona_count, health.total_knows), (2, 4));
    for persona in [&knows_two, &knows_one, &archived] {
        store.delete_persona(persona.id).await.unwrap();
    }
    forget(store, &[&notes[0], &notes[1], &notes[2], &unknown]).await;
}

/// What couples two projects of a workspace: the files of one shape, the notes linked to the code of both, the
/// words that their notes share.
pub async fn check_the_projects_are_coupled(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let workspace = WorkspaceNode {
        id: Uuid::new_v4(),
        name: c.name("workspace"),
        slug: c.name("workspace").replace('_', "-"),
        description: None,
        created_at: Utc::now(),
        updated_at: None,
        metadata: serde_json::json!({}),
    };
    store.create_workspace(&workspace).await.unwrap();
    let matrix = || async { store.compute_coupling_matrix(workspace.id).await.unwrap() };
    store
        .add_project_to_workspace(workspace.id, c.project.id)
        .await
        .unwrap();
    let alone = matrix().await;
    assert_eq!((alone.project_count, alone.entries.len()), (1, 0));
    // One that has nothing in common with the two others, and is listed before them.
    let apart = ProjectNode {
        id: Uuid::new_v4(),
        name: format!("a {}", c.name("project")),
        slug: c.name("apart").replace('_', "-"),
        ..c.other.clone()
    };
    store.create_project(&apart).await.unwrap();
    for project in [c.other.id, apart.id] {
        store
            .add_project_to_workspace(workspace.id, project)
            .await
            .unwrap();
    }
    let cards = [
        (&c.engine, 42),
        (&c.usage, 42),
        (&c.model, 7),
        (&c.readme, 0),
        (&c.elsewhere, 42),
    ]
    .map(|(path, shape)| a_card(path, (0.1, 0.0), shape));
    store.batch_save_context_cards(&cards).await.unwrap();
    let tagged = |project: Uuid, status, tags: &[&str]| Note {
        tags: tags.iter().map(|t| t.to_string()).collect(),
        status,
        ..a_full_note(project, "n")
    };
    let of_one = tagged(c.project.id, NoteStatus::Active, &["graph", "index"]);
    let of_two = tagged(c.other.id, NoteStatus::Active, &["graph", "queue"]);
    let old = tagged(c.other.id, NoteStatus::Archived, &["index"]);
    let theirs = id_of(&a_function(&c.elsewhere, &c.name("start"), (1, 5)));
    let file = |path| (EntityType::File, path);
    noted(
        store,
        &of_one,
        &[file(&c.engine), (EntityType::Function, &theirs)],
    )
    .await;
    noted(store, &of_two, &[file(&c.elsewhere)]).await;
    noted(store, &old, &[]).await;
    let coupled = matrix().await;
    assert_eq!(
        (coupled.workspace_id, coupled.project_count),
        (workspace.id, 3)
    );
    // The most coupled first.
    let [entry, others @ ..] = &coupled.entries[..] else {
        panic!("three pairs: {coupled:?}")
    };
    let strengths: Vec<f64> = others.iter().map(|e| e.coupling_strength).collect();
    assert_eq!(strengths, [0.0, 0.0]);
    let both = sorted(vec![entry.project_a_id, entry.project_b_id]);
    assert_eq!(both, sorted(vec![c.project.id, c.other.id]));
    assert_eq!(
        (
            entry.signals.structural_twins,
            entry.signals.imported_skills
        ),
        (2, 0)
    );
    assert_eq!(entry.signals.shared_notes, 1);
    near(entry.signals.tag_overlap, 1.0 / 3.0);
    near(
        entry.coupling_strength,
        health::coupling_strength(&entry.signals),
    );
    store.delete_workspace(workspace.id).await.unwrap();
    forget(store, &[&of_one, &of_two, &old]).await;
}
