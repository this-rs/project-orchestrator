//! The feature graphs, on any backend: what one includes, how one is built from a function, what is
//! measured of them. On the small code base of `code_graph.rs`.

use chrono::{TimeZone, Utc};
use project_orchestrator::graph::models::FunctionAnalyticsUpdate;
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::GraphStore;
use uuid::Uuid;

use super::code_graph::{a_call, a_function, id_of, CodeBase, Parsed};
use super::knowledge::a_full_note;

/// A graph that someone composes: nothing says what function it comes from.
pub fn a_feature_graph(project: Uuid, name: &str) -> FeatureGraphNode {
    let at = Utc.timestamp_opt(1_700_000_000, 0).unwrap();
    FeatureGraphNode {
        id: Uuid::new_v4(),
        name: name.to_string(),
        description: None,
        project_id: project,
        created_at: at,
        updated_at: at,
        entity_count: None,
        entry_function: None,
        build_depth: None,
        include_relations: None,
        filter_community: None,
    }
}

/// What a graph includes, as `(kind, what designates it, role)`.
pub fn included(detail: &FeatureGraphDetail) -> Vec<(String, String, String)> {
    let entity = |e: &FeatureGraphEntity| {
        let role = e.role.clone().unwrap_or_default();
        (e.entity_type.clone(), e.entity_id.clone(), role)
    };
    let mut included: Vec<_> = detail.entities.iter().map(entity).collect();
    included.sort();
    included
}

fn expected(entities: &[(&str, &String, &str)]) -> Vec<(String, String, String)> {
    let entity = |(kind, id, role): &(&str, &String, &str)| {
        (kind.to_string(), id.to_string(), role.to_string())
    };
    let mut expected: Vec<_> = entities.iter().map(entity).collect();
    expected.sort();
    expected
}

fn relations(detail: &FeatureGraphDetail) -> Vec<(String, String, String)> {
    let relation = |r: &FeatureGraphRelation| {
        let (from, to) = (r.source_id.clone(), r.target_id.clone());
        (from, r.relation_type.clone(), to)
    };
    let mut relations: Vec<_> = detail.relations.iter().map(relation).collect();
    relations.sort();
    relations
}

async fn detail_of(store: &dyn GraphStore, id: Uuid) -> FeatureGraphDetail {
    let detail = store.get_feature_graph_detail(id).await.unwrap();
    detail.expect("the graph is there")
}

/// A file by its path, a symbol by its name in the project; twice is once, with the last role. Each is
/// shown as the code says it. What a graph includes goes when it is asked to, or with the code.
pub async fn check_a_feature_graph_includes_the_code(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let graph = a_feature_graph(c.project.id, "composed");
    store.create_feature_graph(&graph).await.unwrap();
    let mut later = a_feature_graph(c.project.id, "created later");
    later.created_at += chrono::Duration::seconds(10);
    later.updated_at = later.created_at;
    store.create_feature_graph(&later).await.unwrap();
    let project = Some(c.project.id);
    // A function that calls itself is not linked to another.
    let itself = a_call(&c.start(), &c.name("start"), 0.9, "same-file");
    store
        .batch_create_call_relationships(&[itself], project)
        .await
        .unwrap();
    let (start, engine) = (c.name("start"), c.name("Engine"));
    for (kind, id, role) in [
        ("file", &c.engine, None),
        ("file", &c.usage, Some("support")),
        ("function", &start, None),
        // The kind is not said as the graph writes it.
        ("Function", &start, Some("entry_point")),
        // No role leaves the one there is.
        ("function", &start, None),
        ("struct", &engine, Some("data_model")),
    ] {
        let added = store.add_entity_to_feature_graph(graph.id, kind, id, role, project);
        assert!(added.await.unwrap(), "{kind} {id}");
    }
    let other = store.add_entity_to_feature_graph(graph.id, "module", "m", None, project);
    assert!(other.await.is_err(), "a kind that no graph includes");
    // Not in the code, of the other project, in no graph.
    let elsewhere = Some(c.other.id);
    for (into, kind, id, project) in [
        (graph.id, "function", &c.name("nothing"), project),
        (graph.id, "file", &format!("{}.gone", c.engine), project),
        (graph.id, "struct", &engine, elsewhere),
        (Uuid::new_v4(), "function", &start, project),
    ] {
        let added = store.add_entity_to_feature_graph(into, kind, id, None, project);
        assert!(!added.await.unwrap(), "{kind} {id}");
    }
    let of_nobody = a_feature_graph(Uuid::new_v4(), "of no project");
    let refused = store.create_feature_graph(&of_nobody).await;
    assert!(refused.is_err());
    assert!(store
        .get_feature_graph(of_nobody.id)
        .await
        .unwrap()
        .is_none());

    let detail = detail_of(store, graph.id).await;
    let all = expected(&[
        ("File", &c.engine, ""),
        ("File", &c.usage, "support"),
        ("Function", &start, "entry_point"),
        ("Struct", &engine, "data_model"),
    ]);
    assert_eq!(included(&detail), all);
    assert!(detail.graph.updated_at > graph.updated_at);
    assert_eq!(detail.graph.entry_function, None);
    let shown = |id: &String| {
        let mut entities = detail.entities.iter();
        entities.find(|e| e.entity_id == *id).expect("included")
    };
    let function = shown(&start);
    assert_eq!(function.file_path.as_ref(), Some(&c.engine));
    assert_eq!(function.docstring.as_deref(), Some("Starts the engine."));
    assert_eq!(function.line_start, Some(62));
    assert_eq!(function.visibility.as_deref(), Some("public"));
    let signature = format!(
        "pub async fn {start}(mode: {}, fast: bool) -> bool",
        c.name("Mode")
    );
    assert_eq!(function.signature, Some(signature));
    let the_struct = shown(&engine);
    assert_eq!(the_struct.signature, Some(format!("pub struct {engine}")));
    let file = shown(&c.usage);
    assert_eq!(
        (&file.name, &file.signature),
        (&Some(c.usage.clone()), &None)
    );
    assert_eq!(file.importance_score, None, "nothing ranked this code");
    let imports = (c.usage.clone(), "IMPORTS".to_string(), c.engine.clone());
    assert_eq!(relations(&detail), [imports]);

    let listed = store.list_feature_graphs(project).await.unwrap();
    let counts: Vec<_> = listed.iter().map(|g| (g.id, g.entity_count)).collect();
    let last_changed_first = [(graph.id, Some(4)), (later.id, Some(0))];
    assert_eq!(counts, last_changed_first);

    // A note goes to its files, once.
    let note = a_full_note(c.project.id, "of the feature");
    store.create_note(&note).await.unwrap();
    for (of, linked) in [(graph.id, 2), (graph.id, 0), (later.id, 0)] {
        let of = of.to_string();
        let reached = store.propagate_note_via_feature_graph(note.id, &of);
        assert_eq!(reached.await.unwrap(), linked);
    }
    let anchors = store.get_note_anchors(note.id).await.unwrap();
    let mut files: Vec<_> = anchors.into_iter().map(|a| a.entity_id).collect();
    files.sort();
    assert_eq!(files, [&*c.engine, &*c.usage]);
    store.delete_note(note.id).await.unwrap();

    // Nobody built it from a function: there is nothing to walk again, and nothing changes.
    let walked = store.refresh_feature_graph(graph.id).await.unwrap();
    assert!(walked.is_none());
    assert_eq!(included(&detail_of(store, graph.id).await), all);

    // The name of a function is not that of a struct.
    for (name, removed) in [(&start, false), (&engine, true), (&engine, false)] {
        let taken_out = store
            .remove_entity_from_feature_graph(graph.id, "struct", name)
            .await;
        assert_eq!(taken_out.unwrap(), removed);
    }
    store.delete_file(&c.engine).await.unwrap();
    let left = expected(&[("File", &c.usage, "support")]);
    assert_eq!(included(&detail_of(store, graph.id).await), left);
    let listed = store.list_feature_graphs(project).await.unwrap();
    assert_eq!(listed[0].entity_count, Some(1));
    for graph in [graph.id, later.id] {
        store.delete_feature_graph(graph).await.unwrap();
    }
}

/// What surrounds a function: those that it calls and those that call it, their files, the types of these
/// and what they implement. Built again, it is what the code has become.
pub async fn check_a_feature_graph_is_built_from_a_function(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let (project, run) = (c.project.id, c.name("run"));
    let [start, helper, report] = ["start", "helper", "report"].map(|n| c.name(n));
    // It calls a function of the other project, and its file imports one: they are not of the feature.
    let out = a_call(&c.run(), &c.name("caller"), 0.5, "fuzzy-global");
    store
        .batch_create_call_relationships(&[out], None)
        .await
        .unwrap();
    for (from, to) in [(&c.usage, &c.elsewhere), (&c.engine, &c.readme)] {
        store
            .create_import_relationship(from, to, "x")
            .await
            .unwrap();
    }
    let build = |name: &'static str, entry: String, depth: u32, relations: Option<Vec<String>>| async move {
        let description = Some("what runs");
        store
            .auto_build_feature_graph(
                name,
                description,
                project,
                &entry,
                depth,
                relations.as_deref(),
                None,
            )
            .await
            .unwrap()
    };
    let whole = build("whole", run.clone(), 2, None).await;
    let whole = whole.expect("the function is there");
    let functions = [
        ("Function", &run, "entry_point"),
        ("Function", &start, "core_logic"),
        ("Function", &helper, "core_logic"),
        // The one of each of the two files.
        ("Function", &helper, "core_logic"),
        ("Function", &report, "core_logic"),
        ("File", &c.engine, "support"),
        ("File", &c.usage, "support"),
        // Imported.
        ("File", &c.readme, "support"),
    ];
    let (engine, mode, pilot) = (c.name("Engine"), c.name("Mode"), c.name("Pilot"));
    let types = [
        ("Struct", &engine, "data_model"),
        ("Enum", &mode, "data_model"),
        // Not the trait that no file of the project declares.
        ("Trait", &pilot, "trait_contract"),
    ];
    assert_eq!(
        included(&whole),
        expected(&[&functions[..], &types].concat())
    );
    let calls = |from: &String, to: &String| (from.clone(), "CALLS".to_string(), to.clone());
    let mut of_calls = relations(&whole);
    of_calls.retain(|(_, relation, _)| relation == "CALLS");
    let mut told = vec![
        calls(&run, &start),
        calls(&run, &helper),
        calls(&start, &helper),
        calls(&report, &run),
    ];
    told.sort();
    assert_eq!(of_calls, told);
    let graph = store.get_feature_graph(whole.graph.id).await.unwrap();
    let graph = graph.expect("it is written");
    assert_eq!(graph.entry_function, Some(run.clone()));
    assert_eq!(
        (graph.build_depth, graph.include_relations),
        (Some(2), None)
    );
    assert_eq!(graph.description.as_deref(), Some("what runs"));

    // Only what it is asked to follow, and five steps away at most.
    let implemented = Some(vec!["implements_trait".to_string()]);
    let of_types = build("types", run.clone(), 9, implemented).await.unwrap();
    assert_eq!(
        included(&of_types),
        expected(&[&functions[..7], &types].concat())
    );
    assert_eq!(of_types.graph.build_depth, Some(5));
    store.delete_feature_graph(of_types.graph.id).await.unwrap();
    let imports = Some(vec!["imports".to_string()]);
    let asked = build("asked", run.clone(), 2, imports.clone())
        .await
        .unwrap();
    assert_eq!(included(&asked), expected(&functions));
    let kept = store.get_feature_graph(asked.graph.id).await.unwrap();
    assert_eq!(kept.unwrap().include_relations, imports);

    // From nothing, nothing.
    let nothing = build("nothing", c.name("nowhere"), 2, None).await;
    assert!(nothing.is_none());
    let elsewhere = build("elsewhere", c.name("caller"), 2, None).await;
    assert!(elsewhere.is_none(), "a function of the other project");
    let listed = store.list_feature_graphs(Some(project)).await.unwrap();
    assert_eq!(listed.len(), 2);

    // The code changes: what is not reached any more leaves, what is comes.
    let added = a_function(&c.model, &c.name("drive"), (30, 35));
    let more = Parsed {
        functions: vec![added.clone()],
        calls: vec![a_call(&added, &run, 0.9, "import-resolved")],
        ..Default::default()
    };
    more.symbols(store).await.unwrap();
    store
        .batch_create_call_relationships(&more.calls, Some(project))
        .await
        .unwrap();
    let mut without = c.parsed();
    without.functions.retain(|f| f.name != report);
    store.delete_file(&c.usage).await.unwrap();
    without.sync(store).await.unwrap();
    store
        .batch_create_call_relationships(&more.calls, Some(project))
        .await
        .unwrap();
    let again = store.refresh_feature_graph(asked.graph.id).await.unwrap();
    let again = again.expect("it was built from a function");
    let drive = c.name("drive");
    let now = expected(&[
        ("Function", &run, "entry_point"),
        ("Function", &start, "core_logic"),
        ("Function", &helper, "core_logic"),
        ("Function", &helper, "core_logic"),
        ("Function", &drive, "core_logic"),
        ("File", &c.engine, "support"),
        ("File", &c.usage, "support"),
        ("File", &c.model, "support"),
        ("File", &c.readme, "support"),
    ]);
    assert_eq!(included(&again), now);
    assert_eq!(again.graph.id, asked.graph.id);

    // The function is gone: the graph says what it was, rather than nothing.
    store.delete_file(&c.usage).await.unwrap();
    let before = included(&detail_of(store, asked.graph.id).await);
    assert!(!before.is_empty());
    let lost = store.refresh_feature_graph(asked.graph.id).await;
    assert!(lost.is_err());
    assert_eq!(included(&detail_of(store, asked.graph.id).await), before);
    for graph in [whole.graph.id, asked.graph.id] {
        store.delete_feature_graph(graph).await.unwrap();
    }
}

/// The analysis gives the functions communities. A graph stays in that of its function, except for what is one call away,
/// unless it was asked not to; built again, it is as it was asked.
pub async fn check_a_feature_graph_is_built_again_as_it_was(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let (project, run) = (c.project.id, c.name("run"));
    // `run` calls `start`, which calls `far`.
    let far = a_function(&c.engine, &c.name("far"), (112, 115));
    let call = a_call(&c.start(), &far.name, 0.9, "same-file");
    let functions = std::slice::from_ref(&far);
    store.batch_upsert_functions(functions).await.unwrap();
    store
        .batch_create_call_relationships(&[call], Some(project))
        .await
        .unwrap();
    let communities = [(c.run(), 1), (c.start(), 2), (far.clone(), 2)];
    let communities = communities.map(|(function, community_id)| FunctionAnalyticsUpdate {
        id: id_of(&function),
        pagerank: 0.1,
        betweenness: 0.0,
        community_id,
        clustering_coefficient: 0.0,
        component_id: 0,
    });
    store
        .batch_update_function_analytics(&communities)
        .await
        .unwrap();
    for (bounded, reaches_far) in [(None, false), (Some(true), false), (Some(false), true)] {
        let built = store
            .auto_build_feature_graph("built", None, project, &run, 2, None, bounded)
            .await
            .unwrap()
            .expect("the function is there");
        let its = included(&built);
        let has = |name: &String| its.iter().any(|(_, id, _)| id == name);
        assert!(has(&c.name("start")), "one call away: {its:?}");
        assert_eq!(has(&far.name), reaches_far, "{bounded:?}: {its:?}");
        let kept = store.get_feature_graph(built.graph.id).await.unwrap();
        assert_eq!(kept.unwrap().filter_community, bounded);
        let again = store.refresh_feature_graph(built.graph.id).await.unwrap();
        assert_eq!(included(&again.unwrap()), its, "{bounded:?}");
        store.delete_feature_graph(built.graph.id).await.unwrap();
    }
}

/// How a graph holds together, what two share, and the functions that call and are called the most.
pub async fn check_feature_graphs_are_measured(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = Some(c.project.id);
    let [run, start, report, build] = ["run", "start", "report", "build"].map(|n| c.name(n));
    let graph = |name: &'static str, functions: Vec<String>| async move {
        let graph = a_feature_graph(c.project.id, name);
        store.create_feature_graph(&graph).await.unwrap();
        for function in functions {
            let role = Some("core_logic");
            store
                .add_entity_to_feature_graph(graph.id, "function", &function, role, project)
                .await
                .unwrap();
        }
        graph.id
    };
    let of_run = graph("of run", vec![run.clone(), start.clone()]).await;
    let of_report = graph(
        "of report",
        vec![run.clone(), report.clone(), build.clone()],
    )
    .await;
    let of_build = graph("of build", vec![build.clone()]).await;

    // `run` calls `start` inside, a helper outside, and is called from outside; `start` calls another
    // helper.
    let stats = store.get_feature_graph_statistics(of_run).await.unwrap();
    let stats = stats.expect("the graph is there");
    assert_eq!((stats.id, stats.entity_count), (of_run, 2));
    assert_eq!(stats.entity_breakdown["Function"], 2);
    assert_eq!(stats.role_breakdown["core_logic"], 2);
    assert_eq!(
        (stats.internal_edge_count, stats.external_edge_count),
        (1, 3)
    );
    assert_eq!((stats.cohesion, stats.coupling), (1.0, 0.75));
    let mut left = stats.exit_points;
    left.sort();
    assert_eq!(
        (stats.entry_points, left),
        (vec![run.clone()], vec![run.clone(), start.clone()])
    );

    let compared = store
        .compare_feature_graphs(of_run, of_report)
        .await
        .unwrap();
    let compared = compared.expect("both are there");
    let named = |entities: &[FeatureGraphEntity]| {
        let mut names: Vec<_> = entities.iter().map(|e| e.entity_id.clone()).collect();
        names.sort();
        names
    };
    assert_eq!(named(&compared.shared_entities), std::slice::from_ref(&run));
    assert_eq!(named(&compared.unique_to_a), std::slice::from_ref(&start));
    assert_eq!(
        named(&compared.unique_to_b),
        [build.clone(), report.clone()]
    );
    assert_eq!(compared.similarity, 0.25);
    let missing = store.compare_feature_graphs(of_run, Uuid::new_v4()).await;
    assert!(missing.unwrap().is_none());

    let close = |id: Uuid, at_least: f64| async move {
        let found = store.find_overlapping_feature_graphs(id, at_least).await;
        let found = found.unwrap().into_iter();
        found.map(|o| (o.id, o.overlap_ratio)).collect::<Vec<_>>()
    };
    assert_eq!(
        close(of_report, 0.0).await,
        [(of_build, 1.0), (of_run, 0.5)]
    );
    assert_eq!(close(of_report, 0.6).await, [(of_build, 1.0)]);
    assert!(close(Uuid::new_v4(), 0.0).await.is_empty());
    // One of another project shares the same function: it is not looked at.
    let of_other = a_feature_graph(c.other.id, "of the other");
    store.create_feature_graph(&of_other).await.unwrap();
    store
        .add_entity_to_feature_graph(of_other.id, "function", &run, None, None)
        .await
        .unwrap();
    assert_eq!(close(of_report, 0.0).await.len(), 2);
    store.delete_feature_graph(of_other.id).await.unwrap();

    // Three calls, then two; the greatest identifier first when they have as many.
    let most = store.get_top_entry_functions(c.project.id, 2).await;
    assert_eq!(most.unwrap(), [run.clone(), start.clone()]);
    let all = store
        .get_top_entry_functions(c.project.id, 50)
        .await
        .unwrap();
    assert!(
        !all.contains(&build),
        "nothing calls it, and it calls nothing"
    );
    for graph in [of_run, of_report, of_build] {
        store.delete_feature_graph(graph).await.unwrap();
    }
}

/// A list holds the graphs of some projects, or of all of them, by what they say, and in the order that is asked: each with how
/// much it includes.
pub async fn check_a_list_of_feature_graphs_is_the_one_asked(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let word = Uuid::new_v4().simple().to_string();
    let make = |project: Uuid, name: &str, seconds: i64| {
        let mut it = a_feature_graph(project, &format!("{name} {word}"));
        it.updated_at += chrono::Duration::seconds(seconds);
        it
    };
    let mut chat = make(c.project.id, "Chat", 1);
    chat.description = Some("What ONE says".into());
    let mut start = make(c.project.id, "about to start", 2);
    start.entry_function = Some("run_engine".into());
    let far = make(c.other.id, "Elsewhere", 3);
    for graph in [&chat, &start, &far] {
        store.create_feature_graph(graph).await.unwrap();
    }
    let project = Some(c.project.id);
    for path in [&c.engine, &c.usage] {
        let added = store.add_entity_to_feature_graph(chat.id, "file", path, None, project);
        assert!(added.await.unwrap());
    }
    // To include something is a change.
    let (chat, far, start) = ("Chat", "Elsewhere", "about");
    let both: &'static [Uuid] = vec![c.project.id, c.other.id].leak();
    let word: &'static str = word.leak();
    let list = |wanted: FeatureGraphsWanted<'static>, limit, offset| async move {
        let listed = store.list_feature_graphs_among(&wanted, limit, offset);
        let (page, total) = listed.await.unwrap();
        let one = |it: &FeatureGraphNode| {
            let name = it.name.split(' ').next().unwrap();
            (name.to_string(), it.entity_count.unwrap())
        };
        (page.iter().map(one).collect::<Vec<_>>(), total)
    };
    let said = |all: &[(&str, i64)]| {
        let all = all.iter().map(|(name, many)| (name.to_string(), *many));
        all.collect::<Vec<_>>()
    };
    let every = FeatureGraphsWanted {
        words: word,
        ..Default::default()
    };
    let last_changed = said(&[(chat, 2), (far, 0), (start, 0)]);
    assert_eq!(list(every, usize::MAX, 0).await, (last_changed.clone(), 3));
    let of_both = FeatureGraphsWanted {
        projects: Some(both),
        ..every
    };
    assert_eq!(list(of_both, 10, 0).await, (last_changed, 3));
    assert_eq!(list(of_both, 1, 1).await, (said(&[(far, 0)]), 3));
    let by = |sort| FeatureGraphsWanted { sort, ..of_both };
    let by_name = said(&[(start, 0), (chat, 2), (far, 0)]);
    assert_eq!(list(by(FeatureGraphSort::Name), 10, 0).await.0, by_name);
    let most = list(by(FeatureGraphSort::Entities), 1, 0).await;
    assert_eq!(most, (said(&[(chat, 2)]), 3));
    let of_one = FeatureGraphsWanted {
        projects: Some(&both[..1]),
        words: "",
        ..every
    };
    assert_eq!(list(of_one, 10, 0).await.1, 2);
    for (words, found) in [("one SAYS", chat), ("Run_Engine", start)] {
        let found = said(&[(found, if found == chat { 2 } else { 0 })]);
        let asked = FeatureGraphsWanted { words, ..of_one };
        assert_eq!(list(asked, 10, 0).await, (found, 1), "{words}");
    }
    let nowhere = FeatureGraphsWanted {
        projects: Some(&[]),
        ..every
    };
    assert_eq!(list(nowhere, 10, 0).await, (vec![], 0));
}
