//! The code graph on obrain (`src/obrain/code.rs` and `src/obrain/code/`): what only this backend does.
//! A write cut at any of its engine writes is, once the base is reopened, whole or absent; a symbol
//! keeps its node when it moves; a read sees one state of the graph while the sync writes the next.
//! And the sync itself, from files on a disk to the answers about them.
//!
//! The behaviour shared with Neo4j is in `tests/store_conformance.rs` (`code_graph_checks!`).
#![cfg(feature = "obrain-backend")]

mod common;

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use common::code_graph::{
    a_call, a_file, a_function, a_param, a_struct, an_impl, id_of, CodeBase, Parsed,
};
use common::on_obrain::application;
use obrain_common::types::{NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use project_orchestrator::meilisearch::mock::MockSearchStore;
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::obrain::{
    etiquettes, Creation, Durabilite, Interruption, ObrainGraphStore, MARQUEUR_PO, SCHEMA_PO,
};
use uuid::Uuid;

async fn open(path: &Path) -> ObrainGraphStore {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || ObrainGraphStore::open(path, Creation::Permise))
        .await
        .unwrap()
        .unwrap()
}

/// Closes the store and opens its base again.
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

/// The node of `label` whose `id` is this one.
fn node_of(db: &ObrainDB, label: &str, id: &str) -> NodeId {
    let is = |n: &NodeId| {
        let value = db.get_node(*n).and_then(|n| n.get_property("id").cloned());
        value.is_some_and(|v| v.as_str() == Some(id))
    };
    let mut nodes = etiquettes::noeuds(db, label).into_iter();
    nodes.find(is).expect("the node is on disk")
}

/// Everything the base holds of the code graph, a line per node and per edge: none is there twice.
fn graph(store: &ObrainGraphStore) -> BTreeSet<String> {
    let lines = store.graphe_de_code_pour_essai();
    let count = lines.len();
    let graph: BTreeSet<String> = lines.into_iter().collect();
    assert_eq!(graph.len(), count, "a node or an edge is there twice");
    graph
}

fn of<'g>(graph: &'g BTreeSet<String>, start: &str) -> Vec<&'g String> {
    graph
        .iter()
        .filter(|line| line.starts_with(start))
        .collect()
}

/// The lines that say an edge.
fn edges(graph: &BTreeSet<String>) -> BTreeSet<&String> {
    graph.iter().filter(|line| line.contains(")-[")).collect()
}

/// The lines that say a node, a file apart: its hash says how far the sync went.
fn symbols(graph: &BTreeSet<String>) -> BTreeSet<&String> {
    let file = |line: &&String| line.starts_with("(File ");
    let nodes = graph.iter().filter(|line| !line.contains(")-["));
    nodes.filter(|line| !file(line)).collect()
}

// ============================================================================
// What is on disk
// ============================================================================

/// Written, closed, opened again: the same graph. Written twice: the same graph, to the edge.
#[tokio::test]
async fn the_code_graph_is_on_disk_and_a_second_sync_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let base = CodeBase::new();
    let store = open(&path).await;
    base.write(&store).await.unwrap();
    let written = graph(&store);
    // 5 files, 9 functions, 4 structs, 1 enum, 4 impl blocks, 2 imports, the trait and the outer one.
    assert_eq!(
        written.len() - edges(&written).len(),
        5 + 9 + 4 + 1 + 4 + 2 + 2
    );

    let store = reopened(store, &path).await;
    assert_eq!(store.rapport_d_ouverture(), &Default::default());
    assert_eq!(graph(&store), written);
    base.parsed().sync(&store).await.unwrap();
    base.parsed_elsewhere().sync(&store).await.unwrap();
    assert_eq!(graph(&store), written, "the same files give the same graph");

    // What a migrated base holds of a symbol is what is written here: the properties of Neo4j.
    let start = of(&written, &format!("(Function {}", id_of(&base.start())))[0];
    for said in [
        "visibility=String(\"Public\")",
        "line_start=Int64(62)",
        "complexity=Int64(4)",
        "is_async=Bool(true)",
        "return_type=String(\"bool\")",
        "docstring=String(\"Starts the engine.\")",
        &format!("project_id=String(\"{}\")", base.project.id),
        &format!("stable_key=String(\"{}::", base.engine),
    ] {
        assert!(start.contains(said), "{said} in {start}");
    }
    assert!(
        !start.contains("owner_type"),
        "a free function has no owner: {start}"
    );
    store.close().await.unwrap();
}

/// A symbol whose file is not there is refused, and the rest of the call with it.
#[tokio::test]
async fn a_symbol_without_its_file_is_refused_before_anything_is_written() {
    let store = ObrainGraphStore::open_temporary().unwrap();
    let base = CodeBase::new();
    base.create(&store).await.unwrap();
    let parsed = base.parsed();
    store.batch_upsert_files(&parsed.files).await.unwrap();
    let before = graph(&store);
    let mut functions = parsed.functions.clone();
    functions.push(a_function("/not/written.rs", "lost", (1, 2)));
    let err = store.batch_upsert_functions(&functions).await.unwrap_err();
    assert!(format!("{err:#}").contains("/not/written.rs"), "{err:#}");
    assert_eq!(
        graph(&store),
        before,
        "not even the functions of the other files"
    );
    // More than a section holds, and the one that is refused comes last.
    let many = (0..600).map(|n| a_function(&base.usage, &format!("f{n}"), (3 * n + 1, 3 * n + 2)));
    let lost = functions.last().cloned();
    let functions: Vec<_> = many.chain(lost).collect();
    store.batch_upsert_functions(&functions).await.unwrap_err();
    assert_eq!(graph(&store), before);
    // What links nothing says nothing: an unknown caller, an unknown import, an unknown file.
    let lost = a_call(
        &a_function("/not/written.rs", "lost", (1, 2)),
        "build",
        0.5,
        "guess",
    );
    store
        .batch_create_call_relationships(&[lost], None)
        .await
        .unwrap();
    store
        .create_import_relationship(&base.engine, "/not/written.rs", "x")
        .await
        .unwrap();
    store
        .create_imports_symbol_relationship("no such import", "Engine", None)
        .await
        .unwrap();
    assert_eq!(graph(&store), before);
}

// ============================================================================
// Identity
// ============================================================================

/// Every function of `file`, by line, with its number of callers.
async fn callers_by_line(store: &ObrainGraphStore, file: &str) -> Vec<(String, u32, usize)> {
    let mut lines = Vec::new();
    for f in store.get_file_functions_summary(file).await.unwrap() {
        let id = format!("{file}:{}:{}", f.name, f.line);
        let callers = store.appelantes_pour_essai(&id).await.unwrap().len();
        lines.push((f.name, f.line, callers));
    }
    lines
}

/// An edit above a function moves it: it is the same one, with its callers. Neo4j creates another.
#[tokio::test]
async fn a_function_that_moved_keeps_its_node_and_its_callers() {
    let store = ObrainGraphStore::open_temporary().unwrap();
    let base = CodeBase::new();
    base.write(&store).await.unwrap();
    let nodes = store.noeuds_pour_mesure();
    let moved = FunctionNode {
        line_start: 80,
        line_end: 90,
        docstring: Some("Starts it.".into()),
        ..base.start()
    };
    store.upsert_function(&moved).await.unwrap();
    assert_eq!(store.noeuds_pour_mesure(), nodes, "no second node");
    let start = base.name("start");
    let lines = callers_by_line(&store, &base.engine).await;
    assert!(lines.contains(&(start.clone(), 80, 1)), "{lines:?}");
    assert!(store
        .get_callees(&id_of(&base.start()), 1)
        .await
        .unwrap()
        .is_empty());
    assert_eq!(store.get_callees(&id_of(&moved), 1).await.unwrap().len(), 1);
    // The imports as well.
    let mut import = base.parsed().imports[1].clone();
    import.line = 4;
    store.upsert_import(&import).await.unwrap();
    assert_eq!(store.noeuds_pour_mesure(), nodes);

    // At its place, with other parameters and another result: the same one again.
    let changed = FunctionNode {
        params: vec![a_param("mode", "u8")],
        return_type: None,
        ..moved.clone()
    };
    store.upsert_function(&changed).await.unwrap();
    assert_eq!(store.noeuds_pour_mesure(), nodes);
    let summary = store
        .get_file_functions_summary(&base.engine)
        .await
        .unwrap();
    let summary = summary.iter().find(|f| f.name == start).unwrap();
    assert_eq!(summary.signature, format!("async fn {start}(mode: u8)"));
    assert_eq!(
        store
            .appelantes_pour_essai(&id_of(&changed))
            .await
            .unwrap()
            .len(),
        1
    );
}

/// Functions of one name in one file: overloads are told apart by their parameters, the two sides of a
/// `#[cfg]` by their place; and what takes the place of one that is gone is not it.
#[tokio::test]
async fn functions_of_one_name_in_one_file_are_told_apart() {
    let store = ObrainGraphStore::open_temporary().unwrap();
    let base = CodeBase::new();
    base.create(&store).await.unwrap();
    let file = &base.engine;
    let files = [a_file(file, "rust", base.project.id)];
    store.batch_upsert_files(&files).await.unwrap();
    let on = |line, param: &str| FunctionNode {
        params: vec![a_param("x", param)],
        ..a_function(file, "on", (line, line + 1))
    };
    let caller = |name: &str, line| a_function(file, name, (line, line + 1));
    // Two overloads at 10 and 12, twins at 20 and 30.
    let twin = |line| a_function(file, "twin", (line, line + 5));
    let functions = [
        on(10, "int"),
        on(12, "str"),
        twin(20),
        twin(30),
        caller("main", 40),
    ];
    store.batch_upsert_functions(&functions).await.unwrap();
    let said = |lines: Vec<FunctionSummaryNode>| {
        let say = |f: FunctionSummaryNode| (f.signature, f.line);
        lines.into_iter().map(say).collect::<Vec<_>>()
    };
    let read = || async { said(store.get_file_functions_summary(file).await.unwrap()) };
    let line = |s: &str, line| (s.to_string(), line);
    let expected = [
        line("fn on(x: int)", 10),
        line("fn on(x: str)", 12),
        line("fn twin()", 20),
        line("fn twin()", 30),
        line("fn main()", 40),
    ];
    assert_eq!(read().await, expected);
    // The second twin, said alone and at its place, is not taken for the first.
    store.upsert_function(&twin(30)).await.unwrap();
    assert_eq!(read().await, expected);
    let nodes = store.noeuds_pour_mesure();

    // Two lines more at the top: the first overload is where the second one was.
    let functions = [
        on(12, "int"),
        on(14, "str"),
        twin(22),
        twin(32),
        caller("main", 42),
    ];
    store.batch_upsert_functions(&functions).await.unwrap();
    assert_eq!(store.noeuds_pour_mesure(), nodes, "each one moved");
    let lines: Vec<u32> = read().await.into_iter().map(|(_, line)| line).collect();
    assert_eq!(lines, [12, 14, 22, 32, 42]);
    assert_eq!(read().await[0], line("fn on(x: int)", 12));

    // The first one moves to the place of the second, of which nothing more is said: that one is gone.
    store.upsert_function(&on(14, "int")).await.unwrap();
    assert_eq!(store.noeuds_pour_mesure(), nodes - 1);
    assert_eq!(read().await[0], line("fn on(x: int)", 14));
    // Said twice in one call: the last word.
    let mut again = twin(22);
    again.line_end = 99;
    store
        .batch_upsert_functions(&[twin(22), again])
        .await
        .unwrap();
    assert_eq!(store.noeuds_pour_mesure(), nodes - 1);
    let twins = store.graphe_de_code_pour_essai();
    let twins: Vec<_> = twins
        .iter()
        .filter(|l| l.contains("line_end=Int64(99)"))
        .collect();
    assert_eq!(twins.len(), 1);
    // One that was not there as well.
    let fresh = |line_end| FunctionNode {
        line_end,
        ..caller("fresh", 60)
    };
    let twice = [fresh(61), fresh(66)];
    store.batch_upsert_functions(&twice).await.unwrap();
    assert_eq!(store.noeuds_pour_mesure(), nodes, "one more");
    let written = graph(&store);
    let ends = |end| {
        let end = format!("line_end=Int64({end})");
        written.iter().filter(|l| l.contains(&end)).count()
    };
    assert_eq!((ends(61), ends(66)), (0, 1));
}

/// Of several functions of one name in the project, a call from elsewhere goes to the last written. A
/// class that inherits from one of its own name does not inherit from itself.
#[tokio::test]
async fn a_name_that_several_have_is_the_last_one_written() {
    let store = ObrainGraphStore::open_temporary().unwrap();
    let base = CodeBase::new();
    base.create(&store).await.unwrap();
    let (project, id) = (base.project.id, base.project.id.to_string());
    let paths = ["one.rs", "two.rs", "three.rs"].map(|p| format!("{}/{p}", base.readme));
    let files = paths.clone().map(|p| a_file(&p, "rust", project));
    store.batch_upsert_files(&files).await.unwrap();
    let caller = a_function(&paths[0], "caller", (1, 2));
    let called = [&paths[2], &paths[1]].map(|p| a_function(p, "shared", (1, 2)));
    store.upsert_function(&caller).await.unwrap();
    for f in &called {
        store.upsert_function(f).await.unwrap();
    }
    // Said twice at once, before there is any link: one call, as it was said last.
    let call = [(0.1, "guess"), (0.3, "fuzzy-ambiguous")]
        .map(|(confidence, reason)| a_call(&caller, "shared", confidence, reason));
    for _ in 0..2 {
        store
            .batch_create_call_relationships(&call, Some(project))
            .await
            .unwrap();
        let calls = store
            .get_callees_with_confidence("caller", None)
            .await
            .unwrap();
        let said = (
            "shared".into(),
            paths[1].clone(),
            0.3,
            "fuzzy-ambiguous".into(),
        );
        assert_eq!(
            calls,
            [said],
            "one call, to the last written, twice as once"
        );
    }
    // Said again with more confidence: the same edge.
    let call = [a_call(&caller, "shared", 0.9, "import-resolved")];
    store
        .batch_create_call_relationships(&call, Some(project))
        .await
        .unwrap();
    let calls = store
        .get_callers_with_confidence("shared", Some(project))
        .await
        .unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!((calls[0].2, calls[0].3.as_str()), (0.9, "import-resolved"));

    let class = |path: &String| StructNode {
        name: "Same".into(),
        visibility: Visibility::Public,
        generics: vec![],
        file_path: path.clone(),
        line_start: 1,
        line_end: 2,
        docstring: None,
        parent_class: Some("Same".into()),
        interfaces: vec![],
    };
    let classes = [class(&paths[0]), class(&paths[1])];
    store.batch_upsert_structs(&classes).await.unwrap();
    let heritage =
        [&paths[0], &paths[1]].map(|p| ("Same".into(), p.clone(), "Same".into(), id.clone()));
    let inherits = async |heritage: &[(String, String, String, String)]| {
        store
            .batch_create_extends_relationships(heritage)
            .await
            .unwrap();
        let edges = store.graphe_de_code_pour_essai();
        let edges = edges.into_iter().filter(|l| l.contains("[EXTENDS"));
        edges.collect::<BTreeSet<_>>()
    };
    let from = |a: &str, b: &str| format!("(Struct {a}:Same)-[EXTENDS ]->(Struct {b}:Same)");
    let both = BTreeSet::from([from(&paths[0], &paths[1]), from(&paths[1], &paths[0])]);
    assert_eq!(inherits(&heritage).await, both, "never from itself");
    // Each inherits from the other: the way back is told, and not walked again.
    let told = store.get_class_hierarchy("Same", 5).await.unwrap();
    let parents = [
        (&paths[0], 1),
        (&paths[1], 1),
        (&paths[0], 2),
        (&paths[1], 2),
    ]
    .map(|(path, depth)| serde_json::json!({"name": "Same", "path": path, "depth": depth}));
    let told = told["parents"].as_array().unwrap().iter();
    let told: BTreeSet<String> = told.map(ToString::to_string).collect();
    assert_eq!(told, parents.iter().map(ToString::to_string).collect());
    store.delete_file(&paths[0]).await.unwrap();
    assert!(inherits(&heritage[1..]).await.is_empty(), "nor when alone");
}

/// A function that uses a type is linked to every type of that name; a block, to every trait of its
/// name that a file declares, and only then to one from elsewhere.
#[tokio::test]
async fn a_type_that_is_used_and_a_trait_that_is_implemented_are_all_those_of_their_name() {
    let store = ObrainGraphStore::open_temporary().unwrap();
    let base = CodeBase::new();
    base.write(&store).await.unwrap();
    let run = id_of(&base.run());
    // The last two: a function, and nothing.
    for name in ["Mode", "Engine", "Pilot", "helper", "Nowhere"] {
        let name = base.name(name);
        store
            .create_uses_type_relationship(&run, &name)
            .await
            .unwrap();
        store
            .create_uses_type_relationship(&run, &name)
            .await
            .unwrap();
    }
    let used = graph(&store);
    let used: Vec<_> = edges(&used)
        .into_iter()
        .filter(|l| l.contains("[USES_TYPE"))
        .map(|l| l.split("->(").nth(1).unwrap().split(' ').next().unwrap())
        .collect();
    assert_eq!(used, ["Enum", "Struct", "Trait"]);

    // A trait of the same name in the other project: the block of a third file has both.
    let pilot = base.name("Pilot");
    let declared = TraitNode {
        file_path: base.elsewhere.clone(),
        ..base.parsed().traits[0].clone()
    };
    store.upsert_trait(&declared).await.unwrap();
    let block = ImplNode {
        for_type: base.name("Mode"),
        trait_name: Some(pilot.clone()),
        ..base.parsed().impls[3].clone()
    };
    store.upsert_impl(&block).await.unwrap();
    let blocks = store.get_trait_implementors_detailed(&pilot).await.unwrap();
    let mode = blocks.iter().filter(|b| b.type_name == base.name("Mode"));
    assert_eq!(mode.count(), 2);
    // The outer trait is one node for the whole base, whoever implements it.
    let nodes = store.noeuds_pour_mesure();
    let block = ImplNode {
        for_type: base.name("Mode"),
        trait_name: Some(base.outer_trait()),
        ..base.parsed().impls[3].clone()
    };
    store.upsert_impl(&block).await.unwrap();
    assert_eq!(
        store.noeuds_pour_mesure(),
        nodes + 1,
        "the block, no second trait"
    );
    let types = store
        .find_trait_implementors(&base.name("Tunable"))
        .await
        .unwrap();
    assert_eq!(types, [base.name("Engine"), base.name("Mode")]);
    // Two blocks of one call for a trait that nobody had yet: the first writes it, the second finds it.
    let nodes = store.noeuds_pour_mesure();
    let blocks = ["Mode", "Engine"].map(|for_type| ImplNode {
        for_type: base.name(for_type),
        trait_name: Some("elsewhere::New".to_string()),
        ..base.parsed().impls[3].clone()
    });
    store.batch_upsert_impls(&blocks).await.unwrap();
    assert_eq!(store.noeuds_pour_mesure(), nodes + 3);
    // One from elsewhere is known by its whole path: another of the same name is another.
    let block = ImplNode {
        trait_name: Some("New".to_string()),
        ..blocks[0].clone()
    };
    store.upsert_impl(&block).await.unwrap();
    assert_eq!(store.noeuds_pour_mesure(), nodes + 5);

    // A trait of that name that a file declares comes before the one from elsewhere, written after it.
    let store = ObrainGraphStore::open_temporary().unwrap();
    base.create(&store).await.unwrap();
    base.parsed_elsewhere().sync(&store).await.unwrap();
    let tunable = base.name("Tunable");
    let declared = TraitNode {
        name: tunable.clone(),
        ..declared
    };
    store.upsert_trait(&declared).await.unwrap();
    base.parsed().sync(&store).await.unwrap();
    let id = store.find_trait_by_name(&tunable).await.unwrap();
    assert_eq!(id, Some(format!("{}:{tunable}", base.elsewhere)));
    let info = store.get_trait_info(&tunable).await.unwrap().unwrap();
    assert!(!info.is_external);
}

/// A block is for the type of its own file, else for the last written of its project. A trait from
/// elsewhere, whose crate was not known when it was written, has it from the next sync.
#[tokio::test]
async fn a_block_finds_its_type_and_the_crate_of_its_trait() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let base = CodeBase::new();
    let store = open(&path).await;
    base.write(&store).await.unwrap();
    let (engine, model, usage) = (&base.engine, &base.model, &base.usage);
    for file in [usage, model] {
        let same = a_struct(file, "Same", (90, 92));
        store.upsert_struct(&same).await.unwrap();
    }
    let blocks = [usage, engine].map(|file| an_impl(file, "Same", None, (94, 96)));
    store.batch_upsert_impls(&blocks).await.unwrap();
    let written = graph(&store);
    let of_same = of(&written, "(Impl ").into_iter();
    let of_same: Vec<_> = of_same
        .filter(|l| l.contains("[IMPLEMENTS_FOR") && l.contains(":Same:"))
        .cloned()
        .collect();
    let block = |from: &String, to: &String| {
        format!("(Impl {from}:impl:Same:self)-[IMPLEMENTS_FOR ]->(Struct {to}:Same)")
    };
    assert_eq!(of_same, [block(engine, model), block(usage, usage)]);
    store.close().await.unwrap();
    drop(store);

    let outer = format!("external:trait:{}", base.outer_trait());
    on_the_engine(&path, move |db| {
        db.set_node_property(
            node_of(db, "Trait", &outer),
            "source",
            Value::from("unknown"),
        );
    })
    .await;
    let store = open(&path).await;
    let source = async || {
        let info = store.get_trait_info(&base.name("Tunable")).await;
        info.unwrap().unwrap().source.unwrap()
    };
    assert_eq!(source().await, "unknown");
    base.parsed().sync(&store).await.unwrap();
    assert_ne!(source().await, "unknown");
    assert_eq!(graph(&store), written);
    store.close().await.unwrap();
}

/// A file is counted with the project that it names, whatever else contains it, and with no other once it
/// names another one.
#[tokio::test]
async fn a_file_is_counted_in_the_project_that_it_names() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let base = CodeBase::new();
    let store = open(&path).await;
    base.write(&store).await.unwrap();
    let projects = [base.project.id, base.other.id];
    // The files, those that the functions enter by, and those that are connected.
    let counted = async |store: &ObrainGraphStore| {
        let mut counts = Vec::new();
        for project in projects {
            let stats = store.get_language_stats_for_project(project).await;
            let files: usize = stats.unwrap().iter().map(|s| s.file_count).sum();
            let entries = store.get_entry_points(project, 10).await.unwrap().len();
            let connected = store.get_most_connected_files_for_project(project, 10);
            counts.push((files, entries, connected.await.unwrap().len()));
        }
        counts
    };
    assert_eq!(counted(&store).await, [(4, 1, 4), (1, 1, 1)]);
    store
        .link_file_to_project(&base.usage, base.other.id)
        .await
        .unwrap();
    assert_eq!(counted(&store).await, [(4, 1, 4), (1, 1, 1)]);
    let taken = a_file(&base.usage, "rust", base.other.id);
    store.upsert_file(&taken).await.unwrap();
    let expected = [(3, 0, 3), (2, 2, 2)];
    assert_eq!(counted(&store).await, expected);
    let store = reopened(store, &path).await;
    assert_eq!(counted(&store).await, expected);
    store.delete_file(&base.usage).await.unwrap();
    // `start` called something already, and nothing calls it any more.
    assert_eq!(counted(&store).await, [(3, 1, 3), (1, 1, 1)]);
    store.close().await.unwrap();
}

/// The order that Neo4j leaves open, and the edges that another tool may have drawn twice.
#[tokio::test]
async fn an_answer_is_in_order_and_an_edge_that_is_there_twice_counts_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let base = CodeBase::new();
    let store = open(&path).await;
    base.write(&store).await.unwrap();
    let (engine, model, usage) = (&base.engine, &base.model, &base.usage);
    // The files that the readme imports, from the last to the first.
    for to in [usage, model, engine] {
        store
            .create_import_relationship(&base.readme, to, "x")
            .await
            .unwrap();
    }
    let here = Some(base.project.id);
    let start = base.name("start");
    let said = |store: Arc<ObrainGraphStore>| {
        let (base, start) = (&base, &start);
        async move {
            let imports = store.get_file_direct_imports(&base.readme).await.unwrap();
            let imports: Vec<_> = imports.into_iter().map(|f| f.path).collect();
            let project = base.project.id;
            let connected = store.get_most_connected_files_for_project(project, 10);
            let connected = connected.await.unwrap().into_iter();
            let connected: Vec<_> = connected
                .map(|f| (f.path, f.imports, f.dependents))
                .collect();
            let most = [
                store.get_most_connected_files(10).await.unwrap(),
                store.get_most_connected_files(1).await.unwrap(),
            ];
            let callers = store.get_function_caller_count(start, here).await.unwrap();
            let calls = store
                .get_callers_with_confidence(start, here)
                .await
                .unwrap();
            let entries = store.get_entry_points(project, 10).await.unwrap();
            let references = store.find_symbol_references(start, 10, here).await.unwrap();
            let references = references.into_iter().map(|r| (r.file_path, r.line));
            let references: Vec<_> = references.collect();
            (
                (imports, connected, most),
                (callers, calls, entries, references),
            )
        }
    };
    let store = Arc::new(store);
    let once = said(store.clone()).await;
    let in_order = [engine, model, usage].map(String::clone);
    assert_eq!(once.0 .0, in_order);
    let connected = [
        (base.readme.clone(), 3, 0),
        (engine.clone(), 0, 3),
        (model.clone(), 1, 1),
        (usage.clone(), 1, 1),
    ];
    assert_eq!(once.0 .1, connected);
    assert_eq!(once.0 .2, [in_order.to_vec(), vec![engine.clone()]]);
    assert_eq!(once.1 .0, 1);
    store.close().await.unwrap();
    drop(store);

    on_the_engine(&path, |db| {
        let store = db.store();
        for label in ["File", "Function", "Import", "Impl", "Struct"] {
            for node in etiquettes::noeuds(db, label) {
                for (to, edge) in store.edges_from(node, Direction::Outgoing) {
                    let kind = store.edge_type(edge).unwrap().to_string();
                    let twin = db.create_edge(node, to, &kind);
                    for (key, value) in db.get_edge(edge).unwrap().properties.iter() {
                        db.set_edge_property(twin, key.as_str(), value.clone());
                    }
                }
            }
        }
    })
    .await;
    let store = Arc::new(open(&path).await);
    assert_eq!(said(store.clone()).await, once);
    store.close().await.unwrap();
}

// ============================================================================
// A stop anywhere
// ============================================================================

/// Runs `write` on a copy of the base that `prepare` made, stopped before its n-th engine write, for
/// every n; hands what the reopened base holds to `check`.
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
        store.close().await.unwrap();
        drop(store);
        std::fs::remove_dir_all(&path).unwrap();
    }
    unreachable!()
}

/// The graph of a code base that `parsed` was written over.
async fn once(base: &CodeBase, parsed: &[&Parsed]) -> BTreeSet<String> {
    let store = ObrainGraphStore::open_temporary().unwrap();
    base.write(&store).await.unwrap();
    for parsed in parsed {
        parsed.sync(&store).await.unwrap();
    }
    graph(&store)
}

/// The kinds of symbol, one call each: what `Parsed::symbols` writes, cut in parts.
fn by_kind(parsed: &Parsed) -> Vec<Parsed> {
    let files = parsed.files.clone();
    let part = |f: fn(&mut Parsed, &Parsed)| {
        let mut part = Parsed {
            files: files.clone(),
            ..Parsed::default()
        };
        f(&mut part, parsed);
        part
    };
    vec![
        part(|p, all| p.functions = all.functions.clone()),
        part(|p, all| p.structs = all.structs.clone()),
        part(|p, all| p.traits = all.traits.clone()),
        part(|p, all| p.enums = all.enums.clone()),
        part(|p, all| p.impls = all.impls.clone()),
        part(|p, all| p.imports = all.imports.clone()),
    ]
}

/// The same files later: everything says something else, and is elsewhere in its file. What had an owner
/// stays in its place, without it: a function that has neither its key nor its place is another one.
fn later(parsed: &Parsed) -> Parsed {
    let mut later = parsed.clone();
    for f in &mut later.functions {
        f.docstring = Some("Later.".into());
        if f.owner.take().is_none() {
            f.line_start += 100;
            f.line_end += 100;
        }
    }
    for s in &mut later.structs {
        s.line_end += 100;
        s.interfaces = vec!["Later".into()];
    }
    later.traits[0].line_end += 100;
    later.enums[0].variants.push("Later".into());
    later.impls.iter_mut().for_each(|i| i.line_end += 100);
    later.imports.iter_mut().for_each(|i| i.line += 100);
    for call in &mut later.calls {
        let (start, line) = call.caller_id.rsplit_once(':').unwrap();
        call.caller_id = format!("{start}:{}", line.parse::<u32>().unwrap() + 100);
    }
    later.imported_symbols = vec![];
    later
}

/// The symbols of a sync, created then rewritten: whatever the stop, each symbol is one that the whole
/// sync writes or one that was there, no edge leads to a half of one, and the files that were being
/// written have lost their hash. The next sync gives the graph of a sync that nothing stopped.
#[tokio::test]
async fn a_symbol_whose_write_is_cut_is_whole_or_absent() {
    let base = CodeBase::new();
    let parsed = base.parsed();
    let later = later(&parsed);
    let kinds = by_kind(&parsed).into_iter().zip(by_kind(&later));
    let written = once(&base, &[]).await;
    let mut steps = 0;
    for (rank, (first, second)) in kinds.enumerate() {
        // Created: everything of the kinds before is there.
        let before = by_kind(&parsed);
        steps += stopped_everywhere(
            async |s| {
                base.create(s).await.unwrap();
                s.batch_upsert_files(&parsed.files).await.unwrap();
                for part in &before[..rank] {
                    part.symbols(s).await.unwrap();
                }
            },
            async |s| first.symbols(s).await,
            async |step, s| {
                let left = graph(s);
                let context = format!("kind {rank}, step {step}");
                let known = symbols(&written);
                for line in symbols(&left) {
                    assert!(known.contains(line), "{context}: half of a symbol: {line}");
                }
                assert!(edges(&left).is_subset(&edges(&written)), "{context}");
                let unread = of(&left, "(File ");
                let unread = unread.iter().filter(|l| l.contains("hash=String(\"\")"));
                let unread = unread.count();
                assert_eq!(
                    unread,
                    s.rapport_d_ouverture().fichiers_a_relire,
                    "{context}"
                );
                parsed.sync(s).await.unwrap();
                base.parsed_elsewhere().sync(s).await.unwrap();
                assert_eq!(graph(s), written, "{context}");
            },
        )
        .await;

        // Rewritten: each is the former or the new one.
        let new = once(&base, &[&later]).await;
        steps += stopped_everywhere(
            async |s| base.write(s).await.unwrap(),
            async |s| second.symbols(s).await,
            async |step, s| {
                let left = graph(s);
                let context = format!("kind {rank} rewritten, step {step}");
                let known: BTreeSet<_> =
                    symbols(&written).into_iter().chain(symbols(&new)).collect();
                for line in symbols(&left) {
                    assert!(known.contains(line), "{context}: half of a rewrite: {line}");
                }
                assert_eq!(symbols(&left).len(), symbols(&written).len(), "{context}");
                later.sync(s).await.unwrap();
                assert_eq!(symbols(&graph(s)), symbols(&new), "{context}");
            },
        )
        .await;
    }
    assert!(steps > 400, "{steps} stops");
}

/// The links of a sync, drawn then drawn again with other properties: each is whole or absent, then the
/// former or the new one.
#[tokio::test]
async fn a_link_whose_write_is_cut_is_whole_or_absent() {
    let base = CodeBase::new();
    let parsed = base.parsed();
    let mut later = parsed.clone();
    for call in &mut later.calls {
        call.confidence = 0.1;
        call.reason = "later".into();
    }
    for import in &mut later.imported_files {
        import.2 = "later".into();
    }
    let written = once(&base, &[]).await;
    let new = once(&base, &[&later]).await;
    let created = stopped_everywhere(
        async |s| {
            base.create(s).await.unwrap();
            s.batch_upsert_files(&parsed.files).await.unwrap();
            parsed.symbols(s).await.unwrap();
        },
        async |s| parsed.links(s).await,
        async |step, s| {
            let left = graph(s);
            for edge in edges(&left) {
                assert!(
                    written.contains(edge),
                    "step {step}: half of a link: {edge}"
                );
            }
            parsed.sync(s).await.unwrap();
            base.parsed_elsewhere().sync(s).await.unwrap();
            assert_eq!(graph(s), written, "step {step}");
        },
    )
    .await;
    let changed = stopped_everywhere(
        async |s| base.write(s).await.unwrap(),
        async |s| later.links(s).await,
        async |step, s| {
            let left = graph(s);
            assert_eq!(edges(&left).len(), edges(&written).len(), "step {step}");
            for edge in edges(&left) {
                let known = written.contains(edge) || new.contains(edge);
                assert!(known, "step {step}: half of a link: {edge}");
            }
            later.sync(s).await.unwrap();
            assert_eq!(edges(&graph(s)), edges(&new), "step {step}");
        },
    )
    .await;
    // 11 links; 6 of them have properties, and all of these change.
    assert!(created >= 20 && changed >= 20, "{created}, {changed}");
}

/// A deletion: the file is there with everything it held, or nothing is left of it.
#[tokio::test]
async fn a_file_whose_deletion_is_cut_is_whole_or_gone() {
    let base = CodeBase::new();
    let written = once(&base, &[]).await;
    let gone = {
        let store = ObrainGraphStore::open_temporary().unwrap();
        base.write(&store).await.unwrap();
        store.delete_file(&base.engine).await.unwrap();
        graph(&store)
    };
    let steps = stopped_everywhere(
        async |s| base.write(s).await.unwrap(),
        async |s| s.delete_file(&base.engine).await,
        async |step, s| {
            let left = graph(s);
            let expected = if step == 1 { &written } else { &gone };
            assert_eq!(&left, expected, "step {step}");
            assert_eq!(
                s.rapport_d_ouverture().suppressions_achevees,
                usize::from(step > 1)
            );
        },
    )
    .await;
    // The mark, then each symbol with its edges, then the file with its own.
    assert!(steps > 40, "{steps}");

    // Several files in one call: a stop leaves whole files.
    stopped_everywhere(
        async |s| base.write(s).await.unwrap(),
        async |s| {
            let left = [base.engine.clone()];
            s.delete_stale_files(base.project.id, &left).await.map(drop)
        },
        async |step, s| {
            for path in [&base.usage, &base.model, &base.readme] {
                let there = s.get_file(path).await.unwrap().is_some();
                let held = |g: &BTreeSet<String>| {
                    let of_the_file = format!("file_path=String(\"{path}\")");
                    g.iter().filter(|l| l.contains(&of_the_file)).count()
                };
                let expected = if there { held(&written) } else { 0 };
                assert_eq!(held(&graph(s)), expected, "step {step}: {path}");
            }
            let left = [base.engine.clone()];
            s.delete_stale_files(base.project.id, &left).await.unwrap();
            assert_eq!(s.count_project_files(base.project.id).await.unwrap(), 1);
            assert_eq!(
                of(&graph(s), "(Import ").len(),
                0,
                "the imports go with their file"
            );
        },
    )
    .await;
}

/// A stop while opening repairs what a stop left: the next opening starts again, and ends.
#[tokio::test]
async fn a_symbol_without_its_identifier_is_deleted_wherever_it_is() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let base = CodeBase::new();
    let store = open(&path).await;
    base.write(&store).await.unwrap();
    let written = graph(&store);
    store.close().await.unwrap();
    drop(store);
    // A creation cut before its first edge, one after it; the file says that it was being written.
    let engine = base.engine.clone();
    on_the_engine(&path, move |db| {
        let is = |n: &NodeId| {
            let path = db
                .get_node(*n)
                .and_then(|n| n.get_property("path").cloned());
            path.is_some_and(|p| p.as_str() == Some(engine.as_str()))
        };
        let mut files = db.store().nodes_by_label("File").into_iter();
        let file = files.find(is).unwrap();
        db.create_node(&["Function"]);
        let started = db.create_node(&["Struct"]);
        db.create_edge(file, started, "CONTAINS");
        db.set_node_property(started, "name", Value::from("started"));
        db.set_node_property(file, "_en_cours", Value::from(true));
    })
    .await;
    let store = open(&path).await;
    let report = store.rapport_d_ouverture();
    assert_eq!(report.brouillons_supprimes, 2, "{report:?}");
    assert_eq!(report.fichiers_a_relire, 1, "{report:?}");
    let left = graph(&store);
    assert_eq!(symbols(&left), symbols(&written));
    assert_eq!(edges(&left), edges(&written));
    assert_eq!(
        store.get_file(&base.engine).await.unwrap().unwrap().hash,
        ""
    );
    // Repaired once: the next opening has nothing to say.
    let store = reopened(store, &path).await;
    assert_eq!(store.rapport_d_ouverture(), &Default::default());
    store.close().await.unwrap();
}

/// An edge without the lines that the identifiers of its ends hold: in a sync that is cut, some symbols
/// have moved and others have not.
fn without_lines(edge: &str) -> String {
    let segments = edge.split(':').map(|segment| {
        let rest = segment.trim_start_matches(|c: char| c.is_ascii_digit());
        let a_line = rest.len() < segment.len() && !rest.starts_with(char::is_alphanumeric);
        if a_line {
            rest
        } else {
            segment
        }
    });
    segments.collect::<Vec<_>>().join(":")
}

const ENV_KILL: &str = "PO_OBRAIN_CODE_GRAPH_KILL_DIR";

/// A process that syncs the same files over and over, now and later, killed with SIGKILL again and
/// again: whatever it was writing, the base opens, every symbol is one that a sync writes, and the next
/// sync gives the graph of a sync that nothing stopped.
#[tokio::test]
async fn a_sync_that_is_killed_is_ended_by_the_next_one() {
    let base = CodeBase::named("killed00", [Uuid::from_u128(1), Uuid::from_u128(2)]);
    let (now, later) = (base.parsed(), later(&base.parsed()));
    if let Ok(dir) = std::env::var(ENV_KILL) {
        let dir = std::path::PathBuf::from(dir);
        let store = open(&dir.join("base")).await;
        if store.get_project(base.project.id).await.unwrap().is_none() {
            base.create(&store).await.unwrap();
        }
        loop {
            later.sync(&store).await.unwrap();
            std::fs::write(dir.join("synced"), "").unwrap();
            now.sync(&store).await.unwrap();
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let written = once(&base, &[]).await;
    let moved = once(&base, &[&later]).await;
    assert_eq!(
        once(&base, &[&later, &now]).await,
        written,
        "there and back"
    );
    let known: BTreeSet<_> = symbols(&written)
        .into_iter()
        .chain(symbols(&moved))
        .collect();
    let drawn: BTreeSet<_> = edges(&written).into_iter().chain(edges(&moved)).collect();
    let drawn: BTreeSet<_> = drawn.into_iter().map(|e| without_lines(e)).collect();
    let mut repaired = 0;
    for round in 0..12 {
        let synced = dir.path().join("synced");
        std::fs::remove_file(&synced).ok();
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["a_sync_that_is_killed_is_ended_by_the_next_one", "--exact"])
            .env(ENV_KILL, dir.path())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        for _ in 0..1200 {
            if synced.exists() || child.try_wait().unwrap().is_some() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        tokio::time::sleep(std::time::Duration::from_millis(7 * round)).await;
        let stopped_by_itself = child.try_wait().unwrap();
        child.kill().unwrap(); // SIGKILL: no close, no flush
        child.wait().unwrap();
        assert!(
            stopped_by_itself.is_none(),
            "round {round}: the child failed"
        );

        let store = open(&path).await;
        let report = store.rapport_d_ouverture().clone();
        assert!(
            report.en_quarantaine.is_empty(),
            "round {round}: {report:?}"
        );
        repaired += usize::from(report != Default::default());
        let left = graph(&store);
        for line in symbols(&left) {
            assert!(
                known.contains(line),
                "round {round}: half of a symbol: {line}"
            );
        }
        for edge in edges(&left) {
            assert!(
                drawn.contains(&without_lines(edge)),
                "round {round}: {edge}"
            );
        }
        now.sync(&store).await.unwrap();
        base.parsed_elsewhere().sync(&store).await.unwrap();
        assert_eq!(graph(&store), written, "round {round}");
        store.close().await.unwrap();
    }
    println!("{repaired} openings out of 12 had something to repair");
}

const ENV_OPEN: &str = "PO_OBRAIN_CODE_GRAPH_OPEN_DIR";

/// A file of a thousand symbols was being deleted. The opening that ends this is killed in turn, each
/// time that it has deleted a few dozens of them, until one reaches its end: nothing is left of that
/// file, and nothing misses of the others.
#[tokio::test]
async fn an_opening_that_is_killed_is_ended_by_the_next_one() {
    if let Ok(dir) = std::env::var(ENV_OPEN) {
        let dir = std::path::PathBuf::from(dir);
        std::fs::write(dir.join("opening"), "").unwrap();
        let store = open(&dir.join("base")).await;
        return store.close().await.unwrap();
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let base = CodeBase::new();
    let store = open(&path).await;
    base.write(&store).await.unwrap();
    let written = graph(&store);
    let large = format!("{}/large.rs", base.readme);
    let file = a_file(&large, "rust", base.project.id);
    store.upsert_file(&file).await.unwrap();
    let functions: Vec<_> = (0..1_000)
        .map(|n| a_function(&large, &format!("f{n}"), (3 * n + 1, 3 * n + 2)))
        .collect();
    store.batch_upsert_functions(&functions).await.unwrap();
    store.close().await.unwrap();
    drop(store);
    on_the_engine(&path, move |db| {
        let is = |n: &NodeId| {
            let path = db
                .get_node(*n)
                .and_then(|n| n.get_property("path").cloned());
            path.is_some_and(|p| p.as_str() == Some(large.as_str()))
        };
        let mut files = db.store().nodes_by_label("File").into_iter();
        let file = files.find(is).unwrap();
        db.set_node_property(file, "_suppression", Value::from(true));
    })
    .await;

    let opening = dir.path().join("opening");
    let log = path.join("substrate.wal");
    let size = || std::fs::metadata(&log).map_or(0, |log| log.len());
    let mut killed = 0;
    loop {
        std::fs::remove_file(&opening).ok();
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "an_opening_that_is_killed_is_ended_by_the_next_one",
                "--exact",
            ])
            .env(ENV_OPEN, dir.path())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let mut before = None;
        let ended = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break status.success();
            }
            // It writes a hundred bytes or so per symbol.
            if opening.exists() && size() > *before.get_or_insert_with(size) + 10_000 {
                break false;
            }
            tokio::time::sleep(std::time::Duration::from_micros(200)).await;
        };
        if ended {
            break;
        }
        child.kill().ok(); // SIGKILL
        child.wait().unwrap();
        killed += 1;
    }
    assert!(killed > 0, "the opening wrote less than it was let to");
    println!("{killed} openings were killed before their end");
    let store = open(&path).await;
    assert!(store.rapport_d_ouverture().en_quarantaine.is_empty());
    assert_eq!(graph(&store), written);
    store.close().await.unwrap();
}

/// Stale files go by sections: one that another project takes meanwhile is not stale any more.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_file_that_another_project_takes_while_the_stale_ones_go_stays() {
    let store = Arc::new(ObrainGraphStore::open_temporary().unwrap());
    let base = CodeBase::new();
    base.create(&*store).await.unwrap();
    let (project, other) = (base.project.id, base.other.id);
    let paths: Vec<String> = (0..2_000)
        .map(|k| format!("{}/{k:04}.rs", base.readme))
        .collect();
    let files: Vec<_> = paths.iter().map(|p| a_file(p, "rust", project)).collect();
    store.batch_upsert_files(&files).await.unwrap();
    let going = {
        let store = store.clone();
        tokio::spawn(async move { store.delete_stale_files(project, &[]).await })
    };
    while store.get_file(&paths[0]).await.unwrap().is_some() {
        tokio::task::yield_now().await;
    }
    let taken = &paths[1_999];
    store.delete_file(taken).await.unwrap();
    store
        .upsert_file(&a_file(taken, "rust", other))
        .await
        .unwrap();
    assert!(!going.is_finished(), "it came too late to see anything");
    let (count, _, gone) = going.await.unwrap().unwrap();
    assert_eq!((count, gone.len()), (1_999, 1_999));
    assert_eq!(store.count_project_files(project).await.unwrap(), 0);
    let taken = store.get_file(taken).await.unwrap().unwrap();
    assert_eq!(taken.project_id, Some(other));
}

// ============================================================================
// Sizes, and cleanings
// ============================================================================

/// More symbols than a section holds, a file that has more than one by itself: all of them, once.
#[tokio::test]
async fn a_call_larger_than_a_section_writes_everything_once() {
    let store = ObrainGraphStore::open_temporary().unwrap();
    let base = CodeBase::new();
    base.create(&store).await.unwrap();
    let project = base.project.id;
    let files: Vec<FileNode> = (0..30)
        .map(|k| a_file(&format!("{}/{k}.rs", base.readme), "rust", project))
        .collect();
    store.batch_upsert_files(&files).await.unwrap();
    let mut functions = Vec::new();
    for (k, file) in files.iter().enumerate() {
        let count = if k == 0 { 2_300 } else { 40 };
        let one = |n: u32| a_function(&file.path, &format!("f{k}_{n}"), (3 * n + 1, 3 * n + 2));
        functions.extend((0..count).map(one));
    }
    let calls: Vec<_> = functions
        .iter()
        .map(|f| a_call(f, "f0_7", 0.5, "fuzzy-unique"))
        .collect();
    for _ in 0..2 {
        store.batch_upsert_functions(&functions).await.unwrap();
        let nodes = store.noeuds_pour_mesure();
        assert_eq!(nodes, 2 + files.len() + functions.len());
        store
            .batch_create_call_relationships(&calls, Some(project))
            .await
            .unwrap();
        let callers = store.get_function_caller_count("f0_7", None).await.unwrap();
        assert_eq!(callers as usize, functions.len() - 1, "all but itself");
    }
}

/// The three cleanings of the calls, on a base that has something to clean.
#[tokio::test]
async fn the_calls_that_should_not_be_there_go() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let base = CodeBase::new();
    let store = open(&path).await;
    base.write(&store).await.unwrap();
    assert_eq!(store.cleanup_cross_project_calls().await.unwrap(), 0);
    assert_eq!(store.cleanup_builtin_calls().await.unwrap(), 0);
    assert_eq!(store.migrate_calls_confidence().await.unwrap(), 0);
    let written = graph(&store);
    let word = a_function(&base.engine, "println", (90, 91));
    store.upsert_function(&word).await.unwrap();
    store.close().await.unwrap();
    drop(store);
    let (run, caller, start) = (
        id_of(&base.run()),
        id_of(&base.caller()),
        id_of(&base.start()),
    );
    let word = id_of(&word);
    on_the_engine(&path, move |db| {
        let of = |id: &str| node_of(db, "Function", id);
        // From a project to another, to a word of the language, and one without confidence.
        db.create_edge(of(&caller), of(&start), "CALLS");
        db.create_edge(of(&run), of(&word), "CALLS");
        let store = db.store();
        for (to, edge) in store.edges_from(of(&run), Direction::Outgoing) {
            if to == of(&start) && store.edge_type(edge).as_deref() == Some("CALLS") {
                db.remove_edge_property(edge, "confidence");
                db.remove_edge_property(edge, "reason");
            }
        }
    })
    .await;
    let store = open(&path).await;
    let start = base.name("start");
    let here = Some(base.project.id);
    // Until then, it is given the confidence of a guess, and the reason that nobody knows.
    let calls = store
        .get_callers_with_confidence(&start, here)
        .await
        .unwrap();
    assert_eq!((calls[0].2, calls[0].3.as_str()), (0.5, "unknown"));
    assert_eq!(store.cleanup_cross_project_calls().await.unwrap(), 1);
    assert_eq!(store.cleanup_builtin_calls().await.unwrap(), 1);
    assert_eq!(store.migrate_calls_confidence().await.unwrap(), 1);
    let calls = store
        .get_callers_with_confidence(&start, here)
        .await
        .unwrap();
    assert_eq!((calls[0].2, calls[0].3.as_str()), (0.5, "fuzzy-global"));
    for again in [
        store.cleanup_cross_project_calls().await.unwrap(),
        store.cleanup_builtin_calls().await.unwrap(),
        store.migrate_calls_confidence().await.unwrap(),
    ] {
        assert_eq!(again, 0);
    }
    assert_eq!(
        edges(&graph(&store)).len(),
        edges(&written).len() + 1,
        "the word's file"
    );
    store.close().await.unwrap();
}

/// Everything a sync wrote goes, with what stands on it; the projects and the notes stay.
#[tokio::test]
async fn cleaning_everything_leaves_the_projects_and_nothing_of_the_code() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let base = CodeBase::new();
    let store = open(&path).await;
    base.write(&store).await.unwrap();
    let feature = FeatureGraphNode {
        id: Uuid::new_v4(),
        name: "start".into(),
        description: None,
        project_id: base.project.id,
        created_at: chrono::Utc::now(),
        updated_at: chrono::Utc::now(),
        entity_count: None,
        entry_function: None,
        build_depth: None,
        include_relations: None,
        filter_community: None,
    };
    store.create_feature_graph(&feature).await.unwrap();
    let written = graph(&store);
    store.close().await.unwrap();
    drop(store);
    // What the analysis writes, what opening cannot read, and what another tool left under no file.
    let (graph_id, start) = (feature.id.to_string(), id_of(&base.start()));
    on_the_engine(&path, move |db| {
        let start = node_of(db, "Function", &start);
        db.create_edge(
            node_of(db, "FeatureGraph", &graph_id),
            start,
            "INCLUDES_ENTITY",
        );
        let process = db.create_node(&["Process"]);
        db.set_node_property(process, "id", Value::from("process"));
        db.create_edge(process, start, "STEP_IN_PROCESS");
        let unreadable = db.create_node(&["File"]);
        db.set_node_property(unreadable, "path", Value::from("/unreadable.rs"));
        let lone = db.create_node(&["Enum"]);
        db.set_node_property(lone, "id", Value::from("lone"));
    })
    .await;
    let store = open(&path).await;
    assert_eq!(store.rapport_d_ouverture().en_quarantaine.len(), 1);
    let nodes = store.noeuds_pour_mesure();
    let deleted = store.cleanup_sync_data().await.unwrap();
    assert_eq!(store.noeuds_pour_mesure(), 2, "the two projects");
    // The nodes, and the edges of the code: those of the graph as written, and the two drawn above.
    assert_eq!(deleted as usize, nodes - 2 + edges(&written).len() + 2);
    assert!(graph(&store).is_empty());
    assert!(store.get_file(&base.engine).await.unwrap().is_none());
    assert_eq!(store.count_project_files(base.project.id).await.unwrap(), 0);
    assert!(store.list_feature_graphs(None).await.unwrap().is_empty());
    assert_eq!(store.cleanup_sync_data().await.unwrap(), 0);
    // And the base is ready for a sync, the file that was unreadable included.
    base.parsed().sync(&store).await.unwrap();
    base.parsed_elsewhere().sync(&store).await.unwrap();
    assert_eq!(graph(&store), written);
    let file = a_file("/unreadable.rs", "rust", base.project.id);
    store.upsert_file(&file).await.unwrap();
    assert!(store.get_file("/unreadable.rs").await.unwrap().is_some());
    store.delete_file("/unreadable.rs").await.unwrap();
    let store = reopened(store, &path).await;
    assert!(store.rapport_d_ouverture().en_quarantaine.is_empty());
    store.close().await.unwrap();
}

/// The shortest cycles first, each once, ten at most.
#[tokio::test]
async fn the_import_cycles_are_answered_once_the_shortest_first() {
    let store = ObrainGraphStore::open_temporary().unwrap();
    let base = CodeBase::new();
    base.create(&store).await.unwrap();
    let project = base.project.id;
    let path = |k: usize| format!("{}/{k:02}.rs", base.readme);
    let files: Vec<_> = (0..20).map(|k| a_file(&path(k), "rust", project)).collect();
    store.batch_upsert_files(&files).await.unwrap();
    let import = |from, to| (path(from), path(to), "x".to_string());
    // 3 → 1 → 2 → 3, and 4 ⇄ 5; 6 leads to them, and to a cycle of six files, too long.
    let mut imports = vec![
        import(3, 1),
        import(1, 2),
        import(2, 3),
        import(5, 4),
        import(4, 5),
    ];
    imports.extend([import(6, 1), import(6, 4)]);
    imports.extend((6..12).map(|k| import(k, if k == 11 { 6 } else { k + 1 })));
    // 12 ⇄ 13 ⇄ 14: two cycles, and not a third that passes by 13 twice.
    imports.extend([(12, 13), (13, 12), (13, 14), (14, 13)].map(|(a, b)| import(a, b)));
    store
        .batch_create_import_relationships(&imports)
        .await
        .unwrap();
    let named = |cycle: &[usize]| cycle.iter().map(|k| path(*k)).collect::<Vec<_>>();
    let cycles = store.get_circular_dependencies(project).await.unwrap();
    let expected: [&[usize]; 4] = [&[4, 5, 4], &[12, 13, 12], &[13, 14, 13], &[1, 2, 3, 1]];
    assert_eq!(cycles, expected.map(named));
    // More than ten: the first ten pairs.
    let all: Vec<_> = (0..20)
        .flat_map(|a| (0..20).filter(move |b| *b != a).map(move |b| (a, b)))
        .map(|(a, b)| import(a, b))
        .collect();
    store.batch_create_import_relationships(&all).await.unwrap();
    let cycles = store.get_circular_dependencies(project).await.unwrap();
    let expected: Vec<_> = (1..11).map(|k| named(&[0, k, 0])).collect();
    assert_eq!(cycles, expected);
    // By the calls alone: a file that nothing imports, and whose function a third file calls.
    let called = a_function(&path(19), "called", (1, 2));
    let caller = a_function(&base.elsewhere, "caller", (1, 2));
    let elsewhere = a_file(&base.elsewhere, "rust", project);
    store.upsert_file(&elsewhere).await.unwrap();
    store
        .batch_upsert_functions(&[called, caller.clone()])
        .await
        .unwrap();
    let call = [a_call(&caller, "called", 0.9, "import-resolved")];
    store
        .batch_create_call_relationships(&call, Some(project))
        .await
        .unwrap();
    let reached = store
        .find_impacted_files(&path(19), 0, Some(project))
        .await
        .unwrap();
    assert_eq!(reached, std::slice::from_ref(&base.elsewhere));
}

// ============================================================================
// While the sync writes
// ============================================================================

/// A sync rewrites a file again and again; every answer about it is one of its two states, whole.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_read_never_sees_half_of_a_write() {
    let store = Arc::new(ObrainGraphStore::open_temporary().unwrap());
    let base = CodeBase::new();
    base.create(&*store).await.unwrap();
    let file = base.engine.clone();
    let files = [a_file(&file, "rust", base.project.id)];
    store.batch_upsert_files(&files).await.unwrap();
    // The same eight functions, before and after: every line and every documentation differ.
    let state = |after: bool| -> Vec<FunctionNode> {
        let one = |k: u32| {
            let line = if after { 1_000 + 10 * k } else { 10 * k + 1 };
            FunctionNode {
                docstring: Some(if after { "after" } else { "before" }.into()),
                ..a_function(&file, &format!("f{k}"), (line, line + 5))
            }
        };
        (0..8).map(one).collect()
    };
    store.batch_upsert_functions(&state(false)).await.unwrap();
    let done = Arc::new(AtomicBool::new(false));
    let readers: Vec<_> = (0..3)
        .map(|_| {
            let (store, done, file) = (store.clone(), done.clone(), file.clone());
            tokio::spawn(async move {
                let mut answers = 0;
                while !done.load(Ordering::Relaxed) {
                    let read = store.get_file_functions_summary(&file).await.unwrap();
                    assert_eq!(read.len(), 8);
                    let said: BTreeSet<_> = read
                        .iter()
                        .map(|f| (f.docstring.clone(), f.line >= 1_000))
                        .collect();
                    assert_eq!(said.len(), 1, "two states in one answer: {read:?}");
                    let (doc, moved) = said.into_iter().next().unwrap();
                    assert_eq!(doc.as_deref() == Some("after"), moved, "half of a rewrite");
                    answers += 1;
                }
                answers
            })
        })
        .collect();
    for turn in 0..150 {
        store
            .batch_upsert_functions(&state(turn % 2 == 0))
            .await
            .unwrap();
    }
    done.store(true, Ordering::Relaxed);
    for reader in readers {
        assert!(reader.await.unwrap() > 0);
    }
}

/// Who calls the functions of this name, by the name of the caller.
async fn who_calls(store: &ObrainGraphStore, name: &str) -> Vec<String> {
    let callers = store.get_callers_with_confidence(name, None).await.unwrap();
    callers.into_iter().map(|(caller, ..)| caller).collect()
}

/// A name leads to all the functions that have it, whether the base had them when it opened or they came
/// since, and to none that is gone.
#[tokio::test]
async fn a_name_leads_to_what_has_it_now() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let base = CodeBase::new();
    let mut store = open(&path).await;
    base.create(&store).await.unwrap();
    let files = [&base.engine, &base.usage, &base.model, &base.readme];
    // In each file a function of the same name, and one that calls it.
    let twin = |n: usize, name: &str| a_function(files[n], name, (10, 12));
    let caller = |n: usize| a_function(files[n], &format!("caller{n}"), (20, 22));
    let come = async |store: &ObrainGraphStore, n: usize, name: &str| {
        let file = [a_file(files[n], "rust", base.project.id)];
        store.batch_upsert_files(&file).await.unwrap();
        let functions = [twin(n, name), caller(n)];
        store.batch_upsert_functions(&functions).await.unwrap();
        let call = a_call(&caller(n), name, 0.9, "same-file");
        let project = Some(base.project.id);
        store
            .batch_create_call_relationships(&[call], project)
            .await
            .unwrap();
    };
    come(&store, 0, "twin").await;
    come(&store, 1, "twin").await;
    assert_eq!(who_calls(&store, "twin").await, ["caller0", "caller1"]);
    store = reopened(store, &path).await;
    // One comes before anybody looks for a name in this process, the other after.
    come(&store, 2, "twin").await;
    assert_eq!(
        who_calls(&store, "twin").await,
        ["caller0", "caller1", "caller2"]
    );
    come(&store, 3, "twin").await;
    let all = ["caller0", "caller1", "caller2", "caller3"];
    assert_eq!(who_calls(&store, "twin").await, all);

    // Two files are written again, with another name in them.
    for n in [0, 3] {
        store.delete_file(files[n]).await.unwrap();
        come(&store, n, "renamed").await;
    }
    for _ in 0..2 {
        assert_eq!(who_calls(&store, "twin").await, ["caller1", "caller2"]);
        assert_eq!(who_calls(&store, "renamed").await, ["caller0", "caller3"]);
        store = reopened(store, &path).await;
    }
    store.delete_file(files[1]).await.unwrap();
    assert_eq!(who_calls(&store, "twin").await, ["caller2"]);
    assert!(who_calls(&store, "nobody").await.is_empty());
}

/// Those that come while the names of the base are read for the first time are not missed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_name_that_comes_while_the_others_are_read_is_found() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let base = CodeBase::new();
    let store = open(&path).await;
    base.create(&store).await.unwrap();
    let file = [a_file(&base.engine, "rust", base.project.id)];
    store.batch_upsert_files(&file).await.unwrap();
    let many = (0..900).map(|n| a_function(&base.engine, &format!("f{n}"), (n + 1, n + 1)));
    let many: Vec<_> = many.collect();
    store.batch_upsert_functions(&many).await.unwrap();
    let mut store = Arc::new(reopened(store, &path).await);
    for round in 0..5 {
        let name = format!("late{round}");
        let late = a_function(&base.usage, &name, (round + 1, round + 1));
        let file = [a_file(&base.usage, "rust", base.project.id)];
        store.batch_upsert_files(&file).await.unwrap();
        let (writer, reader) = (store.clone(), store.clone());
        let writing = tokio::spawn(async move { writer.upsert_function(&late).await });
        // The first search of the process.
        let reading = tokio::spawn(async move { who_calls(&reader, "f1").await });
        writing.await.unwrap().unwrap();
        reading.await.unwrap();
        let known = store.entity_exists("function", &name, None).await;
        assert_eq!(known.unwrap(), Some(true), "{name}");
        let closing = Arc::try_unwrap(store).ok().unwrap();
        store = Arc::new(reopened(closing, &path).await);
    }
}

/// Once someone looked for a name, what is written goes to the files of the engine as before, and to them
/// alone: its memory does not grow with it, nor does what a full flush writes (`src/obrain/code/noms.rs`).
#[tokio::test]
async fn looking_for_a_name_does_not_make_the_engine_keep_what_is_written() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let base = CodeBase::new();
    let store = open(&path).await;
    base.write(&store).await.unwrap();
    assert!(!who_calls(&store, &base.name("start")).await.is_empty());
    let many = (0..400).map(|n| a_function(&base.usage, &format!("f{n}"), (3 * n + 1, 3 * n + 2)));
    let many: Vec<_> = many.collect();
    store.batch_upsert_functions(&many).await.unwrap();
    store.close().await.unwrap();
    let kept = std::fs::metadata(path.join("substrate.props")).unwrap();
    assert!(kept.len() < 500, "{} bytes", kept.len());
}

/// A write is told once it is durable, not before: a read that comes meanwhile waits for it. The files,
/// that memory serves, are answered at once.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_read_does_not_tell_what_is_not_durable_yet() {
    let slow = Durabilite::LenteAPourTest(1_000);
    let store = Arc::new(ObrainGraphStore::open_temporary_avec(slow).unwrap());
    let base = CodeBase::new();
    let files = [a_file(&base.engine, "rust", base.project.id)];
    store.batch_upsert_files(&files).await.unwrap();
    let nodes = store.noeuds_pour_mesure();
    let writer = {
        let (store, start) = (store.clone(), base.start());
        tokio::spawn(async move { store.upsert_function(&start).await })
    };
    // The engine has it before the disk.
    while store.noeuds_pour_mesure() == nodes {
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
    }
    assert!(store.get_file(&base.engine).await.unwrap().is_some());
    assert!(!writer.is_finished(), "a file does not wait for the writer");
    let functions = store.get_file_functions_summary(&base.engine).await;
    assert_eq!(functions.unwrap().len(), 1, "the state after the write");
    let acknowledged = tokio::time::timeout(std::time::Duration::from_millis(500), writer);
    acknowledged
        .await
        .expect("the read came back before the write was durable")
        .unwrap()
        .unwrap();
}

// ============================================================================
// The sync itself
// ============================================================================

const LIB: &str =
    "mod usage;\n\npub struct Engine;\n\npub trait Pilot {\n    fn tune(&self);\n}\n\n\
     impl Engine {\n    pub fn start_engine(&self) -> bool {\n        warm_up()\n    }\n}\n\n\
     impl Pilot for Engine {\n    fn tune(&self) {}\n}\n\nfn warm_up() -> bool {\n    true\n}\n";
const USAGE: &str = "use crate::Engine;\n\npub fn drive(engine: &Engine) -> bool {\n    \
     engine.start_engine()\n}\n";

/// A directory on a disk, its sync, the answers; a file edited, another one deleted, the next sync.
#[tokio::test]
async fn a_directory_is_synced_edited_and_synced_again() {
    let sources = tempfile::tempdir().unwrap();
    let root = std::fs::canonicalize(sources.path()).unwrap();
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(root.join("src/lib.rs"), LIB).unwrap();
    std::fs::write(root.join("src/usage.rs"), USAGE).unwrap();
    std::fs::write(root.join("src/unused.py"), "def alone():\n    pass\n").unwrap();
    let store = Arc::new(ObrainGraphStore::open_temporary().unwrap());
    let mut project = CodeBase::new().project;
    project.root_path = root.to_string_lossy().into_owned();
    store.create_project(&project).await.unwrap();
    let orchestrator = application(store.clone(), Arc::new(MockSearchStore::new())).await;
    let sync = async || {
        let slug = Some(project.slug.as_str());
        let synced = orchestrator
            .sync_directory_for_project_with_options(&root, Some(project.id), slug, false)
            .await
            .unwrap();
        (
            synced.files_synced,
            synced.files_skipped,
            synced.files_deleted,
        )
    };
    let here = Some(project.id);
    let path = |name: &str| root.join("src").join(name).to_string_lossy().into_owned();

    assert_eq!(sync().await, (3, 0, 0));
    let called = |name: &str, file: &str| (name.to_string(), path(file));
    let callers = store
        .get_function_callers_by_name("start_engine", 1, here)
        .await;
    assert_eq!(callers.unwrap(), [called("drive", "usage.rs")]);
    let callers = store
        .get_function_callers_by_name("warm_up", 2, here)
        .await
        .unwrap();
    let nearest = [
        called("start_engine", "lib.rs"),
        called("drive", "usage.rs"),
    ];
    assert_eq!(callers, nearest, "the nearest first");
    let traits = store.get_type_traits("Engine").await.unwrap();
    assert_eq!(traits, ["Pilot"]);
    let names = store.get_file_symbol_names(&path("lib.rs")).await.unwrap();
    assert_eq!(names.structs, ["Engine"]);
    let reached = store
        .find_impacted_files(&path("lib.rs"), 2, here)
        .await
        .unwrap();
    assert_eq!(reached, [path("usage.rs")]);
    // Nothing changed: nothing is read again.
    let written = graph(&store);
    assert_eq!(sync().await, (0, 3, 0));
    assert_eq!(graph(&store), written);

    // Three lines more at the top of the library: everything moves, nothing is created.
    let nodes = store.noeuds_pour_mesure();
    std::fs::write(
        root.join("src/lib.rs"),
        format!("//! One.\n//! Two.\n\n{LIB}"),
    )
    .unwrap();
    std::fs::remove_file(root.join("src/unused.py")).unwrap();
    assert_eq!(sync().await, (1, 1, 1));
    assert_eq!(
        store.noeuds_pour_mesure(),
        nodes - 2,
        "the python file and its function"
    );
    let callers = store
        .get_function_callers_by_name("start_engine", 1, here)
        .await;
    assert_eq!(
        callers.unwrap(),
        [called("drive", "usage.rs")],
        "from a file that was not read again"
    );
    let functions = store
        .get_file_functions_summary(&path("lib.rs"))
        .await
        .unwrap();
    let start = functions.iter().find(|f| f.name == "start_engine").unwrap();
    assert_eq!(start.line, 13);
    assert!(start.is_public);
}

/// A sync stopped at some of its engine writes, the base opened again, the sync run again: the graph of
/// a sync that nothing stopped.
#[tokio::test]
async fn a_sync_that_stops_is_taken_up_by_the_next_one() {
    let sources = tempfile::tempdir().unwrap();
    let root = std::fs::canonicalize(sources.path()).unwrap();
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(root.join("src/lib.rs"), LIB).unwrap();
    std::fs::write(root.join("src/usage.rs"), USAGE).unwrap();
    let mut project = CodeBase::new().project;
    project.root_path = root.to_string_lossy().into_owned();
    let sync = async |store: &Arc<ObrainGraphStore>| {
        let orchestrator = application(store.clone(), Arc::new(MockSearchStore::new())).await;
        let slug = Some(project.slug.as_str());
        orchestrator
            .sync_directory_for_project_with_options(&root, Some(project.id), slug, false)
            .await
    };
    // The date of the reading is the only thing that two syncs of the same files do not share.
    let undated = |store: &ObrainGraphStore| -> BTreeSet<String> {
        let undate = |line: String| match line.split_once("last_parsed=") {
            Some((start, end)) => {
                let rest = end
                    .split_once(' ')
                    .map(|(_, rest)| rest)
                    .unwrap_or_default();
                format!("{start}{rest}")
            }
            None => line,
        };
        store
            .graphe_de_code_pour_essai()
            .into_iter()
            .map(undate)
            .collect()
    };
    let whole = {
        let store = Arc::new(ObrainGraphStore::open_temporary().unwrap());
        store.create_project(&project).await.unwrap();
        sync(&store).await.unwrap();
        undated(&store)
    };
    let mut stops = 0;
    for step in [1, 2, 9, 17, 25, 33, 60, 90] {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let store = Arc::new(open(&base).await);
        store.create_project(&project).await.unwrap();
        store.interrompre_au_prochain(Interruption::AvantEtape(step));
        stops += usize::from(sync(&store).await.is_err());
        store.close().await.unwrap();
        drop(store);
        let store = Arc::new(open(&base).await);
        sync(&store).await.unwrap();
        assert_eq!(undated(&store), whole, "stopped at {step}");
        store.close().await.unwrap();
    }
    assert!(stops >= 6, "{stops} stops");
}
