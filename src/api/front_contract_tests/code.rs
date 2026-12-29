//! The code of a project, as its screen reads it: a small project is read from the disk, then every address that the screen
//! reads answers with what the screen understands.

use po_contract::code::{
    function_of, Architecture, Calls, ChangedWith, CodeHealth, CodeMatches, Communities,
    EntryPoints, FileChange, FileHolds, FileLinks, Hotspots, InterfaceImplementors, KnowledgeGaps,
    OfProject, ProcessSteps, Processes, Risks, TraitImplementors, TraitsOfType, TypeLineage,
    Weight,
};

use super::*;

const FILES: [(&str, &str); 4] = [
    (
        "src/main.rs",
        "mod lock;\nuse crate::lock::lock_up;\n/// Starts it all.\nfn main() { lock_up(); }\n",
    ),
    (
        "src/lock.rs",
        "/// What can be let go.\npub trait Lets { fn go(&self); }\npub struct Lock;\n\
         impl Lets for Lock { fn go(&self) {} }\npub fn lock_up() { hold_fast(); }\nfn hold_fast() { settle_down(); }\nfn settle_down() {}\n",
    ),
    (
        "web/animal.ts",
        "export interface Walks { walk(): void }\nexport class Animal {}\n",
    ),
    (
        "web/dog.ts",
        "import { Animal, Walks } from './animal';\nexport class Dog extends Animal implements Walks { walk() {} }\n",
    ),
];

#[tokio::test]
async fn the_code_is_read_as_the_screen_does() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    for (path, holds) in FILES {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, holds).unwrap();
    }
    let graph = Arc::new(MockGraphStore::new());
    let mut project = test_project();
    project.root_path = root.to_string_lossy().into_owned();
    graph.create_project(&project).await.unwrap();
    let screens = Screens::on(graph.clone()).await;
    let slug = &*project.slug;
    let sync = format!("/api/projects/{slug}/sync");
    screens.changes("POST", &sync, None).await;
    let whole = |path: &str| root.join(path).to_string_lossy().into_owned();
    let (main, lock) = (whole("src/main.rs"), whole("src/lock.rs"));
    let asked = json!({
        "hash": "c0ffee", "message": "feat: a lock", "author": "someone",
        "files_changed": [{"path": main, "additions": 4, "deletions": 1}, {"path": lock}],
    });
    screens.changes("POST", "/api/commits", Some(asked)).await;
    let at = |what: &str| format!("/api/code/{what}project_slug={slug}");

    // What is found, and the page of a file.
    let found: CodeMatches = screens.reads(&at("search?q=lock_up&")).await;
    assert!(found.hits.iter().any(|it| it.document.path == lock));
    let holds: FileHolds = screens.reads(&at("symbols/src%2Flock.rs?")).await;
    assert_eq!((holds.path.as_str(), &*holds.language), (&*lock, "rust"));
    assert_eq!(holds.structs[0].name, "Lock");
    assert_eq!(holds.traits, ["Lets"]);
    let named = |name: &str| holds.functions.iter().any(|it| it.name == name);
    assert!(named("lock_up") && named("hold_fast") && named("settle_down"));
    let of = lock.replace('/', "%2F");
    let links: FileLinks = screens.reads(&format!("/api/code/dependencies/{of}")).await;
    let by: Vec<_> = links.imported_by.iter().map(|it| &*it.path).collect();
    assert_eq!(by, [&*main]);
    let _: Weight = screens
        .reads(&at(&format!(
            "node-importance?node_type=file&node_path={of}&"
        )))
        .await;
    let changes: Vec<FileChange> = screens
        .reads(&format!("/api/files/history?path={main}&limit=50"))
        .await;
    assert_eq!((changes[0].hash.as_str(), changes.len()), ("c0ffee", 1));
    let with: Vec<ChangedWith> = screens
        .reads(&format!("/api/files/co-changers?path={main}&min_count=1"))
        .await;
    assert_eq!((with[0].path.as_str(), with[0].count), (&*lock, 1));
    let calls: Calls = screens
        .reads(&at("callgraph?function=hold_fast&depth=1&"))
        .await;
    let names = |all: &[po_contract::code::Call]| -> Vec<String> {
        all.iter().map(|it| it.name.clone()).collect()
    };
    assert_eq!(names(&calls.caller_details), ["lock_up"]);
    assert_eq!(names(&calls.callee_details), ["settle_down"]);

    // A type.
    let lineage: TypeLineage = screens
        .reads(&at("class-hierarchy?type_name=Dog&max_depth=5&"))
        .await;
    assert_eq!(lineage.parents[0].name, "Animal");
    let of_trait: TraitImplementors = screens.reads(&at("trait-impls?trait_name=Lets&")).await;
    assert_eq!(of_trait.implementors[0].type_name, "Lock");
    let of_interface: InterfaceImplementors = screens
        .reads(&at("interface-implementors?interface_name=Walks&"))
        .await;
    assert_eq!(of_interface.implementors[0].name, "Dog");
    let traits: TraitsOfType = screens.reads(&at("type-traits?type_name=Lock&")).await;
    assert_eq!(traits.traits[0].name, "Lets");

    // The whole of it, and what the analyses say.
    let laid: Architecture = screens.reads(&at("architecture?")).await;
    assert_eq!((laid.total_files, laid.languages.len()), (4, 2));
    let _: CodeHealth = screens.reads(&at("health?")).await;
    let _: Risks = screens.reads(&at("risk-assessment?limit=10&")).await;
    let _: Hotspots = screens.reads(&at("hotspots?limit=10&")).await;
    let _: KnowledgeGaps = screens.reads(&at("knowledge-gaps?limit=10&")).await;
    let _: Communities = screens.reads(&at("communities?min_size=2&")).await;
    let detect = Some(json!(OfProject { project_slug: slug }));
    for what in ["communities/enrich", "processes/detect"] {
        let at = format!("/api/code/{what}");
        screens.changes("POST", &at, detect.clone()).await;
    }
    let begins: EntryPoints = screens.reads(&at("entry-points?limit=20&")).await;
    assert!(begins.entry_points.iter().any(|it| it.name == "main"));
    let flows: Processes = screens.reads(&at("processes?")).await;
    let flow = &flows.processes[0];
    assert_eq!(function_of(&flow.entry_point), Some((&*main, "main")));
    assert_eq!(function_of(&flow.terminal), Some((&*lock, "settle_down")));
    let steps: ProcessSteps = screens
        .reads(&format!(
            "/api/code/processes/detail?process_id={}",
            flow.id
        ))
        .await;
    let steps: Vec<_> = steps.steps.iter().map(|it| &*it.name).collect();
    assert_eq!(steps, ["main", "lock_up", "hold_fast", "settle_down"]);
}
