//! One conformance suite for every `GraphStore` backend (P0.1 of the storage
//! abstraction plan).
//!
//! The checks of [`conformance`] take a `&dyn GraphStore` and know nothing of
//! the backend. A [`StoreFactory`] opens a store; the [`conformance_suite!`]
//! macro instantiates every check once per factory, so the same tests run
//! against the in-memory [`MockGraphStore`] and against a real [`Neo4jClient`]
//! (and against an obrain store, for the domains it has ported: one more factory,
//! one more macro call — see `ObrainFactory` and `project_checks!`).
//! Only methods already in the trait (src/neo4j/traits.rs) are exercised. The
//! twelve subjects of P0.1 are fifteen checks: the CAS and the sorting each
//! have their race (concurrent creation, paging across a tie) as a check of
//! their own, so the deterministic part stays green on its own merit, and the
//! vector ranking has a second check for the recall of the project filter. Three
//! more stand on their own: the type a number keeps, the instant a timestamp
//! keeps, and the page boundaries a tie does not move.
//!
//! Neo4j is the reference: a check asserts what Neo4j does, including where that
//! is lossy (an absent description reads back as `""`), and the mock converges
//! towards it, never the reverse (sibling task P0.2). A divergence found here is
//! NOT hidden and does NOT bend Neo4j: it is listed in [`EXPECTED_DIVERGENCES`]
//! with its reason and backend, the check runs on that backend anyway, its
//! failure is printed as `EXPECTED DIVERGENCE` and does not fail the suite, and
//! the day the backend conforms a deterministic entry turns red until it is
//! removed (a ratchet, not an `#[ignore]`). Three entries are Neo4j's own: gaps
//! in the Neo4j layer that this suite found, where the mock is right.
//!
//! Neo4j: `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD`, default
//! `bolt://localhost:17687` (never the 7687 of a developer's live instance).
//! Without a reachable Neo4j the `neo4j::*` tests print a notice and pass;
//! `HARNESS_NEO4J_REQUIRED=1` (the CI) turns that into a failure. Every check
//! works on fresh UUIDs and deletes what it created, so the suite can share a
//! throwaway instance with the other suites and run in parallel. Alerts have no
//! delete in the trait and are left behind (scoped to deleted projects).
//!
//! ```text
//! NEO4J_URI=bolt://127.0.0.1:17687 NEO4J_PASSWORD=... cargo test --test store_conformance
//! ```
mod common;

#[allow(unused_imports)]
use project_orchestrator::neo4j::traits::*;

use async_trait::async_trait;
use futures::future::BoxFuture;
use futures::FutureExt;
use project_orchestrator::neo4j::mock::MockGraphStore;
use project_orchestrator::neo4j::{GraphStore, Neo4jClient};
use std::sync::Arc;

/// The backend-agnostic checks. Each one is `async fn check_x(store: &dyn GraphStore)`,
/// panics on the first violated expectation, and cleans up after itself.
pub mod conformance {
    pub use crate::common::analysis::{
        check_a_project_is_measured, check_synapses_link_the_files,
        check_the_analysis_is_written_on_the_code, check_the_analysis_takes_the_code,
        check_the_files_are_scored, check_the_files_have_a_card, check_the_files_have_a_shape,
        check_the_health_of_the_code, check_the_processes_of_the_code,
        check_the_projects_are_coupled, check_what_is_near_a_file, check_what_the_personas_learned,
    };
    use crate::common::code_graph::{self, a_call, a_struct, an_impl, id_of, touched, CodeBase};
    pub use crate::common::code_vectors::*;
    pub use crate::common::conversations::*;
    pub use crate::common::documents::*;
    pub use crate::common::feature_graphs::{
        check_a_feature_graph_includes_the_code, check_a_feature_graph_is_built_again_as_it_was,
        check_a_feature_graph_is_built_from_a_function,
        check_a_list_of_feature_graphs_is_the_one_asked, check_feature_graphs_are_measured,
    };
    pub use crate::common::hand_links::{
        check_a_component_is_in_one_project, check_a_protocol_is_of_one_skill,
        check_what_is_linked_by_hand_is_taken_away,
    };
    pub use crate::common::knowledge::*;
    use crate::common::linked_entities::{LinkedEntities, KINDS};
    pub use crate::common::paths::*;
    pub use crate::common::personas::{
        check_a_list_of_personas_is_the_one_asked, check_a_persona_grows,
        check_a_persona_is_linked_to_what_it_knows, check_a_project_stagnates,
        check_an_upkeep_merges_the_same_personas, check_personas_are_compared_and_merged,
        check_personas_are_kept_up, check_the_personas_next_to_a_file,
        check_the_personas_that_a_file_concerns, check_the_personas_that_a_text_concerns,
    };
    pub use crate::common::project_deletion::{
        check_a_project_goes_with_its_work, check_a_shared_decision_stays_with_the_other_project,
        check_a_shared_plan_stays_with_the_other_projects, check_the_code_goes_with_its_project,
    };
    pub use crate::common::runs::*;
    pub use crate::common::sharing::{
        check_a_history_is_that_of_its_project, check_what_was_agreed_to_share,
    };
    pub use crate::common::skills::*;
    pub use crate::common::triggers::{
        check_the_alerts_that_wait, check_the_hooks_on_a_status, check_the_triggers_of_a_plan,
        check_the_triggers_that_an_event_fires,
    };
    use crate::common::vectors::{mix, orthogonalise, random_orthonormal_pair, DIM};
    use chrono::{DateTime, Duration, TimeZone, Utc};
    use futures::future::join_all;
    use project_orchestrator::graph::rules::AccountableProvenance;
    use project_orchestrator::ingress::{ExternalEvent, IngressOutcome};
    use project_orchestrator::neo4j::file_uid::PathPolicy;
    use project_orchestrator::neo4j::models::{
        AlertNode, AlertSeverity, CoChangePair, CoChanger, CommitFileInfo, CommitNode,
        ComponentNode, ComponentType, ComponentUpdate, ConstraintNode, ConstraintType, DateChange,
        DecisionNode, DecisionStatus, DeploymentNode, DeploymentStatus, DerivedComponentWrite,
        EnvironmentKind, EnvironmentNode, FileNode, FileShapeNode, FunctionPlaceNode,
        LinkedSessionInfo, MilestoneNode, MilestoneRef, MilestoneStatus, PlanNode, PlanStatus,
        ProjectNode, ProjectProfile, ReleaseNode, ReleaseStatus, ResourceNode, ResourceType,
        SessionLinkKind, SessionLinkRow, SessionWithLinks, StepNode, StepStatus,
        SymbolReferenceNode, TaskDeletion, TaskNode, TaskStatus, TraitNode, TransitiveCoChanger,
        WorksToward, WorkspaceMilestoneNode, WorkspaceNode,
    };
    use project_orchestrator::neo4j::{
        AgentExecutionNode, AgentExecutionStatus, CostGroupBy, ExecutionType, GraphStore,
    };
    use project_orchestrator::neurons::forgetting::DecayPolicy;
    use project_orchestrator::notes::{
        EntityType, Note, NoteFilters, NoteImportance, NoteScope, NoteStatus, NoteType,
    };
    use project_orchestrator::plan::models::UpdateTaskRequest;
    use project_orchestrator::protocol::{Protocol, ProtocolRun, RunStatus};
    use project_orchestrator::runner::{PlanContent, RunnerState, TriggerSource};
    use std::collections::{HashMap, HashSet};
    use uuid::Uuid;

    // ------------------------------------------------------------------
    // Fixtures: fresh ids, distinctive names, every field set explicitly.
    // ------------------------------------------------------------------

    pub fn a_project(label: &str) -> ProjectNode {
        let id = Uuid::new_v4();
        ProjectNode {
            id,
            name: format!("conformance {label} {id}"),
            slug: format!("conformance-{label}-{id}"),
            root_path: String::new(),
            description: None,
            created_at: Utc::now(),
            last_synced: None,
            analytics_computed_at: None,
            last_co_change_computed_at: None,
            default_note_energy: None,
            scaffolding_override: None,
            sharing_policy: None,
            watch_enabled: false,
            profile: Default::default(),
        }
    }

    pub fn a_plan(
        project_id: Uuid,
        title: &str,
        priority: i32,
        created_at: DateTime<Utc>,
    ) -> PlanNode {
        PlanNode {
            id: Uuid::new_v4(),
            title: title.to_string(),
            description: "conformance plan".to_string(),
            status: PlanStatus::Draft,
            created_at,
            created_by: "conformance".to_string(),
            priority,
            project_id: Some(project_id),
            execution_context: None,
            persona: None,
        }
    }

    pub fn a_task(title: Option<&str>) -> TaskNode {
        TaskNode {
            id: Uuid::new_v4(),
            title: title.map(str::to_string),
            description: "conformance task".to_string(),
            status: TaskStatus::Pending,
            assigned_to: None,
            interrupted_at: None,
            interrupted_reason: None,
            priority: Some(1),
            tags: vec![],
            acceptance_criteria: vec![],
            affected_files: vec![],
            estimated_complexity: None,
            due_date: None,
            estimated_minutes: None,
            actual_complexity: None,
            created_at: Utc::now(),
            updated_at: None,
            started_at: None,
            completed_at: None,
            frustration_score: 0.0,
            execution_context: None,
            persona: None,
            prompt_cache: None,
        }
    }

    pub fn a_file(path: &str, project_id: Option<Uuid>, hash: &str) -> FileNode {
        FileNode {
            path: path.to_string(),
            language: "rust".to_string(),
            hash: hash.to_string(),
            last_parsed: Utc::now(),
            project_id,
        }
    }

    pub fn a_note(project_id: Option<Uuid>, content: &str) -> Note {
        Note::new(
            project_id,
            NoteType::Observation,
            content.to_string(),
            "conformance".to_string(),
        )
    }

    pub fn a_run(
        protocol: &Protocol,
        parent: Option<&ProtocolRun>,
        started_at: DateTime<Utc>,
    ) -> ProtocolRun {
        let mut run = ProtocolRun::new(protocol.id, protocol.entry_state, "start");
        run.parent_run_id = parent.map(|p| p.id);
        run.depth = parent.map(|p| p.depth + 1).unwrap_or(0);
        run.started_at = started_at;
        run
    }

    fn ids<T>(items: &[T], id: impl Fn(&T) -> Uuid) -> Vec<Uuid> {
        items.iter().map(id).collect()
    }

    fn id_set<T>(items: &[T], id: impl Fn(&T) -> Uuid) -> HashSet<Uuid> {
        items.iter().map(id).collect()
    }

    fn at(seconds: i64) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 1, 2, 3, 4, 5).unwrap() + Duration::seconds(seconds)
    }

    // ------------------------------------------------------------------
    // The code graph (`tests/common/code_graph.rs`): two projects, as the sync writes them.
    // ------------------------------------------------------------------

    async fn a_written_code_base(store: &dyn GraphStore) -> CodeBase {
        let base = CodeBase::new();
        base.write(store).await.expect("the code base is written");
        base
    }

    /// What a file declares and imports, in the order of its lines; writing it again changes nothing.
    pub async fn check_a_file_says_what_it_holds(store: &dyn GraphStore) {
        let base = a_written_code_base(store).await;
        for round in ["written", "written again"] {
            let names = store.get_file_symbol_names(&base.engine).await.unwrap();
            let expected = ["build", "tune", "start", "helper"].map(|n| base.name(n));
            assert_eq!(sorted(names.functions), sorted(expected), "{round}");
            assert_eq!(names.structs, [base.name("Engine")], "{round}");
            assert_eq!(names.traits, [base.name("Pilot")], "{round}");
            assert_eq!(names.enums, [base.name("Mode")], "{round}");

            let functions = store.get_file_functions_summary(&base.engine).await;
            let functions = functions.unwrap();
            let lines: Vec<u32> = functions.iter().map(|f| f.line).collect();
            assert_eq!(lines, [22, 44, 62, 72], "{round}");
            let start = &functions[2];
            assert_eq!(
                start.signature,
                format!(
                    "async fn {}(mode: {}, fast: bool) -> bool",
                    base.name("start"),
                    base.name("Mode")
                )
            );
            assert!(start.is_public && start.is_async);
            assert_eq!(start.complexity, 4);
            assert_eq!(start.docstring.as_deref(), Some("Starts the engine."));
            assert!(!functions[3].is_public, "a function without `pub`");
            assert_eq!(
                functions[3].signature,
                format!("fn {}()", base.name("helper"))
            );
            assert_eq!(functions[3].docstring, None);

            let structs = store.get_file_structs_summary(&base.model).await.unwrap();
            let structs = structs
                .iter()
                .map(|s| (s.name.clone(), s.line, s.is_public));
            let expected = [("Base", 1), ("Car", 7), ("SportsCar", 14)];
            let expected = expected.map(|(name, line)| (base.name(name), line, true));
            assert_eq!(structs.collect::<Vec<_>>(), expected, "{round}");

            let imports = store.get_file_import_paths_list(&base.usage).await.unwrap();
            assert_eq!(imports.len(), 2, "{round}: {imports:?}");
            assert_eq!(imports[1], "serde::Serialize", "{round}");
            let direct = store.get_file_direct_imports(&base.usage).await.unwrap();
            let direct: Vec<_> = direct
                .iter()
                .map(|f| (&f.path, f.language.as_str()))
                .collect();
            assert_eq!(direct, [(&base.engine, "rust")], "{round}");
            let file = store.get_file(&base.engine).await.unwrap().unwrap();
            assert_eq!(file.hash, format!("hash of {}", base.engine), "{round}");

            base.parsed().sync(store).await.unwrap();
        }
        // A file that the base does not have holds nothing.
        let absent = format!("{}.absent", base.engine);
        assert!(store
            .get_file_functions_summary(&absent)
            .await
            .unwrap()
            .is_empty());
        assert!(store
            .get_file_import_paths_list(&absent)
            .await
            .unwrap()
            .is_empty());
        let names = store.get_file_symbol_names(&absent).await.unwrap();
        assert!(names.functions.is_empty() && names.structs.is_empty());
    }

    /// The language of a file, the files of each language, and those that others import or that import the
    /// most, whole numbers of a project or of the whole base.
    pub async fn check_the_languages_and_the_most_linked_files(store: &dyn GraphStore) {
        let base = a_written_code_base(store).await;
        let of = |path: &str| {
            let path = path.to_string();
            async move { store.get_file_language(&path).await.unwrap() }
        };
        assert_eq!(of(&base.engine).await.as_deref(), Some("rust"));
        assert_eq!(of(&base.model).await.as_deref(), Some("python"));
        assert_eq!(of("no file").await, None);
        let mine = store.get_language_stats_for_project(base.project.id).await;
        let mine: Vec<_> = mine
            .unwrap()
            .into_iter()
            .map(|s| (s.language, s.file_count))
            .collect();
        let [rust, markdown, python] = [("rust", 2), ("markdown", 1), ("python", 1)]
            .map(|(language, count)| (language.to_string(), count));
        assert_eq!(mine, [rust, markdown, python]);
        let all = store.get_language_stats().await.unwrap();
        let all: HashMap<_, _> = all
            .into_iter()
            .map(|s| (s.language, s.file_count))
            .collect();
        assert!(all["rust"] >= 3 && all["python"] >= 1, "{all:?}");

        // How much each file holds, and whether it is linked to others.
        let parsed = base.parsed();
        let mut files = [&base.engine, &base.usage, &base.model, &base.readme];
        files.sort();
        let mut expected = Vec::new();
        for path in files {
            let functions = parsed.functions.iter().filter(|f| f.file_path == *path);
            let structs = parsed.structs.iter().filter(|s| s.file_path == *path);
            expected.push(FileShapeNode {
                path: path.clone(),
                project_id: Some(base.project.id),
                language: of(path).await.unwrap(),
                functions: functions.count(),
                structs: structs.count(),
                linked: *path != base.readme,
            });
        }
        let here = Some(base.project.id);
        assert_eq!(store.describe_files(here).await.unwrap(), expected);
        let all = store.describe_files(None).await.unwrap();
        let mine: Vec<_> = all
            .into_iter()
            .filter(|f| files.contains(&&f.path))
            .collect();
        assert_eq!(mine, expected);

        // Where a function is: twice, for one name in two files.
        let places = |name: &str, project| {
            let name = base.name(name);
            async move { store.find_functions(&name, project).await.unwrap() }
        };
        let mut helpers = [(&base.engine, 72), (&base.usage, 22)];
        helpers.sort();
        let helpers = helpers.map(|(path, line)| FunctionPlaceNode {
            file_path: path.clone(),
            line,
        });
        assert_eq!(places("helper", here).await, helpers);
        assert_eq!(places("start", here).await.len(), 1);
        assert_eq!(places("start", None).await.len(), 2);
        assert!(places("nowhere", None).await.is_empty());

        let linked = store.get_most_connected_files_detailed(1_000_000).await;
        let mine = [&base.engine, &base.usage, &base.model, &base.readme];
        let linked: Vec<_> = linked
            .unwrap()
            .into_iter()
            .filter(|f| mine.contains(&&f.path))
            .map(|f| (f.path, f.imports, f.dependents, f.pagerank, f.community_id))
            .collect();
        let told =
            |path: &String, imports, dependents| (path.clone(), imports, dependents, None, None);
        let wanted = [
            told(&base.engine, 0, 2),
            told(&base.model, 1, 0),
            told(&base.usage, 1, 0),
            told(&base.readme, 0, 0),
        ];
        assert_eq!(linked, wanted);
    }

    /// A call goes to the function of its file, else to one of its project, else nowhere; the walks
    /// start and end in the project that is asked for.
    pub async fn check_a_call_stays_in_its_file_then_in_its_project(store: &dyn GraphStore) {
        let base = a_written_code_base(store).await;
        base.parsed().links(store).await.expect("twice is once");
        let (here, there) = (Some(base.project.id), Some(base.other.id));
        let (start, helper) = (base.name("start"), base.name("helper"));
        let name = |n: &str| base.name(n);

        let calls = store
            .get_callers_with_confidence(&start, here)
            .await
            .unwrap();
        let run = (
            name("run"),
            base.usage.clone(),
            0.9,
            "import-resolved".to_string(),
        );
        assert_eq!(calls, [run]);
        let calls = store
            .get_callers_with_confidence(&start, there)
            .await
            .unwrap();
        let caller = (
            name("caller"),
            base.elsewhere.clone(),
            0.85,
            "same-file".to_string(),
        );
        assert_eq!(calls, [caller]);
        // Each file has its own `helper`: `run` calls that of its file, `start` that of its own.
        let calls = store
            .get_callers_with_confidence(&helper, here)
            .await
            .unwrap();
        let callers = calls.into_iter().map(|(caller, file, ..)| (caller, file));
        assert_eq!(
            sorted(callers),
            sorted([
                (name("run"), base.usage.clone()),
                (start.clone(), base.engine.clone())
            ])
        );
        let called = store.get_callees_with_confidence(&name("run"), here).await;
        let called = called
            .unwrap()
            .into_iter()
            .map(|(callee, file, ..)| (callee, file));
        assert_eq!(
            sorted(called),
            sorted([
                (helper.clone(), base.usage.clone()),
                (start.clone(), base.engine.clone())
            ]),
            "a word of the language and an unknown name link nothing"
        );
        // The other project has no `helper`: its call found nothing.
        assert_eq!(
            store
                .get_function_caller_count(&helper, there)
                .await
                .unwrap(),
            0
        );
        assert_eq!(
            store
                .get_function_caller_count(&helper, here)
                .await
                .unwrap(),
            2
        );
        assert_eq!(
            store.get_function_caller_count(&start, None).await.unwrap(),
            2
        );

        // Each with its file.
        let [run, report] = ["run", "report"].map(|n| (name(n), base.usage.clone()));
        let callers = |depth, project| store.get_function_callers_by_name(&start, depth, project);
        assert!(callers(0, here).await.unwrap().is_empty());
        assert_eq!(callers(1, here).await.unwrap(), std::slice::from_ref(&run));
        assert_eq!(
            sorted(callers(2, here).await.unwrap()),
            sorted([run.clone(), report.clone()])
        );
        let caller = (name("caller"), base.elsewhere.clone());
        assert_eq!(
            sorted(callers(5, None).await.unwrap()),
            sorted([run.clone(), report.clone(), caller])
        );
        let callees = |depth| store.get_function_callees_by_name(&report.0, depth, here);
        assert_eq!(callees(1).await.unwrap(), std::slice::from_ref(&run));
        let called = [
            run,
            (start.clone(), base.engine.clone()),
            (helper.clone(), base.usage.clone()),
        ];
        assert_eq!(sorted(callees(2).await.unwrap()), sorted(called));
        // The `helper` of the other file is one more function of that name.
        assert_eq!(callees(3).await.unwrap().len(), 4);

        let run = id_of(&base.run());
        let called = store.get_callees(&run, 1).await.unwrap();
        let called = called
            .into_iter()
            .map(|f| (f.name, f.file_path, f.line_start));
        assert_eq!(
            sorted(called),
            sorted([
                (helper.clone(), base.usage.clone(), 22),
                (start.clone(), base.engine.clone(), 62)
            ])
        );
        assert_eq!(store.get_callees(&run, 2).await.unwrap().len(), 3);

        // What nothing calls, and that calls.
        let entries = store.get_entry_points(base.project.id, 10).await.unwrap();
        assert_eq!(entries.len(), 1, "{entries:?}");
        assert_eq!(entries[0]["name"], serde_json::json!(name("report")));
        assert_eq!(entries[0]["out_degree"], serde_json::json!(1));
    }

    /// A name is looked for in the project that is named: what only another one has is not found, nor is a
    /// word of the language. A call that is said twice at once is one call, as it was said last.
    pub async fn check_a_name_is_looked_for_in_its_project(store: &dyn GraphStore) {
        let base = a_written_code_base(store).await;
        let here = Some(base.project.id);
        let run = id_of(&base.run());
        // A function, a class and an interface that only the other project has.
        let (caller, distant, far) = (base.name("caller"), base.name("Distant"), base.name("Far"));
        let mut elsewhere = base.parsed_elsewhere();
        let class = a_struct(&base.elsewhere, &distant, (20, 30));
        elsewhere.structs.push(class);
        elsewhere.traits.push(TraitNode {
            name: far.clone(),
            file_path: base.elsewhere.clone(),
            ..base.parsed().traits[0].clone()
        });
        elsewhere.sync(store).await.unwrap();
        let import = format!("{}:2:serde::Serialize", base.usage);
        let link = |project| {
            let (run, caller) = (&run, &caller);
            let (import, distant) = (&import, &distant);
            async move {
                store
                    .create_call_relationship(run, caller, project, 0.5, "fuzzy-global")
                    .await
                    .unwrap();
                store
                    .create_imports_symbol_relationship(import, distant, project)
                    .await
                    .unwrap();
                let callers = store.get_function_caller_count(caller, None).await;
                let references = store.find_symbol_references(distant, 10, None).await;
                (callers.unwrap(), references.unwrap().len())
            }
        };
        assert_eq!(link(here).await, (0, 0));
        assert_eq!(link(None).await, (1, 1), "in no project, anywhere");
        // Nor is it one of this project, now that this project calls it.
        let references = store.find_symbol_references(&caller, 10, here).await;
        assert!(references.unwrap().is_empty());
        let id = base.project.id.to_string();
        let car = (base.name("Car"), base.model.clone());
        store
            .batch_create_extends_relationships(&[(
                car.0.clone(),
                car.1.clone(),
                distant.clone(),
                id.clone(),
            )])
            .await
            .unwrap();
        store
            .batch_create_implements_relationships(&[(car.0, car.1, far.clone(), id)])
            .await
            .unwrap();
        assert!(store.find_subclasses(&distant).await.unwrap().is_empty());
        let types = store.find_interface_implementors(&far).await.unwrap();
        assert!(types.is_empty(), "{types:?}");
        let block = an_impl(&base.usage, &distant, None, (60, 70));
        store.upsert_impl(&block).await.unwrap();
        let blocks = store.get_type_impl_blocks_detailed(&distant).await;
        assert!(blocks.unwrap().is_empty());

        // Even when the project has a function of that name.
        let println = code_graph::a_function(&base.usage, "println", (50, 51));
        store.upsert_function(&println).await.unwrap();
        let call = [a_call(&base.run(), "println", 0.9, "same-file")];
        store
            .batch_create_call_relationships(&call, here)
            .await
            .unwrap();
        store
            .create_call_relationship(&run, "println", here, 0.9, "same-file")
            .await
            .unwrap();
        let called = store
            .get_callees_with_confidence(&base.name("run"), here)
            .await
            .unwrap();
        assert!(called.iter().all(|c| c.0 != "println"), "{called:?}");

        let start = base.name("start");
        let twice = [(0.2, "first"), (0.7, "last")];
        let twice = twice.map(|(confidence, said)| a_call(&base.run(), &start, confidence, said));
        store
            .batch_create_call_relationships(&twice, here)
            .await
            .unwrap();
        let callers = store.get_callers_with_confidence(&start, here).await;
        let run = (
            base.name("run"),
            base.usage.clone(),
            0.7,
            "last".to_string(),
        );
        assert_eq!(callers.unwrap(), [run]);
    }

    /// A link from one project to the other: who asks about one of them is not told, who asks about none
    /// in particular is.
    pub async fn check_a_link_between_two_projects_is_of_neither(store: &dyn GraphStore) {
        let base = a_written_code_base(store).await;
        let (engine, elsewhere) = (&base.engine, &base.elsewhere);
        let (build, caller) = (&base.name("build"), &base.name("caller"));
        // What is said of the file, of its function, and of the one that will call it.
        let said = |project| async move {
            let names = |calls: Vec<(String, String, f64, String)>| {
                let names = calls.into_iter().map(|(name, ..)| name);
                names.collect::<Vec<_>>()
            };
            let named = |functions: anyhow::Result<Vec<(String, String)>>| {
                let names = functions.unwrap().into_iter().map(|(name, _)| name);
                names.collect::<Vec<_>>()
            };
            let references = store.find_symbol_references(build, 10, project).await;
            let references = references.unwrap().into_iter().map(|r| r.file_path);
            let count = store.get_function_caller_count(build, project).await;
            let said = [
                store
                    .find_dependent_files(engine, 3, project)
                    .await
                    .unwrap(),
                store.find_impacted_files(engine, 1, project).await.unwrap(),
                references.collect(),
                names(
                    store
                        .get_callers_with_confidence(build, project)
                        .await
                        .unwrap(),
                ),
                names(
                    store
                        .get_callees_with_confidence(caller, project)
                        .await
                        .unwrap(),
                ),
                named(store.get_function_callers_by_name(build, 1, project).await),
                named(store.get_function_callees_by_name(caller, 1, project).await),
                vec![format!("{} callers", count.unwrap())],
            ];
            said.map(sorted)
        };
        let projects = [Some(base.project.id), Some(base.other.id)];
        let before = [said(projects[0]).await, said(projects[1]).await];
        store
            .create_import_relationship(elsewhere, engine, "engine")
            .await
            .unwrap();
        store
            .create_call_relationship(&id_of(&base.caller()), build, None, 0.5, "fuzzy-global")
            .await
            .unwrap();
        assert_eq!([said(projects[0]).await, said(projects[1]).await], before);
        let anywhere = said(None).await;
        let one = "1 callers".to_string();
        let new = [
            elsewhere, elsewhere, elsewhere, caller, build, caller, build, &one,
        ];
        for (k, (said, new)) in anywhere.iter().zip(new).enumerate() {
            assert!(said.contains(new), "{k}: {anywhere:?}");
        }
    }

    /// What a file declares is told in the order of its lines, whatever the order it was written in, and a
    /// name once; what nothing calls, from the function that calls the most.
    pub async fn check_what_is_written_in_any_order_is_told_in_one(store: &dyn GraphStore) {
        let base = a_written_code_base(store).await;
        let (twin, alone) = (base.name("twin"), base.name("alone"));
        // From the last line to the first; two of one name, that call each other.
        let functions = [(90, &alone), (60, &twin), (50, &twin)];
        let functions = functions
            .map(|(line, name)| code_graph::a_function(&base.usage, name, (line, line + 5)));
        store.batch_upsert_functions(&functions).await.unwrap();
        let mut calls: Vec<_> = functions
            .iter()
            .map(|f| a_call(f, &twin, 0.85, "same-file"))
            .collect();
        calls.push(a_call(
            &functions[0],
            &base.name("start"),
            0.5,
            "fuzzy-global",
        ));
        let here = Some(base.project.id);
        store
            .batch_create_call_relationships(&calls, here)
            .await
            .unwrap();
        let summary = store.get_file_functions_summary(&base.usage).await.unwrap();
        let lines: Vec<_> = summary.iter().map(|f| f.line).collect();
        assert_eq!(lines, [5, 14, 22, 50, 60, 90]);
        let names = store.get_file_symbol_names(&base.usage).await.unwrap();
        let expected = ["run", "report", "helper"].map(|n| base.name(n));
        let expected = expected.into_iter().chain([twin.clone(), alone.clone()]);
        assert_eq!(sorted(names.functions), sorted(expected));
        let called = store.get_function_callees_by_name(&alone, 2, here).await;
        let called = called.unwrap().into_iter().filter(|(n, _)| *n == twin);
        assert_eq!(called.count(), 1, "one after the other, a name of one file");

        let entries = |limit| async move {
            let entries = store
                .get_entry_points(base.project.id, limit)
                .await
                .unwrap();
            let say = |e: serde_json::Value| (e["name"].clone(), e["out_degree"].clone());
            entries.into_iter().map(say).collect::<Vec<_>>()
        };
        let expected = [(&alone, 2), (&base.name("report"), 1)]
            .map(|(name, calls)| (serde_json::json!(name), serde_json::json!(calls)));
        assert_eq!(entries(10).await, expected);
        assert_eq!(entries(1).await, expected[..1]);
        let connected = store
            .get_most_connected_files_for_project(base.project.id, 2)
            .await
            .unwrap();
        let connected: Vec<_> = connected.iter().map(|f| &f.path).collect();
        assert_eq!(connected, [&base.engine, &base.model]);
    }

    /// What a change to a file reaches, the files nobody imports, and the import cycles.
    pub async fn check_the_files_that_a_change_reaches(store: &dyn GraphStore) {
        let base = a_written_code_base(store).await;
        let here = Some(base.project.id);
        let both = sorted([base.usage.clone(), base.model.clone()]);
        let dependents = store
            .find_dependent_files(&base.engine, 3, here)
            .await
            .unwrap();
        assert_eq!(sorted(dependents), both);
        let elsewhere = store.find_dependent_files(&base.engine, 3, Some(base.other.id));
        assert!(
            elsewhere.await.unwrap().is_empty(),
            "not a file of that project"
        );
        assert!(store
            .find_dependent_files(&base.usage, 3, here)
            .await
            .unwrap()
            .is_empty());
        let reached = store
            .find_impacted_files(&base.engine, 1, here)
            .await
            .unwrap();
        assert_eq!(sorted(reached), both);

        assert_eq!(
            store.count_orphan_files(base.project.id).await.unwrap(),
            1,
            "README.md"
        );
        // One that nothing imports, but that holds functions.
        assert_eq!(store.count_orphan_files(base.other.id).await.unwrap(), 0);
        let connected = store
            .get_most_connected_files_for_project(base.project.id, 10)
            .await;
        let connected = connected.unwrap();
        let connected: Vec<_> = connected
            .iter()
            .map(|f| (&f.path, f.imports, f.dependents))
            .collect();
        assert_eq!(
            connected,
            [
                (&base.engine, 0, 2),
                (&base.model, 1, 0),
                (&base.usage, 1, 0),
                (&base.readme, 0, 0)
            ]
        );
        let cycles = |id| store.get_circular_dependencies(id);
        assert!(cycles(base.project.id).await.unwrap().is_empty());
        store
            .create_import_relationship(&base.engine, &base.usage, "crate::usage")
            .await
            .unwrap();
        let cycle = vec![base.engine.clone(), base.usage.clone(), base.engine.clone()];
        assert_eq!(cycles(base.project.id).await.unwrap(), [cycle]);
        // Two steps back from the usage, by the engine.
        let dependents = store
            .find_dependent_files(&base.usage, 2, here)
            .await
            .unwrap();
        let all = [base.engine.clone(), base.usage.clone(), base.model.clone()];
        assert_eq!(sorted(dependents), sorted(all));
    }

    /// An `impl` block leads to its type, in its file or not, and to its trait, declared or not.
    pub async fn check_the_types_and_their_traits(store: &dyn GraphStore) {
        let base = a_written_code_base(store).await;
        let (engine, pilot) = (base.name("Engine"), base.name("Pilot"));
        let tunable = base.name("Tunable");
        let id = store.find_trait_by_name(&pilot).await.unwrap();
        assert_eq!(id, Some(format!("{}:{pilot}", base.engine)));
        let id = store.find_trait_by_name(&tunable).await.unwrap();
        assert_eq!(id, Some(format!("external:trait:{}", base.outer_trait())));
        assert_eq!(
            store
                .find_trait_by_name(&base.name("Nowhere"))
                .await
                .unwrap(),
            None
        );
        let info = store.get_trait_info(&pilot).await.unwrap().unwrap();
        assert_eq!((info.is_external, info.source), (false, None));
        let info = store.get_trait_info(&tunable).await.unwrap().unwrap();
        let source = base.outer_trait().split("::").next().map(str::to_string);
        assert_eq!(
            (info.is_external, info.source.clone()),
            (true, source.clone())
        );

        assert_eq!(
            store.find_trait_implementors(&pilot).await.unwrap(),
            std::slice::from_ref(&engine)
        );
        for (name, line) in [(&pilot, 42), (&tunable, 52)] {
            let found = store.get_trait_implementors_detailed(name).await.unwrap();
            let found: Vec<_> = found
                .iter()
                .map(|i| (&i.type_name, &i.file_path, i.line))
                .collect();
            assert_eq!(found, [(&engine, &base.engine, line)]);
        }
        let traits = store.get_type_traits(&engine).await.unwrap();
        assert_eq!(traits, sorted([pilot.clone(), tunable.clone()]));
        let mut traits = store.get_type_trait_implementations(&engine).await.unwrap();
        traits.sort_by_key(|t| t.is_external);
        assert_eq!(traits.len(), 2);
        assert_eq!(
            (&traits[0].name, &traits[0].file_path),
            (&pilot, &base.engine)
        );
        assert_eq!(
            (&traits[1].name, traits[1].source.clone()),
            (&tunable, source)
        );
        assert_eq!(traits[1].full_path, Some(base.outer_trait()));

        let blocks = store.get_impl_blocks(&engine).await.unwrap();
        let blocks = blocks.iter().map(|b| {
            let name = b["trait_name"].as_str().map(str::to_string);
            (b["start_line"].as_u64(), b["end_line"].as_u64(), name)
        });
        assert_eq!(
            sorted(blocks),
            [
                (Some(20), Some(40), None),
                (Some(42), Some(50), Some(pilot.clone())),
                (Some(52), Some(60), Some(tunable))
            ]
        );
        let mut blocks = store.get_type_impl_blocks_detailed(&engine).await.unwrap();
        blocks.sort_by_key(|b| b.line_start);
        let methods: Vec<_> = blocks.iter().map(|b| b.methods.clone()).collect();
        assert_eq!(
            methods,
            [vec![base.name("build")], vec![base.name("tune")], vec![]]
        );
        let named: Vec<_> = blocks.iter().map(|b| b.trait_name.clone()).collect();
        assert_eq!(named, [None, Some(pilot), Some(base.outer_trait())]);
        // The block of another file of the project than the enum it is for.
        let blocks = store
            .get_type_impl_blocks_detailed(&base.name("Mode"))
            .await
            .unwrap();
        assert_eq!(blocks.len(), 1);
        assert_eq!(
            (&blocks[0].file_path, blocks[0].line_start),
            (&base.usage, 30)
        );
    }

    /// What a class inherits from, what inherits from it, and who implements an interface.
    pub async fn check_the_classes_and_what_they_inherit(store: &dyn GraphStore) {
        let base = a_written_code_base(store).await;
        let line = |name: &str, depth: u32| serde_json::json!({"name": base.name(name), "path": base.model, "depth": depth});
        let hierarchy = store
            .get_class_hierarchy(&base.name("Car"), 3)
            .await
            .unwrap();
        assert_eq!(hierarchy["type_name"], serde_json::json!(base.name("Car")));
        assert_eq!(hierarchy["parents"], serde_json::json!([line("Base", 1)]));
        assert_eq!(
            hierarchy["children"],
            serde_json::json!([line("SportsCar", 1)])
        );
        let far = store
            .get_class_hierarchy(&base.name("SportsCar"), 3)
            .await
            .unwrap();
        let parents = serde_json::json!([line("Car", 1), line("Base", 2)]);
        assert_eq!(far["parents"], parents);
        let near = store
            .get_class_hierarchy(&base.name("SportsCar"), 1)
            .await
            .unwrap();
        assert_eq!(near["parents"], serde_json::json!([line("Car", 1)]));

        let classes = store.find_subclasses(&base.name("Base")).await.unwrap();
        let classes: Vec<_> = classes
            .iter()
            .map(|c| (c["name"].clone(), c["depth"].clone(), c["direct"].clone()))
            .collect();
        let expected = [("Car", 1, true), ("SportsCar", 2, false)]
            .map(|(n, depth, direct)| (base.name(n).into(), depth.into(), direct.into()));
        assert_eq!(classes, expected);

        let types = store.find_interface_implementors(&base.name("Pilot")).await;
        let expected = serde_json::json!({"name": base.name("Car"), "path": base.model});
        assert_eq!(types.unwrap(), [expected]);
    }

    /// Who calls a name, who imports it, who imports the file that declares it.
    pub async fn check_the_references_to_a_symbol(store: &dyn GraphStore) {
        let base = a_written_code_base(store).await;
        let here = Some(base.project.id);
        let said = |refs: Vec<SymbolReferenceNode>| {
            let say = |r: SymbolReferenceNode| (r.reference_type, r.file_path, r.line, r.context);
            sorted(refs.into_iter().map(say))
        };
        let import = |file: &String| {
            let context = format!("imports module {}", base.engine);
            ("file_import".to_string(), file.clone(), 0, context)
        };
        let refs = store
            .find_symbol_references(&base.name("Engine"), 10, here)
            .await;
        let imported = format!(
            "imported via crate::engine::{{{}, {}}}",
            base.name("Engine"),
            base.name("Mode")
        );
        assert_eq!(
            said(refs.unwrap()),
            sorted([
                ("import".to_string(), base.usage.clone(), 1, imported),
                import(&base.usage),
                import(&base.model)
            ])
        );
        let refs = store
            .find_symbol_references(&base.name("start"), 10, here)
            .await;
        let called = format!("called from {}", base.name("run"));
        assert_eq!(
            said(refs.unwrap()),
            sorted([
                ("call".to_string(), base.usage.clone(), 5, called),
                import(&base.usage),
                import(&base.model)
            ])
        );
        // One of each kind at most.
        let refs = store
            .find_symbol_references(&base.name("start"), 1, here)
            .await;
        assert_eq!(refs.unwrap().len(), 2);
        let there = Some(base.other.id);
        let refs = store
            .find_symbol_references(&base.name("start"), 10, there)
            .await;
        let called = format!("called from {}", base.name("caller"));
        assert_eq!(
            said(refs.unwrap()),
            [("call".to_string(), base.elsewhere.clone(), 7, called)]
        );
    }

    /// A file goes with its symbols and with what led to them; the files that are gone from the disk go
    /// together, and are counted with their symbols.
    pub async fn check_a_file_goes_with_its_symbols(store: &dyn GraphStore) {
        let base = a_written_code_base(store).await;
        let here = Some(base.project.id);
        let start = base.name("start");
        store.delete_file(&base.usage).await.unwrap();
        assert!(store.get_file(&base.usage).await.unwrap().is_none());
        let left = store.get_function_caller_count(&start, here).await.unwrap();
        assert_eq!(left, 0, "`run` went with its file");
        assert!(store
            .get_file_functions_summary(&base.usage)
            .await
            .unwrap()
            .is_empty());
        assert!(store
            .get_type_impl_blocks_detailed(&base.name("Mode"))
            .await
            .unwrap()
            .is_empty());
        let dependents = store
            .find_dependent_files(&base.engine, 3, here)
            .await
            .unwrap();
        assert_eq!(dependents, std::slice::from_ref(&base.model));
        store.delete_file(&base.usage).await.expect("twice is once");

        // The model has three classes, and README.md nothing.
        let left = [base.engine.clone()];
        let gone = store
            .delete_stale_files(base.project.id, &left)
            .await
            .unwrap();
        let expected = sorted([base.model.clone(), base.readme.clone()]);
        assert_eq!((gone.0, gone.1, sorted(gone.2)), (2, 3, expected));
        assert_eq!(
            store.get_project_file_paths(base.project.id).await.unwrap(),
            left
        );
        assert!(store
            .find_subclasses(&base.name("Base"))
            .await
            .unwrap()
            .is_empty());
        let again = store
            .delete_stale_files(base.project.id, &left)
            .await
            .unwrap();
        assert_eq!(again, (0, 0, vec![]));
        // Neither what is left nor the other project lost anything.
        let functions = store
            .get_file_functions_summary(&base.engine)
            .await
            .unwrap();
        assert_eq!(functions.len(), 4);
        let there = Some(base.other.id);
        assert_eq!(
            store
                .get_function_caller_count(&start, there)
                .await
                .unwrap(),
            1
        );
        // Written again, the file is linked again.
        base.parsed().sync(store).await.unwrap();
        assert_eq!(
            store.get_function_caller_count(&start, here).await.unwrap(),
            1
        );
        // Three functions, a block, and two imports that are not counted.
        let left = [&base.engine, &base.model, &base.readme].map(String::clone);
        let gone = store.delete_stale_files(base.project.id, &left).await;
        assert_eq!(gone.unwrap(), (1, 4, vec![base.usage.clone()]));
    }

    /// What a commit touched, and the history of a file. A file that the base does not hold is left out;
    /// a commit read again without its figures keeps those it had; what is deleted is not told any more.
    pub async fn check_the_commits_say_what_they_touched(store: &dyn GraphStore) {
        let base = a_written_code_base(store).await;
        let (engine, usage) = (&base.engine, &base.usage);
        base.commit(store, 1, &[&[], &[usage], &[usage, engine]])
            .await
            .unwrap();
        let first = base.a_commit(1).hash;
        let written = [
            touched(usage, Some(12), Some(3)),
            touched("/code-graph/not/indexed.rs", Some(5), Some(5)),
            touched(engine, Some(1), None),
        ];
        store.create_commit_touches(&first, &written).await.unwrap();
        let said = |files: Vec<CommitFileInfo>| {
            let say = |f: CommitFileInfo| (f.path, f.additions, f.deletions);
            files.into_iter().map(say).collect::<Vec<_>>()
        };
        let line = |path: &String, additions, deletions| (path.clone(), additions, deletions);
        assert_eq!(
            said(store.get_commit_files(&first).await.unwrap()),
            [line(engine, Some(1), None), line(usage, Some(12), Some(3))]
        );
        let again = [
            touched(usage, None, None),
            touched(engine, Some(2), Some(7)),
        ];
        store.create_commit_touches(&first, &again).await.unwrap();
        assert_eq!(
            said(store.get_commit_files(&first).await.unwrap()),
            [
                line(engine, Some(2), Some(7)),
                line(usage, Some(12), Some(3))
            ]
        );

        let history = store.get_file_history(usage, None).await.unwrap();
        let commits = history.iter().map(|h| CommitNode {
            hash: h.hash.clone(),
            message: h.message.clone(),
            author: h.author.clone(),
            timestamp: h.timestamp,
        });
        let commits: Vec<_> = commits.map(|c| commit_fields(&c)).collect();
        let latest_first = [3, 2, 1].map(|n| commit_fields(&base.a_commit(n)));
        assert_eq!(commits, latest_first);
        let figures = (history[2].additions, history[2].deletions);
        assert_eq!(figures, (Some(12), Some(3)));
        assert_eq!((history[0].additions, history[0].deletions), (None, None));
        let latest = store.get_file_history(usage, Some(2)).await.unwrap();
        assert_eq!(latest.len(), 2);
        assert_eq!(latest[0].hash, base.a_commit(3).hash);

        // What is not there says nothing.
        assert!(store
            .get_file_history("/code-graph/not/indexed.rs", None)
            .await
            .unwrap()
            .is_empty());
        let unknown = "no such commit";
        store.create_commit_touches(unknown, &again).await.unwrap();
        assert!(store.get_commit_files(unknown).await.unwrap().is_empty());
        store.delete_commit(&base.a_commit(2).hash).await.unwrap();
        let history = store.get_file_history(usage, None).await.unwrap();
        let left: Vec<&String> = history.iter().map(|h| &h.hash).collect();
        assert_eq!(left, [&base.a_commit(3).hash, &first]);
        store.delete_file(engine).await.unwrap();
        assert_eq!(
            said(store.get_commit_files(&first).await.unwrap()),
            [line(usage, Some(12), Some(3))]
        );
    }

    /// `(file, file, count)` of each pair, in the order of the answer.
    async fn the_pairs(
        store: &dyn GraphStore,
        project: Uuid,
        min_count: i64,
    ) -> Vec<(String, String, i64)> {
        let pairs = store.get_co_change_graph(project, min_count, 100).await;
        let pairs = pairs.unwrap();
        assert!(pairs.iter().all(|p| p.last_at.is_some()));
        assert_eq!(
            store
                .count_co_change_pairs(project, min_count)
                .await
                .unwrap() as usize,
            pairs.len()
        );
        let say = |p: CoChangePair| (p.file_a, p.file_b, p.count);
        pairs.into_iter().map(say).collect()
    }

    /// The files that commits touch together: the pairs seen often enough are kept, each computation
    /// adds the commits since the last one, and only the strongest pairs stay.
    pub async fn check_the_files_that_change_together(store: &dyn GraphStore) {
        let base = a_written_code_base(store).await;
        let (readme, engine) = (&base.readme, &base.engine);
        let (model, usage) = (&base.model, &base.usage);
        let project = base.project.id;
        let pair = |a: &String, b: &String, count| (a.clone(), b.clone(), count);
        // In both orders, and with a file of the other project.
        let commits: [&[&String]; 7] = [
            &[usage, engine],
            &[engine, usage],
            &[usage, &base.elsewhere, engine],
            &[engine, model],
            &[model, engine],
            &[usage, readme],
            &[usage],
        ];
        base.commit(store, 1, &commits).await.unwrap();
        assert_eq!(the_pairs(store, project, 0).await, []);

        let counted = store.compute_co_changed(project, None, 2, 500).await;
        assert_eq!(counted.unwrap(), 2);
        let expected = [pair(engine, usage, 3), pair(engine, model, 2)];
        assert_eq!(the_pairs(store, project, 1).await, expected);
        assert_eq!(the_pairs(store, project, 3).await, expected[..1]);
        let first = store.get_co_change_graph(project, 1, 1).await.unwrap();
        assert_eq!((first.len(), first[0].count), (1, 3));
        let dated = store.get_project(project).await.unwrap().unwrap();
        assert!(dated.last_co_change_computed_at.is_some());
        // From one file, whatever its side in the pair.
        let with = |path: &str, min_count| {
            let path = path.to_string();
            async move {
                let with = store.get_file_co_changers(&path, min_count, 10).await;
                let say = |c: CoChanger| (c.path, c.count);
                with.unwrap().into_iter().map(say).collect::<Vec<_>>()
            }
        };
        assert_eq!(
            with(engine, 1).await,
            [(usage.clone(), 3), (model.clone(), 2)]
        );
        assert_eq!(with(engine, 3).await, [(usage.clone(), 3)]);
        assert_eq!(with(usage, 1).await, [(engine.clone(), 3)]);
        assert_eq!(with(readme, 1).await, []);
        assert_eq!(with("/code-graph/not/indexed.rs", 1).await, []);
        // A file is of the project that it names, whichever else contains it.
        let guest = base.elsewhere.as_str();
        store.link_file_to_project(guest, project).await.unwrap();
        // The other project has none of them, before its own computation as after.
        assert_eq!(the_pairs(store, base.other.id, 0).await, []);
        let counted = store.compute_co_changed(base.other.id, None, 1, 500).await;
        assert_eq!(counted.unwrap(), 0);
        assert_eq!(the_pairs(store, base.other.id, 0).await, []);

        // Since the fifth commit: the sixth, that was not counted alone, and one more.
        let commits: [&[&String]; 1] = [&[engine, &base.elsewhere, usage]];
        base.commit(store, 8, &commits).await.unwrap();
        let since = Some(base.a_commit(5).timestamp);
        let counted = store.compute_co_changed(project, since, 1, 500).await;
        assert_eq!(counted.unwrap(), 2);
        assert_eq!(
            the_pairs(store, project, 1).await,
            [
                pair(engine, usage, 4),
                pair(engine, model, 2),
                pair(readme, usage, 1)
            ]
        );
        // Nothing new, and room for two pairs.
        let since = Some(base.a_commit(8).timestamp);
        let counted = store.compute_co_changed(project, since, 1, 2).await;
        assert_eq!(counted.unwrap(), 0);
        let expected = [pair(engine, usage, 4), pair(engine, model, 2)];
        assert_eq!(the_pairs(store, project, 0).await, expected);
        // A file goes with its pairs.
        store.delete_file(model).await.unwrap();
        assert_eq!(the_pairs(store, project, 0).await, expected[..1]);
    }

    /// The pairs that others lead to: through one file, or two when it is asked for; never one that is
    /// a pair already. Of two paths of the same score, the first files. What no co-change leads to any
    /// more goes.
    pub async fn check_the_files_that_co_changes_lead_to(store: &dyn GraphStore) {
        let base = a_written_code_base(store).await;
        let (readme, engine) = (&base.readme, &base.engine);
        let (model, usage) = (&base.model, &base.usage);
        let project = base.project.id;
        // readme — usage — engine — model, the last one two times out of three.
        let commits: [&[&String]; 8] = [
            &[readme, usage],
            &[readme, usage],
            &[readme, usage],
            &[usage, engine],
            &[usage, engine],
            &[usage, engine],
            &[engine, model],
            &[engine, model],
        ];
        base.commit(store, 1, &commits).await.unwrap();
        let from = |path: &str, min_score| {
            let path = path.to_string();
            async move {
                let from = store.get_file_transitive_co_changers(&path, min_score, 10);
                let say = |c: TransitiveCoChanger| {
                    let score = (c.score * 1000.0).round() as i64;
                    (c.path, score, c.depth, c.via)
                };
                from.await.unwrap().into_iter().map(say).collect::<Vec<_>>()
            }
        };
        let compute = |depth, min_score| async move {
            let pairs = store.compute_co_changed_transitive(project, depth, min_score);
            pairs.await.unwrap()
        };
        let line = |path: &String, score, depth, via: &[&String]| {
            let via: Vec<String> = via.iter().map(|v| v.to_string()).collect();
            (path.clone(), score, depth, via)
        };
        assert_eq!(compute(2, 0.1).await, 0, "no co-change was computed");
        store
            .compute_co_changed(project, None, 1, 500)
            .await
            .unwrap();
        assert_eq!(compute(2, 0.1).await, 2);
        let close = [line(engine, 1000, 2, &[usage])];
        assert_eq!(from(readme, 0.1).await, close);
        assert_eq!(from(model, 0.1).await, [line(usage, 667, 2, &[engine])]);
        assert_eq!(from(usage, 0.1).await, [line(model, 667, 2, &[engine])]);
        // One step further; `via` goes from the first path to the second, whoever asks.
        assert_eq!(compute(3, 0.1).await, 3);
        let far = line(model, 667, 3, &[usage, engine]);
        assert_eq!(from(readme, 0.1).await, [close[0].clone(), far]);
        assert_eq!(from(readme, 0.9).await, close);
        assert_eq!(
            from(model, 0.1).await,
            [
                line(readme, 667, 3, &[usage, engine]),
                line(usage, 667, 2, &[engine])
            ]
        );
        // A score that they do not reach, then no co-change at all: nothing is left of them.
        assert_eq!(compute(3, 0.9).await, 1);
        assert_eq!(from(model, 0.0).await, []);
        store.compute_co_changed(project, None, 1, 0).await.unwrap();
        assert_eq!(compute(2, 0.0).await, 0);
        assert_eq!(from(readme, 0.0).await, []);

        // From the readme to the usage by the engine or by the model.
        let commits: [&[&String]; 4] = [
            &[readme, model],
            &[model, usage],
            &[readme, engine],
            &[engine, usage],
        ];
        base.commit(store, 11, &commits).await.unwrap();
        let since = Some(base.a_commit(10).timestamp);
        let counted = store.compute_co_changed(project, since, 1, 500).await;
        assert_eq!(counted.unwrap(), 4);
        // Three steps lead to no other pair: from the readme they come back to the engine or the model.
        for depth in [2, 3] {
            assert_eq!(compute(depth, 0.1).await, 2);
            assert_eq!(from(readme, 0.1).await, [line(usage, 1000, 2, &[engine])]);
            assert_eq!(from(engine, 0.1).await, [line(model, 1000, 2, &[readme])]);
        }
        // Two steps, however weak, before three: readme — engine — usage, where the engine and the readme
        // go together one time for three of readme — model — engine — usage.
        store.compute_co_changed(project, None, 1, 0).await.unwrap();
        let (three, one) = (
            [[readme, model], [model, engine], [engine, usage]],
            [readme, engine],
        );
        let commits: Vec<[&String; 2]> = [three, three, three]
            .concat()
            .into_iter()
            .chain([one])
            .collect();
        let commits: Vec<&[&String]> = commits.iter().map(|c| c.as_slice()).collect();
        base.commit(store, 21, &commits).await.unwrap();
        let since = Some(base.a_commit(20).timestamp);
        let counted = store.compute_co_changed(project, since, 1, 500).await;
        assert_eq!(counted.unwrap(), 4);
        assert_eq!(compute(3, 0.1).await, 2);
        assert_eq!(from(readme, 0.1).await, [line(usage, 333, 2, &[engine])]);
        assert_eq!(from(usage, 0.5).await, [line(model, 1000, 2, &[engine])]);
    }

    /// The files that a task modifies, and those that import them.
    pub async fn check_the_files_that_a_task_modifies(store: &dyn GraphStore) {
        let base = a_written_code_base(store).await;
        let plan = a_plan(base.project.id, "files of a task", 1, at(0));
        store.create_plan(&plan).await.unwrap();
        let task = a_task(Some("a task that modifies files"));
        store.create_task(plan.id, &task).await.unwrap();
        let modified = || async {
            let details = store.get_task_with_full_details(task.id).await.unwrap();
            sorted(details.expect("the task exists").modifies_files)
        };
        let impact = || async { store.analyze_task_impact(task.id).await.unwrap() };
        assert!(modified().await.is_empty() && impact().await.is_empty());
        // A file that imports one that imports the engine.
        store
            .create_import_relationship(&base.elsewhere, &base.usage, "usage")
            .await
            .unwrap();
        let files = [
            base.readme.clone(),
            base.engine.clone(),
            "/code-graph/not/indexed.rs".to_string(),
        ];
        for _ in 0..2 {
            store.link_task_to_files(task.id, &files).await.unwrap();
        }
        assert_eq!(modified().await, sorted(files[..2].to_vec()));
        let by_the_engine = [&base.engine, &base.model, &base.usage, &base.elsewhere];
        let reached = by_the_engine.into_iter().chain([&base.readme]).cloned();
        assert_eq!(impact().await, sorted(reached));
        // An unknown task links nothing.
        store
            .link_task_to_files(Uuid::new_v4(), &files)
            .await
            .unwrap();
        store.delete_file(&base.engine).await.unwrap();
        let left = std::slice::from_ref(&base.readme);
        assert_eq!(modified().await, left);
        assert_eq!(impact().await, left);
        store.delete_plan(plan.id).await.unwrap();
        assert!(store.get_file(&base.readme).await.unwrap().is_some());
    }

    // ------------------------------------------------------------------
    // 1. Uniqueness: File.path is global, Alert.dedup_key collapses.
    // ------------------------------------------------------------------

    /// A path names one `File` whatever project writes it (the last writer wins),
    /// and two alerts with one `dedup_key` are one node whose `occurrence_count`
    /// counts both and whose message is the latest one.
    pub async fn check_uniqueness(store: &dyn GraphStore) {
        let a = a_project("unique-a");
        let b = a_project("unique-b");
        store.create_project(&a).await.unwrap();
        store.create_project(&b).await.unwrap();

        let path = format!("conformance/{}/unique.rs", Uuid::new_v4());
        store
            .upsert_file(&a_file(&path, Some(a.id), "h1"))
            .await
            .unwrap();
        store
            .upsert_file(&a_file(&path, Some(b.id), "h2"))
            .await
            .unwrap();
        let got = store
            .get_file(&path)
            .await
            .unwrap()
            .expect("the file exists");
        assert_eq!(got.hash, "h2", "last writer wins on the same path");
        assert_eq!(got.project_id, Some(b.id), "the path now belongs to b");
        let hits = store.find_files_by_path_suffix(&path, 10).await.unwrap();
        assert_eq!(hits.len(), 1, "one node per path: {hits:?}");
        assert_eq!(
            store.list_project_files(b.id).await.unwrap().len(),
            1,
            "b contains the file"
        );

        let first = AlertNode::new_for_subject(
            "conformance".to_string(),
            AlertSeverity::Warning,
            "first wording".to_string(),
            Some(a.id),
            "the-condition",
        );
        let mut second = AlertNode::new_for_subject(
            "conformance".to_string(),
            AlertSeverity::Warning,
            "second wording".to_string(),
            Some(a.id),
            "the-condition",
        );
        second.id = Uuid::new_v4();
        assert_eq!(first.dedup_key, second.dedup_key);
        store.create_alert(&first).await.unwrap();
        store.create_alert(&second).await.unwrap();
        let (alerts, total) = store.list_alerts(Some(a.id), None, 10, 0).await.unwrap();
        assert_eq!(total, 1, "one dedup_key, one alert: {alerts:?}");
        assert_eq!(alerts.len(), 1);
        assert_eq!(alerts[0].id, first.id, "the first id is the node's id");
        assert_eq!(alerts[0].occurrence_count, 2, "both observations counted");
        assert_eq!(
            alerts[0].message, "second wording",
            "the message is the latest"
        );
        let kept = store
            .get_alert(first.id)
            .await
            .unwrap()
            .expect("first id kept");
        assert_eq!(kept.occurrence_count, 2);
        let said = AlertSeverity::Warning.weight() * (1.0 + 2.0_f64.ln() / 10.0);
        assert!(
            (kept.priority - said).abs() < 1e-6,
            "what comes back comes higher: {} for {said}",
            kept.priority
        );
        assert!(
            store.get_alert(second.id).await.unwrap().is_none(),
            "the second id never became a node"
        );

        store.delete_file(&path).await.unwrap();
        // No store deletes an alert, and obrain keeps a project as long as something is left beside it.
        store.delete_project(a.id, &a.name).await.ok();
        store.delete_project(b.id, &b.name).await.ok();
    }

    // ------------------------------------------------------------------
    // 2. MERGE idempotence.
    // ------------------------------------------------------------------

    /// Repeating a MERGE-based write changes nothing: files (single and batch),
    /// the project-file link, a task dependency, a protocol upsert.
    pub async fn check_merge_idempotence(store: &dyn GraphStore) {
        let p = a_project("merge");
        store.create_project(&p).await.unwrap();
        let f1 = format!("conformance/{}/one.rs", p.id);
        let f2 = format!("conformance/{}/two.rs", p.id);

        store
            .upsert_file(&a_file(&f1, Some(p.id), "h"))
            .await
            .unwrap();
        store
            .upsert_file(&a_file(&f1, Some(p.id), "h"))
            .await
            .unwrap();
        assert_eq!(store.count_project_files(p.id).await.unwrap(), 1);

        let batch = vec![
            a_file(&f1, Some(p.id), "h"),
            a_file(&f2, Some(p.id), "h"),
            a_file(&f2, Some(p.id), "h"),
        ];
        store.batch_upsert_files(&batch).await.unwrap();
        store.batch_upsert_files(&batch).await.unwrap();
        assert_eq!(
            store.count_project_files(p.id).await.unwrap(),
            2,
            "a batch with a duplicate, applied twice, is two files"
        );
        store.link_file_to_project(&f1, p.id).await.unwrap();
        store.link_file_to_project(&f1, p.id).await.unwrap();
        assert_eq!(store.count_project_files(p.id).await.unwrap(), 2);
        let mut paths = store.get_project_file_paths(p.id).await.unwrap();
        paths.sort();
        assert_eq!(paths, vec![f1.clone(), f2.clone()]);
        assert_eq!(store.list_project_files(p.id).await.unwrap().len(), 2);

        let plan = a_plan(p.id, "merge plan", 1, Utc::now());
        store.create_plan(&plan).await.unwrap();
        let t1 = a_task(Some("t1"));
        let t2 = a_task(Some("t2"));
        store.create_task(plan.id, &t1).await.unwrap();
        store.create_task(plan.id, &t2).await.unwrap();
        store.add_task_dependency(t1.id, t2.id).await.unwrap();
        store.add_task_dependency(t1.id, t2.id).await.unwrap();
        let deps = store.get_task_dependencies(t1.id).await.unwrap();
        assert_eq!(ids(&deps, |t| t.id), vec![t2.id], "one DEPENDS_ON edge");
        let blockers = store.get_task_blockers(t1.id).await.unwrap();
        assert_eq!(ids(&blockers, |t| t.id), vec![t2.id]);

        let proto = Protocol::new(Some(p.id), "merge protocol", Uuid::new_v4());
        store.upsert_protocol(&proto).await.unwrap();
        store.upsert_protocol(&proto).await.unwrap();
        // A project's listing is its OWN protocols plus the instance's transverse ones
        // (`project_id IS NULL`), and the instance seeds some of those: `total` counts
        // both, so it is not this project's count. The check is about the upsert, so it
        // is read on the rows of this project (the just-upserted one is the freshest, so
        // the first page always holds it).
        let (listed, _total) = store
            .list_protocols(Some(p.id), None, 100, 0)
            .await
            .unwrap();
        let mine: Vec<&Protocol> = listed
            .iter()
            .filter(|listed| listed.project_id == Some(p.id))
            .collect();
        assert_eq!(mine.len(), 1, "one protocol after two upserts");
        assert_eq!(mine[0].id, proto.id, "the row left is the one upserted");

        assert!(store.delete_protocol(proto.id).await.unwrap());
        store.delete_plan(plan.id).await.unwrap();
        store.delete_file(&f1).await.unwrap();
        store.delete_file(&f2).await.unwrap();
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// The scope rule of the transverse library, on protocols — the one skills follow:
    /// a project's listing holds that project's protocols PLUS the instance's transverse
    /// ones (`project_id IS NULL`), and never another project's; a listing with no
    /// project is the transverse set alone.
    ///
    /// This is the rule [`check_merge_idempotence`] used to trip over: `total` counts the
    /// transverse protocols, and an instance that seeded some reads more than the
    /// project's own count. Nothing pinned the rule until this check.
    pub async fn check_protocol_scope_rule(store: &dyn GraphStore) {
        let a = a_project("scope-a");
        let b = a_project("scope-b");
        store.create_project(&a).await.unwrap();
        store.create_project(&b).await.unwrap();

        let shared = Protocol::new(None, "scope transverse", Uuid::new_v4());
        let own_a = Protocol::new(Some(a.id), "scope own a", Uuid::new_v4());
        let own_b = Protocol::new(Some(b.id), "scope own b", Uuid::new_v4());
        for protocol in [&shared, &own_a, &own_b] {
            store.upsert_protocol(protocol).await.unwrap();
        }

        let (listed_a, _) = store
            .list_protocols(Some(a.id), None, 100, 0)
            .await
            .unwrap();
        let seen_a = ids(&listed_a, |p| p.id);
        assert!(
            seen_a.contains(&own_a.id),
            "a project sees its own protocol"
        );
        assert!(
            seen_a.contains(&shared.id),
            "a project sees the transverse protocol"
        );
        assert!(
            !seen_a.contains(&own_b.id),
            "a project never sees another project's protocol"
        );

        let (listed_none, _) = store.list_protocols(None, None, 100, 0).await.unwrap();
        let seen_none = ids(&listed_none, |p| p.id);
        assert!(
            seen_none.contains(&shared.id),
            "the transverse scope lists the transverse protocol"
        );
        assert!(
            !seen_none.contains(&own_a.id),
            "the transverse scope lists no project's protocol"
        );

        for protocol in [&shared, &own_a, &own_b] {
            assert!(store.delete_protocol(protocol.id).await.unwrap());
        }
        store.delete_project(a.id, &a.name).await.unwrap();
        store.delete_project(b.id, &b.name).await.unwrap();
    }

    // ------------------------------------------------------------------
    // 3. Compare-and-swap on protocol runs, under concurrency.
    // ------------------------------------------------------------------

    /// One running root run per protocol (children and the runs of the RFCs
    /// exempt, a completed run frees the slot) and `update_protocol_run` refuses a stale version — the
    /// compare-and-swap, one caller at a time. The race is
    /// [`check_concurrent_create_protocol_run`].
    pub async fn check_cas_protocol_run(store: &dyn GraphStore) {
        let p = a_project("cas");
        store.create_project(&p).await.unwrap();
        let proto = Protocol::new(Some(p.id), "cas protocol", Uuid::new_v4());
        store.upsert_protocol(&proto).await.unwrap();

        let root = a_run(&proto, None, at(0));
        store.create_protocol_run(&root).await.unwrap();
        let second = a_run(&proto, None, at(1));
        let refused = store.create_protocol_run(&second).await;
        assert!(refused.is_err(), "a second running root run is refused");
        assert!(
            store.get_protocol_run(second.id).await.unwrap().is_none(),
            "the refused run left nothing behind"
        );
        let child = a_run(&proto, Some(&root), at(2));
        store.create_protocol_run(&child).await.unwrap();
        // Each RFC goes through its life beside the others, and beside that one.
        let of_an_rfc = [5, 6].map(|seconds| ProtocolRun {
            triggered_by: "rfc-transition".into(),
            ..a_run(&proto, None, at(seconds))
        });
        for run in &of_an_rfc {
            store.create_protocol_run(run).await.unwrap();
        }

        let mut done = store.get_protocol_run(root.id).await.unwrap().unwrap();
        assert_eq!(done.version, 0);
        done.status = RunStatus::Completed;
        done.completed_at = Some(at(3));
        store.update_protocol_run(&mut done).await.unwrap();
        assert_eq!(done.version, 1, "the version is bumped in place");
        let third = a_run(&proto, None, at(4));
        store
            .create_protocol_run(&third)
            .await
            .expect("the slot is free once the root completed");

        let mut fresh = store.get_protocol_run(third.id).await.unwrap().unwrap();
        let mut stale = fresh.clone();
        fresh.status = RunStatus::Failed;
        store.update_protocol_run(&mut fresh).await.unwrap();
        assert_eq!(fresh.version, 1);
        stale.status = RunStatus::Cancelled;
        assert!(
            store.update_protocol_run(&mut stale).await.is_err(),
            "a stale version loses the CAS"
        );
        let stored = store.get_protocol_run(third.id).await.unwrap().unwrap();
        assert_eq!(
            stored.status,
            RunStatus::Failed,
            "the first writer's update stands"
        );
        assert_eq!(stored.version, 1);

        assert!(store.delete_protocol(proto.id).await.unwrap());
        for r in [&root, &child, &third].into_iter().chain(&of_an_rfc) {
            store.delete_protocol_run(r.id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// The same compare-and-swap under contention: of 8 root runs created at
    /// once for one protocol, exactly one wins and the store holds one running
    /// run. (Neo4j's `WHERE NOT EXISTS { running root } CREATE ...` reads before
    /// it locks, so concurrent transactions all pass the check: see
    /// `EXPECTED_DIVERGENCES`.)
    pub async fn check_concurrent_create_protocol_run(store: &dyn GraphStore) {
        let p = a_project("cas-race");
        store.create_project(&p).await.unwrap();
        let racing = Protocol::new(Some(p.id), "cas race", Uuid::new_v4());
        store.upsert_protocol(&racing).await.unwrap();
        let runs: Vec<ProtocolRun> = (0..8).map(|i| a_run(&racing, None, at(10 + i))).collect();
        let outcomes = join_all(runs.iter().map(|r| store.create_protocol_run(r))).await;
        let created = outcomes.iter().filter(|o| o.is_ok()).count();
        let (_, running) = store
            .list_protocol_runs(racing.id, Some(RunStatus::Running), 100, 0)
            .await
            .unwrap();

        assert!(store.delete_protocol(racing.id).await.unwrap());
        for r in &runs {
            store.delete_protocol_run(r.id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.unwrap();

        assert_eq!(
            created, 1,
            "exactly one of 8 concurrent root creations wins: {outcomes:?}"
        );
        assert_eq!(running, 1, "and the store holds exactly one running run");
    }

    // ------------------------------------------------------------------
    // 3b. External events: journal and delivery claim (ingress, PR 1/5).
    // ------------------------------------------------------------------

    fn an_external_event(trigger_id: Uuid, outcome: IngressOutcome, seconds: i64) -> ExternalEvent {
        ExternalEvent {
            id: Uuid::new_v4(),
            trigger_id,
            source: "github".to_string(),
            outcome,
            reason: None,
            delivery_id: Some(format!("delivery-{seconds}")),
            event_type: Some("push".to_string()),
            action: None,
            body_bytes: 42,
            received_at: at(seconds),
        }
    }

    /// The journal of one trigger lists newest first by `received_at` (not by
    /// insertion order: the events are written 2, 3, 1), honours the limit, never
    /// shows another trigger's events, and reads back every field it was given,
    /// the absent optional ones as `None` (never `Some("")`). There is no delete
    /// in the trait: the events are scoped to fresh trigger ids and left behind.
    pub async fn check_external_event_journal(store: &dyn GraphStore) {
        let (a, b) = (Uuid::new_v4(), Uuid::new_v4());
        let mut rejected = an_external_event(a, IngressOutcome::Rejected, 2);
        rejected.reason = Some("invalid_signature".to_string());
        rejected.delivery_id = None;
        rejected.event_type = None;
        rejected.body_bytes = 0;
        let mut accepted = an_external_event(a, IngressOutcome::Accepted, 3);
        accepted.action = Some("opened".to_string());
        accepted.body_bytes = 1_048_576;
        let oldest = an_external_event(a, IngressOutcome::Accepted, 1);
        let foreign = an_external_event(b, IngressOutcome::Accepted, 4);
        for e in [&rejected, &accepted, &oldest, &foreign] {
            store.record_external_event(e).await.unwrap();
        }

        let listed = store.list_external_events(a, 10).await.unwrap();
        assert_eq!(
            ids(&listed, |e| e.id),
            vec![accepted.id, rejected.id, oldest.id],
            "newest received_at first, and b's event does not leak into a's journal"
        );
        assert_eq!(listed[0], accepted, "every field reads back");
        assert_eq!(
            listed[1], rejected,
            "absent optional fields read back as None"
        );
        assert_eq!(listed[2], oldest);

        let limited = store.list_external_events(a, 2).await.unwrap();
        assert_eq!(
            ids(&limited, |e| e.id),
            vec![accepted.id, rejected.id],
            "the limit keeps the newest"
        );
        let only_b = store.list_external_events(b, 10).await.unwrap();
        assert_eq!(ids(&only_b, |e| e.id), vec![foreign.id]);
        assert!(
            store
                .list_external_events(Uuid::new_v4(), 10)
                .await
                .unwrap()
                .is_empty(),
            "a trigger with no event has an empty journal"
        );
    }

    /// A delivery is claimed once per trigger: the first claim wins, a replay of
    /// the same key on the same trigger is refused (however often), while the same
    /// key on another trigger and another key on the same trigger are both free.
    /// The claims have no delete in the trait and are left behind (fresh ids).
    pub async fn check_external_delivery_claim(store: &dyn GraphStore) {
        let (a, b) = (Uuid::new_v4(), Uuid::new_v4());
        assert!(store
            .claim_external_delivery(a, "github:d-1")
            .await
            .unwrap());
        assert!(
            !store
                .claim_external_delivery(a, "github:d-1")
                .await
                .unwrap(),
            "a replay on the same trigger is refused"
        );
        assert!(
            !store
                .claim_external_delivery(a, "github:d-1")
                .await
                .unwrap(),
            "and stays refused"
        );
        assert!(
            store
                .claim_external_delivery(b, "github:d-1")
                .await
                .unwrap(),
            "the same key on another trigger is a different delivery"
        );
        assert!(
            store
                .claim_external_delivery(a, "github:d-2")
                .await
                .unwrap(),
            "another key on the same trigger is a different delivery"
        );
        assert!(!store
            .claim_external_delivery(b, "github:d-1")
            .await
            .unwrap());
    }

    /// A released claim is free again (the ingress route releases its claims when
    /// the journal write fails, so the sender's redelivery is not refused as a
    /// replay); releasing an absent claim is `false` and harmless; a release never
    /// touches another trigger's claim of the same key.
    pub async fn check_external_delivery_release(store: &dyn GraphStore) {
        let (a, b) = (Uuid::new_v4(), Uuid::new_v4());
        assert!(store.claim_external_delivery(a, "body:x").await.unwrap());
        assert!(store.claim_external_delivery(b, "body:x").await.unwrap());
        assert!(
            store.release_external_delivery(a, "body:x").await.unwrap(),
            "an existing claim is released"
        );
        assert!(
            !store.release_external_delivery(a, "body:x").await.unwrap(),
            "releasing twice finds nothing"
        );
        assert!(
            store.claim_external_delivery(a, "body:x").await.unwrap(),
            "a released delivery can be claimed again"
        );
        assert!(
            !store.claim_external_delivery(b, "body:x").await.unwrap(),
            "b's claim was not released by a's release"
        );
    }

    /// Retention: the purge deletes the events received strictly before the cutoff,
    /// of every trigger, and keeps the others. The timestamps (year 2000) sit far
    /// below every other check's (`at()`, 2026), so a concurrent check never loses
    /// its events to this purge.
    pub async fn check_external_event_purge(store: &dyn GraphStore) {
        let (a, b) = (Uuid::new_v4(), Uuid::new_v4());
        let when = |y, m| Utc.with_ymd_and_hms(y, m, 1, 0, 0, 0).unwrap();
        let mut old_a = an_external_event(a, IngressOutcome::Accepted, 0);
        old_a.received_at = when(2000, 1);
        let mut old_b = an_external_event(b, IngressOutcome::Rejected, 0);
        old_b.received_at = when(2000, 6);
        let mut kept = an_external_event(a, IngressOutcome::Accepted, 0);
        kept.received_at = when(2001, 6);
        let mut at_cutoff = an_external_event(b, IngressOutcome::Accepted, 0);
        at_cutoff.received_at = when(2001, 1);
        for e in [&old_a, &old_b, &kept, &at_cutoff] {
            store.record_external_event(e).await.unwrap();
        }
        let purged = store
            .purge_external_events_before(when(2001, 1))
            .await
            .unwrap();
        assert!(purged >= 2, "both old events are counted: {purged}");
        assert_eq!(
            ids(&store.list_external_events(a, 10).await.unwrap(), |e| e.id),
            vec![kept.id],
            "a keeps only its recent event"
        );
        assert_eq!(
            ids(&store.list_external_events(b, 10).await.unwrap(), |e| e.id),
            vec![at_cutoff.id],
            "an event received exactly at the cutoff is kept"
        );
        assert_eq!(
            store
                .purge_external_events_before(when(2001, 1))
                .await
                .unwrap(),
            0,
            "a second purge finds nothing"
        );
    }

    /// The claim under contention: of 8 concurrent claims of one delivery,
    /// exactly one wins.
    pub async fn check_concurrent_external_delivery_claim(store: &dyn GraphStore) {
        let trigger = Uuid::new_v4();
        let outcomes =
            join_all((0..8).map(|_| store.claim_external_delivery(trigger, "github:race"))).await;
        let won = outcomes.iter().filter(|o| matches!(o, Ok(true))).count();
        assert_eq!(
            won, 1,
            "exactly one of 8 concurrent claims wins: {outcomes:?}"
        );
        assert!(
            outcomes.iter().all(|o| o.is_ok()),
            "no claim errors: {outcomes:?}"
        );
    }

    // ------------------------------------------------------------------
    // 4. Atomic increments with a cap and a floor.
    // ------------------------------------------------------------------

    /// Concurrent `increment_frustration` calls lose nothing (8 × 0.1 = 0.8 and
    /// the returned values are the eight partial sums), the score caps at 1.0
    /// and floors at 0.0.
    pub async fn check_atomic_increments(store: &dyn GraphStore) {
        let p = a_project("increment");
        store.create_project(&p).await.unwrap();
        let plan = a_plan(p.id, "increment plan", 1, Utc::now());
        store.create_plan(&plan).await.unwrap();
        let task = a_task(Some("counter"));
        store.create_task(plan.id, &task).await.unwrap();
        assert_eq!(store.get_frustration(task.id).await.unwrap(), 0.0);

        let mut seen: Vec<f64> =
            join_all((0..8).map(|_| store.increment_frustration(task.id, 0.1)))
                .await
                .into_iter()
                .map(|r| r.unwrap())
                .collect();
        seen.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for (i, v) in seen.iter().enumerate() {
            let expected = 0.1 * (i as f64 + 1.0);
            assert!(
                (v - expected).abs() < 1e-9,
                "returned partial sums are 0.1..=0.8 with no lost update: {seen:?}"
            );
        }
        let total = store.get_frustration(task.id).await.unwrap();
        assert!((total - 0.8).abs() < 1e-9, "8 × 0.1 = {total}");

        assert_eq!(
            store.increment_frustration(task.id, 0.5).await.unwrap(),
            1.0,
            "cap"
        );
        assert_eq!(
            store.increment_frustration(task.id, 0.1).await.unwrap(),
            1.0,
            "stays capped"
        );
        assert_eq!(store.get_frustration(task.id).await.unwrap(), 1.0);

        let after: Vec<f64> = join_all((0..12).map(|_| store.decrement_frustration(task.id, 0.1)))
            .await
            .into_iter()
            .map(|r| r.unwrap())
            .collect();
        assert!(after.iter().all(|v| (0.0..=1.0).contains(v)), "{after:?}");
        assert_eq!(store.get_frustration(task.id).await.unwrap(), 0.0, "floor");
        assert_eq!(
            store.decrement_frustration(task.id, 0.1).await.unwrap(),
            0.0,
            "stays floored"
        );

        store.delete_project(p.id, &p.name).await.ok();
    }

    // ------------------------------------------------------------------
    // 5. The "entity absent" matrix.
    // ------------------------------------------------------------------

    /// What is to hang on an item that does not exist is refused, and is not written: the caller
    /// would hold an id that names nothing.
    pub async fn check_creation_needs_its_parent(store: &dyn GraphStore) {
        use project_orchestrator::neo4j::models::{ConstraintNode, ConstraintType, StepNode};
        let ghost = Uuid::new_v4();
        let constraint = ConstraintNode::new(ConstraintType::Style, "no plan".into(), None);
        assert!(store.create_constraint(ghost, &constraint).await.is_err());
        assert!(store.get_constraint(constraint.id).await.unwrap().is_none());
        let task = a_task(Some("no plan"));
        assert!(store.create_task(ghost, &task).await.is_err());
        assert!(store.get_task(task.id).await.unwrap().is_none());
        let step = StepNode::new(0, "no task".into(), None);
        assert!(store.create_step(ghost, &step).await.is_err());
        assert!(store.get_step(step.id).await.unwrap().is_none());
    }

    /// For an id nobody created: reads say `None`, updates and deletes are a
    /// silent no-op (or `false`) where the trait returns a flag, an increment
    /// reports 0.0, and the optimistic-lock update is the one call that errs.
    pub async fn check_absent_entity_matrix(store: &dyn GraphStore) {
        let id = Uuid::new_v4();

        assert!(store.get_project(id).await.unwrap().is_none());
        store
            .update_project(id, Some("ghost".into()), None, None, None)
            .await
            .unwrap();
        store.delete_project(id, "ghost").await.unwrap();

        assert!(store.get_plan(id).await.unwrap().is_none());
        store.delete_plan(id).await.unwrap();

        assert!(store.get_task(id).await.unwrap().is_none());
        store
            .update_task(
                id,
                &UpdateTaskRequest {
                    title: Some("ghost".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(
            store.delete_task(id).await.unwrap(),
            TaskDeletion::default(),
            "deleting no task reports nothing deleted"
        );
        assert!(store.get_task_dependencies(id).await.unwrap().is_empty());
        assert_eq!(store.increment_frustration(id, 0.3).await.unwrap(), 0.0);
        assert_eq!(store.decrement_frustration(id, 0.3).await.unwrap(), 0.0);
        assert_eq!(store.get_frustration(id).await.unwrap(), 0.0);

        assert!(store.get_note(id).await.unwrap().is_none());
        assert!(store
            .update_note(id, Some("ghost".into()), None, None, None, None)
            .await
            .unwrap()
            .is_none());
        assert!(!store.delete_note(id).await.unwrap());

        assert!(store
            .get_file("conformance/absent/nowhere.rs")
            .await
            .unwrap()
            .is_none());
        store
            .delete_file("conformance/absent/nowhere.rs")
            .await
            .unwrap();

        assert!(store.get_alert(id).await.unwrap().is_none());
        store.acknowledge_alert(id, "ghost").await.unwrap();

        assert!(store.get_protocol_run(id).await.unwrap().is_none());
        let mut run = ProtocolRun::new(id, id, "start");
        assert!(
            store.update_protocol_run(&mut run).await.is_err(),
            "the CAS update of an absent run is an error, not a silent no-op"
        );
        assert!(!store.delete_protocol_run(id).await.unwrap());
        assert!(!store.delete_protocol(id).await.unwrap());
    }

    // ------------------------------------------------------------------
    // 6. Cascade of delete_project.
    // ------------------------------------------------------------------

    /// Deleting a project removes its plans, tasks and files, and ARCHIVES its
    /// notes (status `archived`, detached from the project) instead of deleting
    /// them; the project's note listing is then empty.
    pub async fn check_cascade_delete_project(store: &dyn GraphStore) {
        let p = a_project("cascade");
        store.create_project(&p).await.unwrap();
        let plan = a_plan(p.id, "cascade plan", 1, Utc::now());
        store.create_plan(&plan).await.unwrap();
        let task = a_task(Some("cascade task"));
        store.create_task(plan.id, &task).await.unwrap();
        let path = format!("conformance/{}/cascade.rs", p.id);
        store
            .upsert_file(&a_file(&path, Some(p.id), "h"))
            .await
            .unwrap();
        let note = a_note(Some(p.id), "a note of the project");
        store.create_note(&note).await.unwrap();
        assert_eq!(store.count_project_files(p.id).await.unwrap(), 1);
        assert_eq!(
            store
                .list_notes(Some(p.id), None, &NoteFilters::default())
                .await
                .unwrap()
                .1,
            1
        );

        store.delete_project(p.id, &p.name).await.unwrap();

        assert!(store.get_project(p.id).await.unwrap().is_none());
        assert!(store.get_project_by_slug(&p.slug).await.unwrap().is_none());
        assert!(
            store.get_plan(plan.id).await.unwrap().is_none(),
            "plan cascaded"
        );
        assert!(
            store.get_task(task.id).await.unwrap().is_none(),
            "task cascaded"
        );
        assert!(
            store.get_file(&path).await.unwrap().is_none(),
            "file cascaded"
        );
        assert_eq!(store.count_project_files(p.id).await.unwrap(), 0);
        let archived = store
            .get_note(note.id)
            .await
            .unwrap()
            .expect("the note is archived, not deleted");
        assert_eq!(archived.status, NoteStatus::Archived);
        assert_eq!(archived.project_id, None, "detached from the project");
        assert_eq!(
            store
                .list_notes(Some(p.id), None, &NoteFilters::default())
                .await
                .unwrap()
                .1,
            0,
            "nothing is listed under the deleted project"
        );

        assert!(store.delete_note(note.id).await.unwrap());
    }

    /// Deleting a task deletes its steps and detaches its decisions, and SAYS
    /// so: the report names the decisions it let go, and only those (issue
    /// #1189 — they used to be deleted, silently). A decision of another task,
    /// and a decision attached to no task, are left alone and not reported.
    pub async fn check_task_delete_reports_its_cascade(store: &dyn GraphStore) {
        let a_decision = |label: &str| DecisionNode {
            id: Uuid::new_v4(),
            description: format!("conformance decision {label}"),
            rationale: "r".to_string(),
            alternatives: vec![],
            chosen_option: None,
            decided_by: "conformance".to_string(),
            decided_at: Utc::now(),
            status: DecisionStatus::Accepted,
            embedding: None,
            embedding_model: None,
            scar_intensity: 0.0,
            sharing_consent: Default::default(),
        };
        let a_step = |order: u32| StepNode {
            id: Uuid::new_v4(),
            order,
            description: format!("conformance step {order}"),
            status: StepStatus::Pending,
            verification: None,
            created_at: Utc::now(),
            updated_at: None,
            completed_at: None,
            execution_context: None,
            persona: None,
        };

        let p = a_project("task-delete");
        store.create_project(&p).await.unwrap();
        let plan = a_plan(p.id, "task delete plan", 1, Utc::now());
        store.create_plan(&plan).await.unwrap();
        let doomed = a_task(Some("doomed"));
        let bystander = a_task(Some("bystander"));
        store.create_task(plan.id, &doomed).await.unwrap();
        store.create_task(plan.id, &bystander).await.unwrap();

        let (d1, d2) = (a_decision("one"), a_decision("two"));
        let (kept, loose) = (a_decision("kept"), a_decision("loose"));
        store.create_decision(doomed.id, &d1).await.unwrap();
        store.create_decision(doomed.id, &d2).await.unwrap();
        store.create_decision(bystander.id, &kept).await.unwrap();
        store.create_decision_global(&loose, None).await.unwrap();
        for order in 0..3 {
            store.create_step(doomed.id, &a_step(order)).await.unwrap();
        }
        let kept_step = a_step(0);
        store.create_step(bystander.id, &kept_step).await.unwrap();

        let report = store.delete_task(doomed.id).await.unwrap();

        assert_eq!(report.steps_deleted, 3);
        assert!(report.deleted_decision_ids.is_empty(), "{report:?}");
        let reported: HashSet<Uuid> = report.detached_decision_ids.iter().copied().collect();
        assert_eq!(report.detached_decision_ids.len(), 2, "{report:?}");
        assert_eq!(reported, HashSet::from([d1.id, d2.id]));

        // What the report says is what happened — no more, no less.
        assert!(store.get_task(doomed.id).await.unwrap().is_none());
        for stays in [d1.id, d2.id, kept.id, loose.id] {
            assert!(store.get_decision(stays).await.unwrap().is_some());
        }
        assert!(store.get_step(kept_step.id).await.unwrap().is_some());
        assert!(store.get_task_steps(doomed.id).await.unwrap().is_empty());

        // A second delete finds nothing and says so.
        assert_eq!(
            store.delete_task(doomed.id).await.unwrap(),
            TaskDeletion::default()
        );

        for d in [d1.id, d2.id, loose.id] {
            store.delete_decision(d).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// A decision outlives its task (issue #1189): deleting the task removes
    /// the link and nothing else. Read back, the decision is whole and belongs to
    /// no task.
    pub async fn check_task_delete_detaches_its_decisions(store: &dyn GraphStore) {
        let p = a_project("task-delete-detach");
        store.create_project(&p).await.unwrap();
        let plan = a_plan(p.id, "task delete detach plan", 1, Utc::now());
        store.create_plan(&plan).await.unwrap();
        let task = a_task(Some("deleted, its decision is not"));
        store.create_task(plan.id, &task).await.unwrap();
        let decision = DecisionNode {
            id: Uuid::new_v4(),
            description: "conformance decision that outlives its task".to_string(),
            rationale: "why".to_string(),
            alternatives: vec!["other".to_string()],
            chosen_option: Some("this".to_string()),
            decided_by: "conformance".to_string(),
            decided_at: Utc::now(),
            // A status the other checks do not write, to find it in a listing.
            status: DecisionStatus::Deprecated,
            embedding: None,
            embedding_model: None,
            scar_intensity: 0.0,
            sharing_consent: Default::default(),
        };
        store.create_decision(task.id, &decision).await.unwrap();
        let task_of = |items: &[project_orchestrator::neo4j::models::DecisionListItem]| {
            items
                .iter()
                .find(|i| i.decision.id == decision.id)
                .map(|i| i.task_id)
        };
        let (before, _) = store
            .list_decisions_by_status(DecisionStatus::Deprecated, None, None, 10_000, 0)
            .await
            .unwrap();
        assert_eq!(task_of(&before), Some(Some(task.id)), "linked before");
        assert!(
            in_project(store, p.id, &decision).await,
            "in project before"
        );

        let report = store.delete_task(task.id).await.unwrap();
        assert_eq!(report.detached_decision_ids, vec![decision.id]);
        assert!(report.deleted_decision_ids.is_empty(), "{report:?}");

        let read = store
            .get_decision(decision.id)
            .await
            .unwrap()
            .expect("the decision survives its task");
        assert_eq!(read.description, decision.description);
        assert_eq!(read.rationale, decision.rationale);
        assert_eq!(read.chosen_option, decision.chosen_option);
        let (after, _) = store
            .list_decisions_by_status(DecisionStatus::Deprecated, None, None, 10_000, 0)
            .await
            .unwrap();
        assert_eq!(task_of(&after), Some(None), "it belongs to no task");
        assert!(
            in_project(store, p.id, &decision).await,
            "it is still found by its project, not only by id"
        );

        store.delete_decision(decision.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// What the decision of a deleted task AFFECTS is still there.
    pub async fn check_task_delete_keeps_what_its_decisions_affect(store: &dyn GraphStore) {
        let (p, plan) = task_fixture(store, "task-delete-affects").await;
        let task = a_task(Some("deleted, its decision is not"));
        store.create_task(plan.id, &task).await.unwrap();
        let decision = a_decision_with("conformance decision that still affects");
        store.create_decision(task.id, &decision).await.unwrap();
        store
            .add_decision_affects(decision.id, "project", &p.id.to_string(), Some("scope"))
            .await
            .unwrap();

        store.delete_task(task.id).await.unwrap();

        let affects = store.list_decision_affects(decision.id).await.unwrap();
        assert_eq!(affects.len(), 1, "{affects:?}");
        assert_eq!(affects[0].entity_id, p.id.to_string());
        store.delete_decision(decision.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// The decision as a project-scoped read finds it (the project's list, not
    /// the global one nor a lookup by id).
    async fn in_project(store: &dyn GraphStore, project: Uuid, d: &DecisionNode) -> bool {
        let (items, _) = store
            .list_decisions_by_status(d.status.clone(), Some(project), None, 10_000, 0)
            .await
            .unwrap();
        items.iter().any(|i| i.decision.id == d.id)
    }

    fn a_decision_with(description: &str) -> DecisionNode {
        DecisionNode {
            id: Uuid::new_v4(),
            description: description.to_string(),
            rationale: "why".to_string(),
            alternatives: vec![],
            chosen_option: Some("this".to_string()),
            decided_by: "conformance".to_string(),
            decided_at: Utc::now(),
            status: DecisionStatus::Deprecated,
            embedding: None,
            embedding_model: None,
            scar_intensity: 0.0,
            sharing_consent: Default::default(),
        }
    }

    /// Deleting a PLAN detaches its tasks' decisions like deleting a task
    /// does (issue #1189): they survive, task-less, in the project, with
    /// their AFFECTS.
    pub async fn check_plan_delete_detaches_its_decisions(store: &dyn GraphStore) {
        let p = a_project("plan-delete-detach");
        store.create_project(&p).await.unwrap();
        let plan = a_plan(p.id, "plan delete detach plan", 1, Utc::now());
        store.create_plan(&plan).await.unwrap();
        let task = a_task(Some("goes with its plan"));
        store.create_task(plan.id, &task).await.unwrap();
        let d = a_decision_with("conformance decision that outlives its plan");
        store.create_decision(task.id, &d).await.unwrap();

        store.delete_plan(plan.id).await.unwrap();

        assert!(store.get_task(task.id).await.unwrap().is_none());
        assert!(
            store.get_decision(d.id).await.unwrap().is_some(),
            "the decision survives its plan"
        );
        let (items, _) = store
            .list_decisions_by_status(d.status, Some(p.id), None, 10_000, 0)
            .await
            .unwrap();
        let item = items
            .iter()
            .find(|i| i.decision.id == d.id)
            .expect("found by its project");
        assert_eq!(item.task_id, None, "it belongs to no task");

        store.delete_decision(d.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// Deleting a plan takes its tasks, their steps and its constraints, and nothing else: what
    /// they were linked to stays, without them.
    pub async fn check_plan_delete_takes_what_it_holds(store: &dyn GraphStore) {
        let (p, plan) = task_fixture(store, "plan-delete").await;
        let other = a_plan(p.id, "the other plan", 0, at(1));
        store.create_plan(&other).await.unwrap();
        let [one, two, elsewhere] = ["one", "two", "elsewhere"].map(|t| a_task(Some(t)));
        for (plan, task) in [(&plan, &one), (&plan, &two), (&other, &elsewhere)] {
            store.create_task(plan.id, task).await.unwrap();
        }
        for task in [&two, &elsewhere] {
            store.add_task_dependency(task.id, one.id).await.unwrap();
        }
        let (step, kept_step) = (a_step(0, "goes", None), a_step(0, "stays", None));
        store.create_step(one.id, &step).await.unwrap();
        store.create_step(elsewhere.id, &kept_step).await.unwrap();
        let constraint = |description: &str| ConstraintNode {
            id: Uuid::new_v4(),
            constraint_type: ConstraintType::Style,
            description: description.to_string(),
            enforced_by: None,
        };
        let (goes, stays) = (constraint("goes"), constraint("stays"));
        store.create_constraint(plan.id, &goes).await.unwrap();
        store.create_constraint(other.id, &stays).await.unwrap();
        let commit = a_commit("of both plans");
        store.create_commit(&commit).await.unwrap();
        for task in [&one, &elsewhere] {
            store
                .link_commit_to_task(&commit.hash, task.id)
                .await
                .unwrap();
        }
        store
            .link_commit_to_plan(&commit.hash, plan.id)
            .await
            .unwrap();
        let release = a_release(p.id, "1.0.0", 0);
        store.create_release(&release).await.unwrap();
        for task in [&one, &elsewhere] {
            store
                .add_task_to_release(release.id, task.id)
                .await
                .unwrap();
        }
        let run = RunnerState::new(Uuid::new_v4(), plan.id, 2, TriggerSource::Manual);
        store.create_plan_run(&run).await.unwrap();
        let marked = store.mark_third_party_write(PlanContent::Plan(plan.id));
        assert_eq!(marked.await.unwrap(), Some(plan.id));

        // The second time finds nothing to delete, and says nothing.
        for _ in 0..2 {
            store.delete_plan(plan.id).await.unwrap();
        }

        assert!(store.get_plan(plan.id).await.unwrap().is_none());
        for task in [&one, &two] {
            assert!(store.get_task(task.id).await.unwrap().is_none());
        }
        assert!(store.get_step(step.id).await.unwrap().is_none());
        assert!(store.get_constraint(goes.id).await.unwrap().is_none());
        assert!(store.get_plan_commits(plan.id).await.unwrap().is_empty());
        let mark = store.plan_third_party_written_at(plan.id).await.unwrap();
        assert_eq!(mark, None, "the mark goes with the plan");

        let left = store.get_plan_tasks(other.id).await.unwrap();
        assert_eq!(ids(&left, |t| t.id), [elsewhere.id]);
        assert!(store.get_step(kept_step.id).await.unwrap().is_some());
        assert!(store.get_constraint(stays.id).await.unwrap().is_some());
        let waits_for = store.get_task_blockers(elsewhere.id).await.unwrap();
        assert!(waits_for.is_empty(), "the task it depended on is gone");
        let included = store.get_release_tasks(release.id).await.unwrap();
        assert_eq!(ids(&included, |t| t.id), [elsewhere.id]);
        let commits = store.get_task_commits(elsewhere.id).await.unwrap();
        assert_eq!(commits.len(), 1, "the commit stays, linked to the other");
        assert!(store.get_plan_run(run.run_id).await.unwrap().is_some());

        store.delete_plan(other.id).await.unwrap();
        store.delete_commit(&commit.hash).await.unwrap();
        store.delete_release(release.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// The timeline has ONE entry per decision, the latest first, whatever hangs on it:
    /// a chain, two decisions superseded at once, two that supersede the same one, a
    /// supersession said twice. The dates bound it, both ends included.
    pub async fn check_decision_timeline_has_one_entry_per_decision(store: &dyn GraphStore) {
        let p = a_project("timeline");
        store.create_project(&p).await.unwrap();
        let plan = a_plan(p.id, "timeline plan", 1, Utc::now());
        store.create_plan(&plan).await.unwrap();
        let task = a_task(Some("two of them"));
        store.create_task(plan.id, &task).await.unwrap();
        // A day of its own, in a past no other scenario writes in.
        let days = (Uuid::new_v4().as_u128() % 10_000) as i64;
        let start = DateTime::<Utc>::UNIX_EPOCH + chrono::Duration::days(days);
        let at = |hour: i64| start + chrono::Duration::hours(hour);
        let decided = |name: &str, hour: i64| DecisionNode {
            decided_at: at(hour),
            ..a_decision_with(name)
        };
        let [first, second, other, both, late] = [
            decided("first", 0),
            decided("second", 1),
            decided("other", 2),
            decided("both", 3),
            decided("late", 4),
        ];
        for d in [&first, &second] {
            store.create_decision(task.id, d).await.unwrap();
        }
        for d in [&other, &both, &late] {
            store.create_decision_global(d, Some(p.id)).await.unwrap();
        }
        for (new, old) in [
            (&second, &first),
            (&both, &second),
            (&both, &other),
            (&both, &other),
            (&late, &first),
        ] {
            store.supersede_decision(new.id, old.id).await.unwrap();
        }
        let seen = |task_id: Option<Uuid>, from: String, to: String| async move {
            store
                .get_decision_timeline(task_id, Some(&from), Some(&to))
                .await
                .unwrap()
                .into_iter()
                .map(|e| (e.decision.id, e.supersedes_chain, e.superseded_by))
                .collect::<Vec<_>>()
        };
        let row = |d: &DecisionNode, chain: &[&DecisionNode], by: Option<&DecisionNode>| {
            let chain: Vec<Uuid> = chain.iter().map(|c| c.id).collect();
            (d.id, chain, by.map(|b| b.id))
        };
        let rows = [
            row(&late, &[&first], None),
            row(&both, &[&other, &second, &first], None),
            row(&other, &[], Some(&both)),
            row(&second, &[&first], Some(&both)),
            row(&first, &[], Some(&late)),
        ];
        let (from, to) = (at(0).to_rfc3339(), at(4).to_rfc3339());
        assert_eq!(seen(None, from, to).await, rows);
        let (from, to) = (at(2).to_rfc3339(), at(3).to_rfc3339());
        assert_eq!(seen(None, from, to).await, rows[1..3]);
        // A date alone is its midnight.
        let day = |d: i64| at(24 * d).format("%Y-%m-%d").to_string();
        assert_eq!(seen(Some(task.id), day(0), day(1)).await, rows[3..]);
        assert!(
            store
                .get_decision_timeline(None, Some("last week"), None)
                .await
                .is_err(),
            "a date that is not one is refused"
        );

        // A deleted decision is in no chain, and supersedes nothing.
        store.delete_decision(both.id).await.unwrap();
        let (from, to) = (at(0).to_rfc3339(), at(4).to_rfc3339());
        assert_eq!(
            seen(None, from, to).await,
            [
                row(&late, &[&first], None),
                row(&other, &[], None),
                row(&second, &[&first], None),
                row(&first, &[], Some(&late)),
            ]
        );
        store.delete_decision(first.id).await.unwrap();
        let (from, to) = (at(1).to_rfc3339(), at(4).to_rfc3339());
        assert_eq!(
            seen(None, from, to).await,
            [&late, &other, &second].map(|d| row(d, &[], None))
        );

        for d in [first, second, other, both, late] {
            store.delete_decision(d.id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// The prompt `task enrich` caches on a task is cleared by writing an
    /// empty string: it reads back as "no cache" (what `PlanManager` relies on
    /// to drop a stale prompt, issue #1189), and the other enrichment fields
    /// are left alone.
    pub async fn check_empty_prompt_cache_reads_as_none(store: &dyn GraphStore) {
        let p = a_project("prompt-cache");
        store.create_project(&p).await.unwrap();
        let plan = a_plan(p.id, "prompt cache plan", 1, Utc::now());
        store.create_plan(&plan).await.unwrap();
        let task = a_task(Some("cached"));
        store.create_task(plan.id, &task).await.unwrap();

        store
            .update_task_enrichment(task.id, Some("{\"ctx\":1}"), None, Some("CACHED PROMPT"))
            .await
            .unwrap();
        let cached = store.get_task(task.id).await.unwrap().unwrap();
        assert_eq!(cached.prompt_cache.as_deref(), Some("CACHED PROMPT"));

        store
            .update_task_enrichment(task.id, None, None, Some(""))
            .await
            .unwrap();
        let cleared = store.get_task(task.id).await.unwrap().unwrap();
        assert_eq!(cleared.prompt_cache, None, "an empty cache is no cache");
        assert_eq!(
            cleared.execution_context.as_deref(),
            Some("{\"ctx\":1}"),
            "the other enrichment fields are untouched"
        );

        store.delete_project(p.id, &p.name).await.ok();
    }

    /// The project filter of `find_project_files_by_path_suffix` comes before the
    /// limit: files of seven other projects with the same suffix, sorting first,
    /// do not hide the wanted project's own (issue #1189), and another project
    /// does not see them.
    pub async fn check_project_scoped_suffix_lookup_filters_before_limit(store: &dyn GraphStore) {
        let tag = Uuid::new_v4();
        let suffix = format!("/{tag}/src/lib.rs");
        let wanted = a_project("suffix-wanted");
        store.create_project(&wanted).await.unwrap();
        let mut projects = vec![wanted.clone()];
        for i in 0..7 {
            let other = a_project(&format!("suffix-other{i}"));
            store.create_project(&other).await.unwrap();
            store
                .upsert_file(&a_file(
                    &format!("conformance/a{i}{suffix}"),
                    Some(other.id),
                    "h",
                ))
                .await
                .unwrap();
            projects.push(other);
        }
        let wanted_path = format!("conformance/z-wanted{suffix}");
        store
            .upsert_file(&a_file(&wanted_path, Some(wanted.id), "h"))
            .await
            .unwrap();

        let found = store
            .find_project_files_by_path_suffix(wanted.id, &suffix, 2)
            .await
            .unwrap();
        assert_eq!(
            found,
            vec![wanted_path.clone()],
            "filtered before the limit"
        );

        let seen_by_another = store
            .find_project_files_by_path_suffix(projects[1].id, &suffix, 2)
            .await
            .unwrap();
        assert_eq!(seen_by_another, vec![format!("conformance/a0{suffix}")]);

        // Membership is the `CONTAINS` relation: the wanted project contains its
        // file, another project does not.
        assert!(store
            .project_contains_file(wanted.id, &wanted_path)
            .await
            .unwrap());
        assert!(!store
            .project_contains_file(projects[1].id, &wanted_path)
            .await
            .unwrap());

        for p in &projects {
            for path in store.get_project_file_paths(p.id).await.unwrap() {
                store.delete_file(&path).await.unwrap();
            }
        }
        for p in &projects {
            store.delete_project(p.id, &p.name).await.unwrap();
        }
    }

    /// Membership is the CONTAINS relation, not the project property, and the
    /// suffix lookup over all projects is ordered by path before its limit (so the
    /// answer is the same on every store). Issue #1189, review of 890609e6.
    pub async fn check_membership_is_the_contains_edge_and_the_suffix_order_is_by_path(
        store: &dyn GraphStore,
    ) {
        let tag = Uuid::new_v4();
        let suffix = format!("/{tag}/src/lib.rs");
        let a = a_project("member-a");
        let b = a_project("member-b");
        store.create_project(&a).await.unwrap();
        store.create_project(&b).await.unwrap();
        let z_path = format!("conformance/z-{tag}{suffix}");
        let a_path = format!("conformance/a-{tag}{suffix}");
        store
            .upsert_file(&a_file(&z_path, Some(a.id), "h"))
            .await
            .unwrap();
        store
            .upsert_file(&a_file(&a_path, Some(b.id), "h"))
            .await
            .unwrap();

        // Each file is contained by the project it was written with, and by no other.
        assert!(store.project_contains_file(a.id, &z_path).await.unwrap());
        assert!(!store.project_contains_file(b.id, &z_path).await.unwrap());
        assert!(store.project_contains_file(b.id, &a_path).await.unwrap());
        assert!(!store.project_contains_file(a.id, &a_path).await.unwrap());

        // Over all projects, the first page is the first paths in path order, not
        // whichever the store happens to return first.
        let first = store.find_files_by_path_suffix(&suffix, 1).await.unwrap();
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].0, a_path, "ordered by path before the limit");

        store.delete_file(&z_path).await.unwrap();
        store.delete_file(&a_path).await.unwrap();
        store.delete_project(a.id, &a.name).await.unwrap();
        store.delete_project(b.id, &b.name).await.unwrap();
    }

    // ------------------------------------------------------------------
    // 7. Sorting of a filtered list.
    // ------------------------------------------------------------------

    /// `list_plans_filtered`: the default order is `created_at DESC`, an unknown
    /// `sort_by` falls back to it, `priority`/`title` sort both ways, and paging
    /// one by one across a tie yields every row exactly once.
    pub async fn check_sorting(store: &dyn GraphStore) {
        let p = a_project("sorting");
        store.create_project(&p).await.unwrap();
        let a = a_plan(p.id, "b", 1, at(0));
        let b = a_plan(p.id, "a", 3, at(1));
        let c = a_plan(p.id, "c", 2, at(2));
        let d = a_plan(p.id, "d", 3, at(3));
        for plan in [&a, &b, &c, &d] {
            store.create_plan(plan).await.unwrap();
        }
        let list = |sort_by: Option<&'static str>,
                    order: &'static str,
                    limit: usize,
                    offset: usize| async move {
            let (plans, total) = store
                .list_plans_filtered(
                    Some(p.id),
                    None,
                    None,
                    None,
                    None,
                    None,
                    limit,
                    offset,
                    sort_by,
                    order,
                )
                .await
                .unwrap();
            assert_eq!(total, 4, "the total ignores sorting and paging");
            ids(&plans, |x| x.id)
        };

        assert_eq!(
            list(None, "desc", 10, 0).await,
            vec![d.id, c.id, b.id, a.id],
            "default: created_at DESC"
        );
        assert_eq!(
            list(None, "asc", 10, 0).await,
            vec![a.id, b.id, c.id, d.id],
            "created_at ASC"
        );
        assert_eq!(
            list(Some("no_such_field"), "desc", 10, 0).await,
            vec![d.id, c.id, b.id, a.id],
            "unknown sort_by: default order"
        );
        assert_eq!(
            list(Some("title"), "asc", 10, 0).await,
            vec![b.id, a.id, c.id, d.id]
        );
        assert_eq!(
            list(Some("title"), "desc", 10, 0).await,
            vec![d.id, c.id, a.id, b.id]
        );

        let asc = list(Some("priority"), "asc", 10, 0).await;
        assert_eq!(&asc[..2], &[a.id, c.id], "priority ASC: 1, 2, then the tie");
        assert_eq!(
            asc[2..].iter().copied().collect::<HashSet<_>>(),
            HashSet::from([b.id, d.id])
        );
        let desc = list(Some("priority"), "desc", 10, 0).await;
        assert_eq!(
            desc[..2].iter().copied().collect::<HashSet<_>>(),
            HashSet::from([b.id, d.id])
        );
        assert_eq!(
            &desc[2..],
            &[c.id, a.id],
            "priority DESC: the tie, then 2, 1"
        );

        store.delete_project(p.id, &p.name).await.ok();
    }

    /// The tie-break: sorted by `priority` with two plans at the same priority,
    /// paging one row at a time yields every plan exactly once. That needs a
    /// deterministic secondary key (the id); without one, SKIP/LIMIT across the tie can
    /// repeat a row and skip another.
    pub async fn check_sorting_tie_break_paging(store: &dyn GraphStore) {
        let p = a_project("tie-break");
        store.create_project(&p).await.unwrap();
        let plans = [
            a_plan(p.id, "b", 1, at(0)),
            a_plan(p.id, "a", 3, at(1)),
            a_plan(p.id, "c", 2, at(2)),
            a_plan(p.id, "d", 3, at(3)),
        ];
        for plan in &plans {
            store.create_plan(plan).await.unwrap();
        }
        let mut paged = Vec::new();
        for offset in 0..plans.len() {
            let (page, total) = store
                .list_plans_filtered(
                    Some(p.id),
                    None,
                    None,
                    None,
                    None,
                    None,
                    1,
                    offset,
                    Some("priority"),
                    "asc",
                )
                .await
                .unwrap();
            assert_eq!(total, plans.len());
            paged.extend(ids(&page, |x| x.id));
        }
        store.delete_project(p.id, &p.name).await.ok();

        assert_eq!(paged.len(), plans.len());
        assert_eq!(
            paged.iter().copied().collect::<HashSet<_>>(),
            id_set(&plans, |x| x.id),
            "paging one by one across the tie sees every plan once: {paged:?}"
        );
    }

    // ------------------------------------------------------------------
    // 8. Pagination.
    // ------------------------------------------------------------------

    /// `list_notes`: the total never depends on `limit`/`offset`, consecutive pages
    /// partition the set in the default `created_at DESC` order, an offset past
    /// the end (or a zero limit) is an empty page with the same total.
    pub async fn check_pagination(store: &dyn GraphStore) {
        let p = a_project("pagination");
        store.create_project(&p).await.unwrap();
        let mut notes = Vec::new();
        for i in 0..5 {
            let mut n = a_note(Some(p.id), &format!("page note {i}"));
            n.created_at = at(i);
            store.create_note(&n).await.unwrap();
            notes.push(n);
        }
        let newest_first: Vec<Uuid> = notes.iter().rev().map(|n| n.id).collect();
        let page = |limit: i64, offset: i64| async move {
            let filters = NoteFilters {
                limit: Some(limit),
                offset: Some(offset),
                ..Default::default()
            };
            let (page, total) = store.list_notes(Some(p.id), None, &filters).await.unwrap();
            assert_eq!(
                total, 5,
                "the total is independent of limit {limit} / offset {offset}"
            );
            ids(&page, |n| n.id)
        };

        assert_eq!(page(100, 0).await, newest_first);
        assert_eq!(page(2, 0).await, newest_first[0..2]);
        assert_eq!(page(2, 2).await, newest_first[2..4]);
        assert_eq!(
            page(2, 4).await,
            newest_first[4..5],
            "the last page is short"
        );
        assert!(page(2, 5).await.is_empty(), "offset at the end");
        assert!(page(2, 50).await.is_empty(), "offset past the end");
        assert!(page(0, 0).await.is_empty(), "a zero limit is an empty page");

        for n in &notes {
            assert!(store.delete_note(n.id).await.unwrap());
        }
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    // ------------------------------------------------------------------
    // 9. Note filters.
    // ------------------------------------------------------------------

    /// `list_notes` filters: the content search ignores case (Unicode included)
    /// and a blank search is no filter; tags are exact and combine with AND; the
    /// staleness bounds are inclusive; filters combine.
    pub async fn check_note_filters(store: &dyn GraphStore) {
        let p = a_project("filters");
        store.create_project(&p).await.unwrap();
        let mut n1 = a_note(Some(p.id), "Déjà vu in the PARSER");
        n1.tags = vec!["rust".into(), "parser".into()];
        n1.staleness_score = 0.2;
        let mut n2 = a_note(Some(p.id), "nothing to see");
        n2.tags = vec!["rust".into()];
        n2.staleness_score = 0.5;
        let mut n3 = a_note(Some(p.id), "déjà vu again");
        n3.tags = vec!["parser".into(), "go".into()];
        n3.staleness_score = 0.8;
        let mut n4 = a_note(Some(p.id), "Unicode: naïve café");
        n4.staleness_score = 1.0;
        for n in [&n1, &n2, &n3, &n4] {
            store.create_note(n).await.unwrap();
        }
        let found = |filters: NoteFilters| async move {
            let (page, total) = store.list_notes(Some(p.id), None, &filters).await.unwrap();
            assert_eq!(page.len(), total, "no paging here");
            id_set(&page, |n| n.id)
        };
        let search = |s: &str| NoteFilters {
            search: Some(s.to_string()),
            ..Default::default()
        };
        let tags = |t: &[&str]| NoteFilters {
            tags: Some(t.iter().map(|s| s.to_string()).collect()),
            ..Default::default()
        };
        let staleness = |min: Option<f64>, max: Option<f64>| NoteFilters {
            min_staleness: min,
            max_staleness: max,
            ..Default::default()
        };

        assert_eq!(
            found(search("parser")).await,
            HashSet::from([n1.id]),
            "case-insensitive on the content"
        );
        assert_eq!(
            found(search("DÉJÀ")).await,
            HashSet::from([n1.id, n3.id]),
            "case-insensitive beyond ASCII"
        );
        assert_eq!(found(search("naïve")).await, HashSet::from([n4.id]));
        assert_eq!(
            found(search("   ")).await,
            HashSet::from([n1.id, n2.id, n3.id, n4.id]),
            "a blank search is no filter"
        );
        assert_eq!(found(search("absent")).await, HashSet::new());

        assert_eq!(found(tags(&["rust"])).await, HashSet::from([n1.id, n2.id]));
        assert_eq!(
            found(tags(&["rust", "parser"])).await,
            HashSet::from([n1.id]),
            "tags combine with AND"
        );
        assert_eq!(
            found(tags(&["Rust"])).await,
            HashSet::new(),
            "tags are exact"
        );
        assert_eq!(
            found(tags(&[])).await,
            HashSet::from([n1.id, n2.id, n3.id, n4.id]),
            "no tag is no filter"
        );

        assert_eq!(
            found(staleness(Some(0.5), None)).await,
            HashSet::from([n2.id, n3.id, n4.id]),
            "min is inclusive"
        );
        assert_eq!(
            found(staleness(None, Some(0.5))).await,
            HashSet::from([n1.id, n2.id]),
            "max is inclusive"
        );
        assert_eq!(
            found(staleness(Some(0.5), Some(0.8))).await,
            HashSet::from([n2.id, n3.id])
        );

        let combined = NoteFilters {
            tags: Some(vec!["parser".into()]),
            search: Some("déjà".into()),
            max_staleness: Some(0.5),
            ..Default::default()
        };
        assert_eq!(
            found(combined).await,
            HashSet::from([n1.id]),
            "filters combine"
        );

        for n in [&n1, &n2, &n3, &n4] {
            assert!(store.delete_note(n.id).await.unwrap());
        }
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    // ------------------------------------------------------------------
    // 10. NULL versus the empty string, and timestamps, through a roundtrip.
    // ------------------------------------------------------------------

    /// What the reference store gives back for an absent value against an empty
    /// one: a project's `description` reads `Some("")` for both; a task's `title`
    /// reads `None` for both; a task's `assigned_to` reads `None` when never set
    /// and `Some("")` once set to `""`; a note's `last_confirmed_at` defaults to
    /// `created_at` and its `last_confirmed_by` to `""`. Timestamps roundtrip to
    /// the nanosecond, whether stored as a datetime or as text.
    pub async fn check_null_vs_empty_and_timestamp_roundtrip(store: &dyn GraphStore) {
        let created =
            Utc.with_ymd_and_hms(2026, 1, 2, 3, 4, 5).unwrap() + Duration::nanoseconds(678_901_234);

        let mut p = a_project("null");
        p.created_at = created;
        store.create_project(&p).await.unwrap();
        let read = store.get_project(p.id).await.unwrap().unwrap();
        assert_eq!(
            read.created_at, created,
            "project.created_at roundtrips exactly"
        );
        assert_eq!(
            read.description,
            Some(String::new()),
            "an absent description reads as empty"
        );
        store
            .update_project(p.id, None, Some(Some("described".into())), None, None)
            .await
            .unwrap();
        assert_eq!(
            store
                .get_project(p.id)
                .await
                .unwrap()
                .unwrap()
                .description
                .as_deref(),
            Some("described")
        );
        store
            .update_project(p.id, None, Some(None), None, None)
            .await
            .unwrap();
        assert_eq!(
            store.get_project(p.id).await.unwrap().unwrap().description,
            Some(String::new()),
            "clearing the description reads as empty again"
        );
        let mut empty = a_project("empty");
        empty.description = Some(String::new());
        store.create_project(&empty).await.unwrap();
        assert_eq!(
            store
                .get_project(empty.id)
                .await
                .unwrap()
                .unwrap()
                .description,
            Some(String::new())
        );

        let plan = a_plan(p.id, "null plan", 1, created);
        store.create_plan(&plan).await.unwrap();
        assert_eq!(
            store.get_plan(plan.id).await.unwrap().unwrap().created_at,
            created
        );
        let mut untitled = a_task(None);
        untitled.created_at = created;
        let blank = a_task(Some(""));
        let titled = a_task(Some("titled"));
        for t in [&untitled, &blank, &titled] {
            store.create_task(plan.id, t).await.unwrap();
        }
        let read = store.get_task(untitled.id).await.unwrap().unwrap();
        assert_eq!(
            read.created_at, created,
            "task.created_at roundtrips exactly"
        );
        assert_eq!(read.title, None);
        assert_eq!(read.assigned_to, None, "never set: absent");
        assert_eq!(
            store.get_task(blank.id).await.unwrap().unwrap().title,
            None,
            "an empty title reads as absent"
        );
        assert_eq!(
            store
                .get_task(titled.id)
                .await
                .unwrap()
                .unwrap()
                .title
                .as_deref(),
            Some("titled")
        );
        store
            .update_task(
                titled.id,
                &UpdateTaskRequest {
                    title: Some(String::new()),
                    assigned_to: Some(String::new()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let read = store.get_task(titled.id).await.unwrap().unwrap();
        assert_eq!(read.title, None, "a title cleared to \"\" reads as absent");
        assert_eq!(
            read.assigned_to,
            Some(String::new()),
            "an assignee set to \"\" reads as empty"
        );

        let mut note = a_note(Some(p.id), "timestamps");
        note.created_at = created;
        note.last_confirmed_at = None;
        note.last_confirmed_by = None;
        store.create_note(&note).await.unwrap();
        let read = store.get_note(note.id).await.unwrap().unwrap();
        assert_eq!(
            read.created_at, created,
            "note.created_at roundtrips exactly"
        );
        assert_eq!(
            read.last_confirmed_at,
            Some(created),
            "an absent confirmation defaults to the creation"
        );
        assert_eq!(
            read.last_confirmed_by,
            Some(String::new()),
            "an absent confirmer reads as empty"
        );

        let proto = Protocol::new(Some(p.id), "null protocol", Uuid::new_v4());
        store.upsert_protocol(&proto).await.unwrap();
        let run = a_run(&proto, None, created);
        store.create_protocol_run(&run).await.unwrap();
        let read = store.get_protocol_run(run.id).await.unwrap().unwrap();
        assert_eq!(
            read.started_at, created,
            "run.started_at (stored as text) roundtrips exactly"
        );
        assert_eq!(read.completed_at, None);
        assert_eq!(read.error, None);
        assert_eq!(read.parent_run_id, None);

        assert!(store.delete_protocol(proto.id).await.unwrap());
        assert!(store.delete_note(note.id).await.unwrap());
        store.delete_project(p.id, &p.name).await.ok();
        store.delete_project(empty.id, &empty.name).await.ok();
    }

    // ------------------------------------------------------------------
    // 11. One traversal on a small fixed graph.
    // ------------------------------------------------------------------

    /// `get_run_tree` on root → {a, b} with a → a1 → a2 → a3 → a4 → a5: the root
    /// first, then descendants by depth then `started_at`, at most five levels
    /// deep (a5 is left out from the root, included from a); an unknown root is
    /// an empty tree; the direct children are listed and counted.
    pub async fn check_traversal_run_tree(store: &dyn GraphStore) {
        let p = a_project("traversal");
        store.create_project(&p).await.unwrap();
        let proto = Protocol::new(Some(p.id), "traversal protocol", Uuid::new_v4());
        store.upsert_protocol(&proto).await.unwrap();

        let root = a_run(&proto, None, at(0));
        let a = a_run(&proto, Some(&root), at(1));
        let b = a_run(&proto, Some(&root), at(2));
        let a1 = a_run(&proto, Some(&a), at(3));
        let a2 = a_run(&proto, Some(&a1), at(4));
        let a3 = a_run(&proto, Some(&a2), at(5));
        let a4 = a_run(&proto, Some(&a3), at(6));
        let a5 = a_run(&proto, Some(&a4), at(7));
        let all = [&root, &a, &b, &a1, &a2, &a3, &a4, &a5];
        for r in all {
            store.create_protocol_run(r).await.unwrap();
        }
        assert_eq!(a5.depth, 6);

        let tree = store.get_run_tree(root.id).await.unwrap();
        assert_eq!(
            ids(&tree, |r| r.id),
            vec![root.id, a.id, b.id, a1.id, a2.id, a3.id, a4.id],
            "root, then by depth and started_at, five levels deep"
        );
        let from_a = store.get_run_tree(a.id).await.unwrap();
        assert_eq!(
            ids(&from_a, |r| r.id),
            vec![a.id, a1.id, a2.id, a3.id, a4.id, a5.id]
        );
        assert!(store.get_run_tree(Uuid::new_v4()).await.unwrap().is_empty());
        let leaf = store.get_run_tree(a5.id).await.unwrap();
        assert_eq!(ids(&leaf, |r| r.id), vec![a5.id], "a leaf is its own tree");

        let children = store.list_child_runs(root.id).await.unwrap();
        assert_eq!(ids(&children, |r| r.id), vec![a.id, b.id]);
        assert_eq!(store.count_child_runs(root.id).await.unwrap(), 2);
        assert_eq!(store.count_child_runs(a4.id).await.unwrap(), 1);
        assert_eq!(store.count_child_runs(b.id).await.unwrap(), 0);

        assert!(store.delete_protocol(proto.id).await.unwrap());
        for r in all {
            store.delete_protocol_run(r.id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    // ------------------------------------------------------------------
    // 12. One vector ranking under a project filter.
    // ------------------------------------------------------------------

    /// Three notes of project A at cosine 1.0, 0.9 and 0.2 from the query, an
    /// identical note in project B and an archived identical note in A:
    /// `vector_search_notes(.., Some(A), ..)` ranks A's three by score, excludes
    /// B's and the archived one, honours `limit`, and `min_similarity` applies to
    /// the score the store returns — Neo4j's cosine index scores `(1 + cos) / 2`,
    /// so the exact match scores 1.0 and cosine 0.2 scores 0.6, above 0.5.
    ///
    /// The query direction is drawn at random for each run: notes of other
    /// runs or suites in a shared database are then near-orthogonal to it
    /// (score ~0.5, below every note here) and cannot enter the ranking.
    pub async fn check_vector_ranking_with_project_filter(store: &dyn GraphStore) {
        let (query, _) = random_orthonormal_pair(Uuid::new_v4().as_u128() as u64);
        let (_, u) = random_orthonormal_pair(Uuid::new_v4().as_u128() as u64 ^ 0x9e37);
        let u = orthogonalise(&u, &query);
        let mix = |cos: f32| mix(&query, &u, cos);

        let a = a_project("vector-a");
        let b = a_project("vector-b");
        store.create_project(&a).await.unwrap();
        store.create_project(&b).await.unwrap();
        let exact = a_note(Some(a.id), "exact match");
        let close = a_note(Some(a.id), "cosine 0.9");
        let far = a_note(Some(a.id), "cosine 0.2");
        let other = a_note(Some(b.id), "exact match of another project");
        let archived = a_note(Some(a.id), "exact match, archived");
        let notes = [&exact, &close, &far, &other, &archived];
        for n in notes {
            store.create_note(n).await.unwrap();
        }
        store
            .update_note(
                archived.id,
                None,
                None,
                Some(NoteStatus::Archived),
                None,
                None,
            )
            .await
            .unwrap()
            .expect("archived");
        for (n, v) in [
            (&exact, query.clone()),
            (&close, mix(0.9)),
            (&far, mix(0.2)),
            (&other, query.clone()),
            (&archived, query.clone()),
        ] {
            store
                .set_note_embedding(n.id, &v, "conformance")
                .await
                .unwrap();
        }
        let stored_len = store
            .get_note_embedding(close.id)
            .await
            .unwrap()
            .map(|e| e.len());

        // Every query first, the cleanup second, the assertions last: a failed
        // assertion must not leave notes behind in a shared database.
        let query = &query;
        let search = |limit: usize, project: Uuid, min: Option<f64>| async move {
            store
                .vector_search_notes(query, limit, Some(project), None, min)
                .await
                .unwrap()
        };
        let ranked = search(10, a.id, None).await;
        let top2 = search(2, a.id, None).await;
        let above_half = search(10, a.id, Some(0.5)).await;
        let above_nine = search(10, a.id, Some(0.9)).await;
        let of_b = search(10, b.id, None).await;

        for n in notes {
            assert!(store.delete_note(n.id).await.unwrap());
        }
        store.delete_project(a.id, &a.name).await.unwrap();
        store.delete_project(b.id, &b.name).await.unwrap();

        assert_eq!(stored_len, Some(DIM));
        assert_eq!(
            ids(&ranked, |(n, _)| n.id),
            vec![exact.id, close.id, far.id],
            "A's active notes by descending score, nothing else: {:?}",
            ranked
                .iter()
                .map(|(n, s)| (n.content.clone(), *s))
                .collect::<Vec<_>>()
        );
        let scores: Vec<f64> = ranked.iter().map(|(_, s)| *s).collect();
        assert!(
            scores.windows(2).all(|w| w[0] > w[1]),
            "strictly descending: {scores:?}"
        );
        // Neo4j's index computes in float32 and lands within 1e-2 of the formula
        // (measured 2026-10-20: [1.0, 0.949, 0.608] for cosines 1.0, 0.9, 0.2).
        assert!(
            (scores[0] - 1.0).abs() < 1e-2,
            "the exact match scores 1.0: {scores:?}"
        );
        assert!(
            (scores[1] - 0.95).abs() < 1e-2,
            "cosine 0.9 scores (1 + 0.9) / 2: {scores:?}"
        );
        assert!(
            (scores[2] - 0.6).abs() < 1e-2,
            "cosine 0.2 scores (1 + 0.2) / 2: {scores:?}"
        );
        assert_eq!(ids(&top2, |(n, _)| n.id), vec![exact.id, close.id], "limit");
        assert_eq!(
            ids(&above_half, |(n, _)| n.id),
            vec![exact.id, close.id, far.id],
            "min_similarity 0.5 keeps the score 0.6"
        );
        assert_eq!(
            ids(&above_nine, |(n, _)| n.id),
            vec![exact.id, close.id],
            "min_similarity 0.9 drops it"
        );
        assert_eq!(
            ids(&of_b, |(n, _)| n.id),
            vec![other.id],
            "the filter isolates B"
        );
    }

    /// The project filter must not lose a project's notes to another project's:
    /// with ten notes of project B at cosine 1.0 and two of project A at 0.9 and
    /// 0.8, `vector_search_notes(.., 2, Some(A), ..)` is A's two. (Neo4j today
    /// fetches `3 × limit` index candidates and filters by project afterwards,
    /// so B's ten fill the six candidates and A gets nothing: see
    /// `EXPECTED_DIVERGENCES`.)
    pub async fn check_vector_project_filter_recall(store: &dyn GraphStore) {
        let (query, _) = random_orthonormal_pair(Uuid::new_v4().as_u128() as u64);
        let (_, u) = random_orthonormal_pair(Uuid::new_v4().as_u128() as u64 ^ 0x9e37);
        let u = orthogonalise(&u, &query);

        let a = a_project("recall-a");
        let b = a_project("recall-b");
        store.create_project(&a).await.unwrap();
        store.create_project(&b).await.unwrap();
        let a1 = a_note(Some(a.id), "A, cosine 0.9");
        let a2 = a_note(Some(a.id), "A, cosine 0.8");
        let crowd: Vec<Note> = (0..10)
            .map(|i| a_note(Some(b.id), &format!("B, exact match {i}")))
            .collect();
        for n in [&a1, &a2].into_iter().chain(crowd.iter()) {
            store.create_note(n).await.unwrap();
        }
        store
            .set_note_embedding(a1.id, &mix(&query, &u, 0.9), "conformance")
            .await
            .unwrap();
        store
            .set_note_embedding(a2.id, &mix(&query, &u, 0.8), "conformance")
            .await
            .unwrap();
        for n in &crowd {
            store
                .set_note_embedding(n.id, &query, "conformance")
                .await
                .unwrap();
        }
        let of_a = store
            .vector_search_notes(&query, 2, Some(a.id), None, None)
            .await
            .unwrap();

        for n in [&a1, &a2].into_iter().chain(crowd.iter()) {
            assert!(store.delete_note(n.id).await.unwrap());
        }
        store.delete_project(a.id, &a.name).await.unwrap();
        store.delete_project(b.id, &b.name).await.unwrap();

        assert_eq!(
            ids(&of_a, |(n, _)| n.id),
            vec![a1.id, a2.id],
            "A's own notes, whatever B holds near the query"
        );
    }

    // ------------------------------------------------------------------
    // 13. Numbers keep their type.
    // ------------------------------------------------------------------

    /// A counter written as an integer reads back as an integer, a decimal as a
    /// decimal, and a total the store counts itself counts what is there.
    ///
    /// Every read of these numbers in the storage layer is typed and falls back
    /// in silence when the property does not come back as the expected type:
    /// `get::<i64>("activation_count").unwrap_or(0)` answers 0 for a counter,
    /// `get("staleness_score").unwrap_or(0.0)` answers 0.0 for a decimal,
    /// `get("energy").unwrap_or(1.0)` answers 1.0, `get::<i64>("total_steps")
    /// .unwrap_or(0)` answers 0 for a total, and `get::<i64>("priority").ok()`
    /// quietly drops an integer it could not read. None of that raises an error,
    /// so a number that changed type is visible here or nowhere.
    pub async fn check_numeric_typing_preserved(store: &dyn GraphStore) {
        let p = a_project("numbers");
        store.create_project(&p).await.unwrap();

        let mut note = a_note(Some(p.id), "a counted note");
        note.activation_count = 7; // an integer counter
        note.staleness_score = 0.375; // a decimal, exactly representable
        note.energy = 0.625; // another one, with a fallback of its own (1.0)
        store.create_note(&note).await.unwrap();

        let plan = a_plan(p.id, "numbers plan", 7, at(0));
        store.create_plan(&plan).await.unwrap();
        let mut task = a_task(Some("counted"));
        task.priority = Some(7);
        task.estimated_minutes = Some(45);
        store.create_task(plan.id, &task).await.unwrap();
        // Three steps, two of them completed: totals the store computes itself.
        for order in 0..3 {
            let step = StepNode {
                id: Uuid::new_v4(),
                order,
                description: format!("step {order}"),
                status: if order < 2 {
                    StepStatus::Completed
                } else {
                    StepStatus::Pending
                },
                verification: None,
                created_at: at(i64::from(order)),
                updated_at: None,
                completed_at: None,
                execution_context: None,
                persona: None,
            };
            store.create_step(task.id, &step).await.unwrap();
        }

        // Every read first, the cleanup second, the assertions last: a failed
        // assertion must not leave rows behind in a shared database.
        let read_note = store
            .get_note(note.id)
            .await
            .unwrap()
            .expect("the note exists");
        let read_task = store
            .get_task(task.id)
            .await
            .unwrap()
            .expect("the task exists");
        let counted = store
            .get_task_enrichment_counts(&[task.id.to_string()])
            .await
            .unwrap();
        let progress = store.get_task_step_progress(task.id).await.unwrap();

        assert!(store.delete_note(note.id).await.unwrap());
        store.delete_plan(plan.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.unwrap();

        assert_eq!(
            read_note.activation_count, 7,
            "an integer counter stays an integer: written 7, read {} — a counter \
             stored as a float reads back through \
             get::<i64>(\"activation_count\").unwrap_or(0) as 0, with no error",
            read_note.activation_count
        );
        assert_eq!(
            read_note.staleness_score, 0.375,
            "a decimal stays a decimal: written 0.375, read {} — a score stored \
             as an integer reads back through unwrap_or(0.0) as 0.0",
            read_note.staleness_score
        );
        assert_eq!(
            read_note.energy, 0.625,
            "and so does the second decimal of the same note: written 0.625, \
             read {} (its fallback is 1.0, a wrong value that is not even zero)",
            read_note.energy
        );
        let counts = counted
            .get(&task.id.to_string())
            .expect("the counted task is in the map");
        assert_eq!(
            (counts.step_count, counts.completed_step_count),
            (3, 2),
            "a total the store counts is 3 steps and 2 completed, read {} and {} \
             — a count read through get::<i64>(\"total_steps\").unwrap_or(0) \
             silently answers 0 when its type is not an integer",
            counts.step_count,
            counts.completed_step_count
        );
        assert_eq!(
            progress,
            (2, 3),
            "the (completed, total) pair of the same steps is (2, 3), read {progress:?}"
        );
        assert_eq!(
            (read_task.priority, read_task.estimated_minutes),
            (Some(7), Some(45)),
            "integers read back as integers: read ({:?}, {:?}) — an integer \
             stored as a float is dropped by get::<i64>(..).ok(), without an error",
            read_task.priority,
            read_task.estimated_minutes
        );
    }

    // ------------------------------------------------------------------
    // 14. Timestamps: the instant, its rank, and a deadline.
    // ------------------------------------------------------------------

    /// What the graph of a plan says of each task: its notes and the decisions taken in it, as
    /// well as its steps. A task with none counts zero, an unknown id has no entry.
    pub async fn check_task_enrichment_counts_notes_and_decisions(store: &dyn GraphStore) {
        let p = a_project("task-enrichment");
        store.create_project(&p).await.unwrap();
        let plan = a_plan(p.id, "counted", 1, at(0));
        store.create_plan(&plan).await.unwrap();
        let (busy, bare) = (a_task(Some("busy")), a_task(Some("bare")));
        for task in [&busy, &bare] {
            store.create_task(plan.id, task).await.unwrap();
        }
        for description in ["conformance: first of the task", "conformance: second"] {
            let decision = a_decision_with(description);
            store.create_decision(busy.id, &decision).await.unwrap();
        }
        let note = a_note(Some(p.id), "conformance: linked to the task");
        store.create_note(&note).await.unwrap();
        store
            .link_note_to_entity(note.id, &EntityType::Task, &busy.id.to_string(), None, None)
            .await
            .unwrap();

        let ids = [busy.id, bare.id, Uuid::new_v4()].map(|id| id.to_string());
        let counts = store.get_task_enrichment_counts(&ids).await.unwrap();
        let data = store.get_task_enrichment_data(&ids).await.unwrap();
        assert!(store.delete_note(note.id).await.unwrap());
        store.delete_project(p.id, &p.name).await.ok();

        let read = |id: &String| counts.get(id).map(|c| (c.note_count, c.decision_count));
        assert_eq!(ids.each_ref().map(read), [Some((1, 2)), Some((0, 0)), None]);
        let whole = &data[&ids[0]].counts;
        assert_eq!((whole.note_count, whole.decision_count), (1, 2));
    }

    /// A run's `started_at` is written as RFC 3339 text: it must read back as the
    /// instant it was, to the nanosecond; three encodings of one second must rank
    /// chronologically, which is not what the characters of a text sort say; and a
    /// deadline computed by adding a duration to a stored instant must fall
    /// between the stored instants that sit 250 ms on either side of it.
    ///
    /// The values are chosen so that a truncation to the whole second, a shift of
    /// the offset, or a comparison of two different RFC 3339 encodings moves one
    /// of them across the deadline. The trait only accepts instants, so the
    /// offset is always the one the store writes; the axis that varies here is
    /// the precision of the encoding.
    pub async fn check_datetime_roundtrip_and_arithmetic(store: &dyn GraphStore) {
        let p = a_project("datetime");
        store.create_project(&p).await.unwrap();
        let proto = Protocol::new(Some(p.id), "datetime protocol", Uuid::new_v4());
        store.upsert_protocol(&proto).await.unwrap();

        // One second, three encodings: no fraction, milliseconds, nanoseconds.
        let second = Utc.with_ymd_and_hms(2026, 1, 2, 3, 4, 5).unwrap();
        let root = a_run(&proto, None, second - Duration::hours(1));
        let bare = a_run(&proto, Some(&root), second);
        let millis = a_run(&proto, Some(&root), second + Duration::milliseconds(400));
        let nanos = a_run(
            &proto,
            Some(&root),
            second + Duration::milliseconds(900) + Duration::nanoseconds(999),
        );
        // A deadline computed from `bare` by adding a duration, straddled by
        // 250 ms on both sides.
        let deadline = second + Duration::seconds(30);
        let just_before = a_run(&proto, Some(&root), deadline - Duration::milliseconds(250));
        let just_after = a_run(&proto, Some(&root), deadline + Duration::milliseconds(250));
        let runs = [&root, &bare, &millis, &nanos, &just_before, &just_after];
        for r in runs {
            store.create_protocol_run(r).await.unwrap();
        }

        let read = |id: Uuid| async move {
            store
                .get_protocol_run(id)
                .await
                .unwrap()
                .expect("the run was created")
        };
        let stored_bare = read(bare.id).await;
        let stored_millis = read(millis.id).await;
        let stored_nanos = read(nanos.id).await;
        let stored_before = read(just_before.id).await;
        let stored_after = read(just_after.id).await;
        let newest_first = store
            .list_protocol_runs(proto.id, None, 10, 0)
            .await
            .unwrap()
            .0;
        let by_depth = store.get_run_tree(root.id).await.unwrap();

        assert!(store.delete_protocol(proto.id).await.unwrap());
        for r in runs {
            store.delete_protocol_run(r.id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.unwrap();

        assert_eq!(
            stored_bare.started_at, second,
            "a run whose instant falls on a whole second reads back as that \
             second, not as the moment of the read: {}",
            stored_bare.started_at
        );
        assert_eq!(
            stored_millis.started_at,
            second + Duration::milliseconds(400),
            "a millisecond fraction survives the text form: {}",
            stored_millis.started_at
        );
        assert_eq!(
            stored_nanos.started_at,
            second + Duration::milliseconds(900) + Duration::nanoseconds(999),
            "and so does a nanosecond one: {} — a store that keeps the second \
             alone makes these three runs one and the same instant",
            stored_nanos.started_at
        );
        assert_eq!(
            ids(&by_depth, |r| r.id),
            vec![
                root.id,
                bare.id,
                millis.id,
                nanos.id,
                just_before.id,
                just_after.id
            ],
            "the run tree ranks by the instant: in RFC 3339 text, \
             \"...03:04:05+00:00\" precedes \"...03:04:05.400+00:00\" only because \
             '+' sorts before '.', and a text sort of two encodings is a guess"
        );
        assert_eq!(
            ids(&newest_first, |r| r.id),
            vec![
                just_after.id,
                just_before.id,
                nanos.id,
                millis.id,
                bare.id,
                root.id
            ],
            "the listing is newest first by the instant, every instant distinct"
        );
        let from_store = stored_bare.started_at + Duration::seconds(30);
        assert!(
            stored_before.started_at < from_store,
            "a stored instant 250 ms before the deadline computed from a stored \
             instant is before it: {} vs {from_store}",
            stored_before.started_at
        );
        assert!(
            stored_after.started_at > from_store,
            "and the one 250 ms after is after it: {} vs {from_store}",
            stored_after.started_at
        );
        assert_eq!(
            stored_after.started_at - stored_before.started_at,
            Duration::milliseconds(500),
            "the two straddlers are exactly 500 ms apart"
        );
    }

    // ------------------------------------------------------------------
    // 15. Paging is deterministic across a tie.
    // ------------------------------------------------------------------

    /// Seven notes on three written instants, so the default `created_at DESC`
    /// key has ties (three at t, two at t + 1 s, two at t + 2 s): three walks of
    /// the same pages, and the whole list asked for at once, must agree on every
    /// boundary — each note seen once, none skipped. The instants are given
    /// explicitly and never come from `now()`, so the tie is the same tie on
    /// every run of the suite.
    pub async fn check_ordering_is_deterministic_across_pages(store: &dyn GraphStore) {
        let p = a_project("paging-ties");
        store.create_project(&p).await.unwrap();
        let t = Utc.with_ymd_and_hms(2026, 1, 2, 3, 4, 5).unwrap();
        let mut notes = Vec::new();
        for (i, seconds) in [0i64, 0, 0, 1, 1, 2, 2].into_iter().enumerate() {
            let mut n = a_note(Some(p.id), &format!("tied note {i}"));
            n.created_at = t + Duration::seconds(seconds);
            store.create_note(&n).await.unwrap();
            notes.push(n);
        }
        let total_expected = notes.len();
        let page = |limit: i64, offset: i64| async move {
            let filters = NoteFilters {
                limit: Some(limit),
                offset: Some(offset),
                ..Default::default()
            };
            let (page, total) = store.list_notes(Some(p.id), None, &filters).await.unwrap();
            assert_eq!(total, total_expected, "the total ignores paging");
            ids(&page, |n| n.id)
        };

        let mut walks: Vec<Vec<Uuid>> = Vec::new();
        for _pass in 0..3 {
            let mut walk: Vec<Uuid> = Vec::new();
            let mut offset = 0;
            loop {
                let batch = page(2, offset).await;
                if batch.is_empty() {
                    break;
                }
                walk.extend(batch);
                offset += 2;
            }
            walks.push(walk);
        }
        let whole = page(total_expected as i64, 0).await;

        for n in &notes {
            assert!(store.delete_note(n.id).await.unwrap());
        }
        store.delete_project(p.id, &p.name).await.unwrap();

        let all: HashSet<Uuid> = notes.iter().map(|n| n.id).collect();
        assert_eq!(
            walks[0].len(),
            total_expected,
            "a walk of pages of 2 sees every note once: {:?}",
            walks[0]
        );
        assert_eq!(
            walks[0].iter().copied().collect::<HashSet<_>>(),
            all,
            "no note is skipped or seen twice across the pages: {:?}",
            walks[0]
        );
        for (pass, walk) in walks.iter().enumerate().skip(1) {
            assert_eq!(
                walk, &walks[0],
                "pass {pass} draws its page boundaries elsewhere than the first \
                 walk, so a tie is broken differently on each query: {walk:?} vs {:?}",
                walks[0]
            );
        }
        assert_eq!(
            &whole, &walks[0],
            "the pages follow the order the whole list gives, page after page: \
             whole {whole:?} vs paged {:?}",
            walks[0]
        );
    }

    // ------------------------------------------------------------------
    // The project domain (`ProjectStore`), on its own.
    //
    // These checks call nothing but `ProjectStore`, so they are the suite a
    // backend ported one domain at a time can run first (obrain: see
    // `ObrainFactory`). They state what the Neo4j adapter does, including where
    // it is lossy, and compare whole values: every serialized field of
    // `ProjectNode`, not a chosen few.
    // ------------------------------------------------------------------

    /// Every serialized field of a project, for whole-value comparisons.
    fn fields(p: &ProjectNode) -> serde_json::Value {
        serde_json::to_value(p).unwrap()
    }

    async fn stored(store: &dyn GraphStore, id: Uuid) -> ProjectNode {
        store
            .get_project(id)
            .await
            .unwrap()
            .unwrap_or_else(|| panic!("project {id} must be readable"))
    }

    /// A root that resolves to nothing on any machine, so its canonical form
    /// is its declared form everywhere.
    fn a_missing_root() -> String {
        format!("/nonexistent/conformance-{}", Uuid::new_v4())
    }

    // ------------------------------------------------------------------
    // Federation (MCP servers and their tools): the checks that call nothing
    // but `FederationStore`, run by `federation_checks!`.
    // ------------------------------------------------------------------

    pub fn an_mcp_server(
        project_id: Uuid,
        server_id: &str,
    ) -> project_orchestrator::neo4j::models::McpServerNode {
        project_orchestrator::neo4j::models::McpServerNode {
            id: Uuid::new_v4(),
            project_id,
            server_id: server_id.to_string(),
            display_name: format!("conformance {server_id}"),
            transport_type: "stdio".to_string(),
            transport_url: None,
            transport_command: Some("conformance-cmd".to_string()),
            transport_args: Some("[\"--flag\"]".to_string()),
            transport_secrets: None,
            status: "disconnected".to_string(),
            protocol_version: None,
            server_name: Some("conformance".to_string()),
            tool_count: 0,
            created_at: Utc::now(),
            updated_at: None,
            last_connected_at: None,
        }
    }

    pub fn an_mcp_tool(
        server_id: &str,
        name: &str,
    ) -> project_orchestrator::neo4j::models::McpToolNode {
        project_orchestrator::neo4j::models::McpToolNode {
            id: Uuid::new_v4(),
            server_id: server_id.to_string(),
            name: name.to_string(),
            fqn: format!("{server_id}::{name}"),
            description: "conformance tool".to_string(),
            input_schema: "{}".to_string(),
            category: "query".to_string(),
            embedding: None,
            created_at: Utc::now(),
            updated_at: None,
        }
    }

    /// Every field but the timestamps, compared WITHOUT printing them: the
    /// stdio secrets of a server must never reach a test log.
    fn same_server(
        a: &project_orchestrator::neo4j::models::McpServerNode,
        b: &project_orchestrator::neo4j::models::McpServerNode,
    ) -> bool {
        a.id == b.id
            && a.project_id == b.project_id
            && a.server_id == b.server_id
            && a.display_name == b.display_name
            && a.transport_type == b.transport_type
            && a.transport_url == b.transport_url
            && a.transport_command == b.transport_command
            && a.transport_args == b.transport_args
            && a.transport_secrets == b.transport_secrets
            && a.status == b.status
            && a.protocol_version == b.protocol_version
            && a.server_name == b.server_name
            && a.tool_count == b.tool_count
            && a.last_connected_at == b.last_connected_at
    }

    /// A server and a tool come back with the values written; the absent
    /// optional values read back absent; the absent ids read as absent.
    pub async fn check_mcp_roundtrip(store: &dyn GraphStore) {
        let project = Uuid::new_v4();
        let sid = format!("conformance-rt-{}", Uuid::new_v4());
        let mut s = an_mcp_server(project, &sid);
        s.transport_secrets = Some("{\"env\":{\"K\":\"v\"}}".to_string());
        store.create_mcp_server(&s).await.unwrap();

        let back = store
            .get_mcp_server(s.id)
            .await
            .unwrap()
            .expect("read by id");
        assert!(
            same_server(&back, &s),
            "the server read back differs (secrets not printed)"
        );
        assert_eq!(
            back.transport_url, None,
            "an absent value reads back absent"
        );
        let listed = store.list_mcp_servers(project).await.unwrap();
        assert_eq!(listed.len(), 1, "list_mcp_servers of its project");
        assert!(same_server(&listed[0], &s), "the listed server differs");
        assert!(store
            .list_mcp_servers(Uuid::new_v4())
            .await
            .unwrap()
            .is_empty());
        assert!(store
            .get_mcp_server(Uuid::new_v4())
            .await
            .unwrap()
            .is_none());

        let t = an_mcp_tool(&sid, "read");
        store.create_mcp_tool(&t).await.unwrap();
        let tools = store.list_mcp_tools_for_server(&sid).await.unwrap();
        assert_eq!(tools.len(), 1, "one tool for the server");
        assert_eq!(tools[0].id, t.id);
        assert_eq!(tools[0].fqn, t.fqn);
        assert_eq!(tools[0].description, t.description);
        assert_eq!(
            tools[0].embedding, None,
            "an absent embedding reads back absent"
        );
        assert!(store
            .list_mcp_tools_for_server(&format!("absent-{}", Uuid::new_v4()))
            .await
            .unwrap()
            .is_empty());

        store.delete_mcp_server(s.id).await.unwrap();
    }

    /// Servers come out sorted by `server_id`, the tools of a server by `name`:
    /// what Neo4j states (`ORDER BY s.server_id`, `ORDER BY t.name, t.id`). A tie on
    /// `server_id` has no order in the contract, so the order WITHIN a tie is not
    /// asserted here; the obrain order, total, is checked in
    /// `obrain_federation_specifique`.
    pub async fn check_mcp_list_order(store: &dyn GraphStore) {
        let project = Uuid::new_v4();
        let tag = Uuid::new_v4();
        let sid = |x: &str| format!("conformance-ord-{tag}-{x}");

        let servers = vec![
            an_mcp_server(project, &sid("zeta")),
            an_mcp_server(project, &sid("alpha")),
            an_mcp_server(project, &sid("mu")),
            an_mcp_server(project, &sid("alpha")),
        ];
        for s in &servers {
            store.create_mcp_server(s).await.unwrap();
        }
        let expected: HashSet<Uuid> = servers.iter().map(|s| s.id).collect();
        let listed = store.list_mcp_servers(project).await.unwrap();
        assert_eq!(
            id_set(&listed, |s| s.id),
            expected,
            "list_mcp_servers: the same servers"
        );
        let keys: Vec<&str> = listed.iter().map(|s| s.server_id.as_str()).collect();
        assert!(
            keys.windows(2).all(|w| w[0] <= w[1]),
            "list_mcp_servers by server_id: {keys:?}"
        );
        let all: Vec<_> = store
            .list_all_mcp_servers()
            .await
            .unwrap()
            .into_iter()
            .filter(|s| expected.contains(&s.id))
            .collect();
        assert_eq!(
            id_set(&all, |s| s.id),
            expected,
            "list_all_mcp_servers: the same servers among ours"
        );
        let keys: Vec<&str> = all.iter().map(|s| s.server_id.as_str()).collect();
        assert!(
            keys.windows(2).all(|w| w[0] <= w[1]),
            "list_all_mcp_servers by server_id: {keys:?}"
        );

        let tools_sid = sid("tools");
        let tools = vec![
            an_mcp_tool(&tools_sid, "write"),
            an_mcp_tool(&tools_sid, "read"),
            an_mcp_tool(&tools_sid, "list"),
            an_mcp_tool(&tools_sid, "read"),
        ];
        for t in &tools {
            store.create_mcp_tool(t).await.unwrap();
        }
        let listed_tools = store.list_mcp_tools_for_server(&tools_sid).await.unwrap();
        assert_eq!(
            id_set(&listed_tools, |t| t.id),
            tools.iter().map(|t| t.id).collect::<HashSet<_>>(),
            "list_mcp_tools_for_server: the same tools"
        );
        let names: Vec<&str> = listed_tools.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(
            names,
            vec!["list", "read", "read", "write"],
            "list_mcp_tools_for_server by name"
        );

        for s in &servers {
            store.delete_mcp_server(s.id).await.unwrap();
        }
        store.delete_mcp_tools_for_server(&tools_sid).await.unwrap();
    }

    /// A status update is read back, and is a no-op on an absent server. Deleting
    /// a server takes its tools with it; by `server_id` it takes every server with
    /// that id; deleting what is absent is not an error.
    pub async fn check_mcp_status_and_deletion(store: &dyn GraphStore) {
        let project = Uuid::new_v4();
        let sid = format!("conformance-del-{}", Uuid::new_v4());
        let s = an_mcp_server(project, &sid);
        store.create_mcp_server(&s).await.unwrap();
        store
            .create_mcp_tool(&an_mcp_tool(&sid, "a"))
            .await
            .unwrap();
        store
            .create_mcp_tool(&an_mcp_tool(&sid, "b"))
            .await
            .unwrap();

        store
            .update_mcp_server_status(s.id, "connected")
            .await
            .unwrap();
        assert_eq!(
            store.get_mcp_server(s.id).await.unwrap().unwrap().status,
            "connected"
        );
        store
            .update_mcp_server_status(Uuid::new_v4(), "error")
            .await
            .unwrap();

        store.delete_mcp_server(s.id).await.unwrap();
        assert!(store.get_mcp_server(s.id).await.unwrap().is_none());
        assert!(store
            .list_mcp_tools_for_server(&sid)
            .await
            .unwrap()
            .is_empty());
        store.delete_mcp_server(s.id).await.unwrap();

        let again = an_mcp_server(project, &sid);
        store.create_mcp_server(&again).await.unwrap();
        store
            .create_mcp_tool(&an_mcp_tool(&sid, "c"))
            .await
            .unwrap();
        store.delete_mcp_server_by_server_id(&sid).await.unwrap();
        assert!(store.get_mcp_server(again.id).await.unwrap().is_none());
        assert!(store
            .list_mcp_tools_for_server(&sid)
            .await
            .unwrap()
            .is_empty());
        assert!(store.list_mcp_servers(project).await.unwrap().is_empty());
        store
            .delete_mcp_server_by_server_id(&format!("absent-{}", Uuid::new_v4()))
            .await
            .unwrap();

        store
            .create_mcp_tool(&an_mcp_tool(&sid, "d"))
            .await
            .unwrap();
        store.delete_mcp_tools_for_server(&sid).await.unwrap();
        assert!(store
            .list_mcp_tools_for_server(&sid)
            .await
            .unwrap()
            .is_empty());
    }

    /// What is created reads back identical, by id and by slug, down to the
    /// nanosecond of `created_at`; what was never created reads as absent.
    pub async fn check_project_roundtrip(store: &dyn GraphStore) {
        let mut work = a_project("roundtrip-work");
        work.description = Some("a description — with an accent: é".to_string());
        work.created_at = at(7) + Duration::nanoseconds(123_456_789);
        work.watch_enabled = true;
        work.profile = ProjectProfile::Work;

        // Above the 256-byte threshold where obrain moves a string to its blob column,
        // multi-byte on purpose (a byte cut inside a character would not read back).
        let mut long = a_project("roundtrip-long");
        long.description = Some("é-long ".repeat(300));
        long.created_at = at(9);

        let mut software = a_project("roundtrip-software");
        software.description = Some("another".to_string());
        software.root_path = a_missing_root();
        software.created_at = at(8);

        for p in [&work, &software, &long] {
            store.create_project(p).await.unwrap();
        }
        for p in [&work, &software, &long] {
            let by_id = stored(store, p.id).await;
            assert_eq!(fields(&by_id), fields(p), "read by id");
            assert_eq!(by_id.created_at, p.created_at, "created_at, exactly");
            let by_slug = store
                .get_project_by_slug(&p.slug)
                .await
                .unwrap()
                .expect("read by slug");
            assert_eq!(fields(&by_slug), fields(p), "read by slug");
        }

        assert!(store.get_project(Uuid::new_v4()).await.unwrap().is_none());
        assert!(store
            .get_project_by_slug(&format!("conformance-absent-{}", Uuid::new_v4()))
            .await
            .unwrap()
            .is_none());

        for p in [&work, &software, &long] {
            store.delete_project(p.id, &p.name).await.unwrap();
        }
    }

    /// `list_projects` is ordered by name then id, ascending — a TOTAL order:
    /// three projects sharing one name come out by id, the same way on every
    /// call. Names compare by code point (upper case before lower case,
    /// accented letters after `z`).
    pub async fn check_project_list_order(store: &dyn GraphStore) {
        let tag = Uuid::new_v4();
        let named = |name: &str| {
            let mut p = a_project("order");
            p.name = format!("conformance order {tag} {name}");
            p.description = Some(String::new());
            p
        };
        let mut projects = [
            named("same"),
            named("élan"),
            named("same"),
            named("alpha"),
            named("same"),
            named("Zeta"),
        ];
        for p in &projects {
            store.create_project(p).await.unwrap();
        }
        // The stated order, computed here: name, then the id as a string.
        projects.sort_by(|a, b| {
            a.name
                .cmp(&b.name)
                .then_with(|| a.id.to_string().cmp(&b.id.to_string()))
        });
        let expected = ids(&projects, |p| p.id);
        let suffixes: Vec<&str> = projects
            .iter()
            .map(|p| p.name.rsplit(' ').next().unwrap())
            .collect();
        assert_eq!(
            suffixes,
            ["Zeta", "alpha", "same", "same", "same", "élan"],
            "the fixture itself: code-point order of the names"
        );

        let mine: HashSet<Uuid> = expected.iter().copied().collect();
        for pass in 0..3 {
            let listed: Vec<Uuid> = store
                .list_projects()
                .await
                .unwrap()
                .iter()
                .map(|p| p.id)
                .filter(|id| mine.contains(id))
                .collect();
            assert_eq!(
                listed, expected,
                "pass {pass}: list_projects must order by name then id (a tie on the name is \
                 broken by the id, identically on every call)"
            );
        }
        // And the values listed are the values stored.
        let listed = store.list_projects().await.unwrap();
        for p in &projects {
            let l = listed.iter().find(|l| l.id == p.id).unwrap();
            assert_eq!(fields(l), fields(p), "a listed project is the stored one");
        }

        // A deleted project leaves the list; the others keep their order.
        let (gone, rest) = projects.split_first().unwrap();
        store.delete_project(gone.id, &gone.name).await.unwrap();
        let listed: Vec<Uuid> = store
            .list_projects()
            .await
            .unwrap()
            .iter()
            .map(|p| p.id)
            .filter(|id| mine.contains(id))
            .collect();
        assert_eq!(
            listed,
            ids(rest, |p| p.id),
            "a deleted project is not listed"
        );

        for p in rest {
            store.delete_project(p.id, &p.name).await.unwrap();
        }
    }

    /// `update_project` changes exactly the fields it is given; an update with
    /// nothing to change, or on an unknown project, changes nothing and is not
    /// an error (and does not create the project).
    pub async fn check_project_update(store: &dyn GraphStore) {
        let mut p = a_project("update");
        p.description = Some("before".to_string());
        store.create_project(&p).await.unwrap();
        let mut witness = a_project("update-witness");
        witness.description = Some("untouched".to_string());
        store.create_project(&witness).await.unwrap();

        p.name = format!("conformance renamed {}", p.id);
        store
            .update_project(p.id, Some(p.name.clone()), None, None, None)
            .await
            .unwrap();
        assert_eq!(fields(&stored(store, p.id).await), fields(&p), "name only");

        p.description = Some("after".to_string());
        store
            .update_project(p.id, None, Some(p.description.clone()), None, None)
            .await
            .unwrap();
        assert_eq!(
            fields(&stored(store, p.id).await),
            fields(&p),
            "description only"
        );

        // Short -> long (past the blob threshold) -> short again: the value that
        // replaces a blob must be the value read, whichever way the size goes.
        for description in ["é-long ".repeat(3_000), "short again".to_string()] {
            p.description = Some(description);
            store
                .update_project(p.id, None, Some(p.description.clone()), None, None)
                .await
                .unwrap();
            assert_eq!(
                fields(&stored(store, p.id).await),
                fields(&p),
                "description crossing the blob threshold ({} bytes)",
                p.description.as_ref().unwrap().len()
            );
        }

        p.profile = ProjectProfile::Work;
        store
            .update_project(p.id, None, None, None, Some(p.profile))
            .await
            .unwrap();
        assert_eq!(
            fields(&stored(store, p.id).await),
            fields(&p),
            "profile only"
        );

        p.root_path = a_missing_root();
        store
            .update_project(p.id, None, None, Some(p.root_path.clone()), None)
            .await
            .unwrap();
        assert_eq!(fields(&stored(store, p.id).await), fields(&p), "root only");

        // `Some("")` clears the root.
        p.root_path = String::new();
        store
            .update_project(p.id, None, None, Some(String::new()), None)
            .await
            .unwrap();
        assert_eq!(
            fields(&stored(store, p.id).await),
            fields(&p),
            "root cleared"
        );

        // All four at once.
        p.name = format!("conformance renamed twice {}", p.id);
        p.description = Some("all at once".to_string());
        p.root_path = a_missing_root();
        p.profile = ProjectProfile::Software;
        store
            .update_project(
                p.id,
                Some(p.name.clone()),
                Some(p.description.clone()),
                Some(p.root_path.clone()),
                Some(p.profile),
            )
            .await
            .unwrap();
        assert_eq!(fields(&stored(store, p.id).await), fields(&p), "all four");

        store
            .update_project(p.id, None, None, None, None)
            .await
            .unwrap();
        assert_eq!(fields(&stored(store, p.id).await), fields(&p), "nothing");

        let unknown = Uuid::new_v4();
        store
            .update_project(unknown, Some("ghost".to_string()), None, None, None)
            .await
            .unwrap();
        assert!(
            store.get_project(unknown).await.unwrap().is_none(),
            "an update never creates a project"
        );
        assert_eq!(
            fields(&stored(store, witness.id).await),
            fields(&witness),
            "another project is never touched"
        );
        // The slug is not updatable: the project still answers to it.
        assert_eq!(
            store
                .get_project_by_slug(&p.slug)
                .await
                .unwrap()
                .map(|f| f.id),
            Some(p.id)
        );

        store.delete_project(p.id, &p.name).await.unwrap();
        store
            .delete_project(witness.id, &witness.name)
            .await
            .unwrap();
    }

    /// The settings of a project change alone, within their bounds, and are taken back.
    pub async fn check_the_settings_of_a_project(store: &dyn GraphStore) {
        let mut p = a_project("settings");
        p.description = Some("kept".to_string());
        store.create_project(&p).await.unwrap();
        for (watched, level, energy, kept) in [
            (true, Some(3), Some(0.25), (Some(3), Some(0.25))),
            (false, Some(9), Some(-1.0), (Some(4), Some(0.0))),
            (true, None, None, (None, None)),
        ] {
            for id in [p.id, Uuid::new_v4()] {
                store.set_watch_enabled(id, watched).await.unwrap();
                store.set_scaffolding_override(id, level).await.unwrap();
                store.set_default_note_energy(id, energy).await.unwrap();
            }
            p.watch_enabled = watched;
            (p.scaffolding_override, p.default_note_energy) = kept;
            assert_eq!(fields(&stored(store, p.id).await), fields(&p));
        }
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// Neo4j keeps no absent description: a project created without one, or
    /// whose description is cleared, reads back `Some("")`.
    pub async fn check_project_absent_description_reads_empty(store: &dyn GraphStore) {
        let created_without = a_project("no-description");
        assert!(created_without.description.is_none(), "the fixture");
        store.create_project(&created_without).await.unwrap();
        assert_eq!(
            stored(store, created_without.id).await.description,
            Some(String::new()),
            "created with no description"
        );

        let mut cleared = a_project("cleared-description");
        cleared.description = Some("to be cleared".to_string());
        store.create_project(&cleared).await.unwrap();
        store
            .update_project(cleared.id, None, Some(None), None, None)
            .await
            .unwrap();
        assert_eq!(
            stored(store, cleared.id).await.description,
            Some(String::new()),
            "description cleared by an update"
        );

        for p in [&created_without, &cleared] {
            store.delete_project(p.id, &p.name).await.unwrap();
        }
    }

    /// `create_project` stores the creation fields and nothing else: the sync,
    /// analytics and co-change instants, the note energy and the scaffolding
    /// override are written by their own setters, and a value passed at
    /// creation is not kept.
    pub async fn check_project_creation_keeps_only_creation_fields(store: &dyn GraphStore) {
        let mut p = a_project("creation-fields");
        p.description = Some("kept".to_string());
        p.last_synced = Some(at(1));
        p.analytics_computed_at = Some(at(2));
        p.last_co_change_computed_at = Some(at(3));
        p.default_note_energy = Some(0.5);
        p.scaffolding_override = Some(2);
        p.sharing_policy =
            Some(project_orchestrator::episodes::distill_models::SharingPolicy::default());
        store.create_project(&p).await.unwrap();

        let mut expected = p.clone();
        expected.last_synced = None;
        expected.analytics_computed_at = None;
        expected.last_co_change_computed_at = None;
        expected.default_note_energy = None;
        expected.scaffolding_override = None;
        expected.sharing_policy = None;
        assert_eq!(fields(&stored(store, p.id).await), fields(&expected));

        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// The two timestamps of the trait are set to the instant of the call,
    /// each on its own, and neither is an error (nor a creation) on an
    /// unknown project.
    pub async fn check_project_timestamps(store: &dyn GraphStore) {
        let mut p = a_project("timestamps");
        p.description = Some("timestamps".to_string());
        store.create_project(&p).await.unwrap();
        let before = stored(store, p.id).await;
        assert!(before.last_synced.is_none() && before.analytics_computed_at.is_none());

        let slack = Duration::seconds(2);
        let t0 = Utc::now();
        store.update_project_synced(p.id).await.unwrap();
        let t1 = Utc::now();
        let synced = stored(store, p.id).await;
        let at_sync = synced.last_synced.expect("last_synced is set");
        assert!(
            at_sync >= t0 - slack && at_sync <= t1 + slack,
            "last_synced {at_sync} is the instant of the call ({t0} .. {t1})"
        );
        assert!(
            synced.analytics_computed_at.is_none(),
            "the sync timestamp does not set the analytics one"
        );

        let t2 = Utc::now();
        store
            .update_project_analytics_timestamp(p.id)
            .await
            .unwrap();
        let t3 = Utc::now();
        let analysed = stored(store, p.id).await;
        let at_analytics = analysed.analytics_computed_at.expect("analytics is set");
        assert!(
            at_analytics >= t2 - slack && at_analytics <= t3 + slack,
            "analytics_computed_at {at_analytics} is the instant of the call ({t2} .. {t3})"
        );
        assert_eq!(
            analysed.last_synced,
            Some(at_sync),
            "the analytics timestamp leaves last_synced as it was"
        );

        // Nothing else moved.
        let mut expected = p.clone();
        expected.last_synced = analysed.last_synced;
        expected.analytics_computed_at = analysed.analytics_computed_at;
        assert_eq!(fields(&analysed), fields(&expected));

        let unknown = Uuid::new_v4();
        store.update_project_synced(unknown).await.unwrap();
        store
            .update_project_analytics_timestamp(unknown)
            .await
            .unwrap();
        assert!(store.get_project(unknown).await.unwrap().is_none());

        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// A deleted project is gone by id and by slug, its slug is free again, the
    /// others are untouched; deleting twice, or deleting what never existed, is
    /// not an error. (That it leaves the LIST is `check_project_list_order`:
    /// the one check that lists, see its entry in `EXPECTED_DIVERGENCES`.)
    pub async fn check_project_delete(store: &dyn GraphStore) {
        let mut gone = a_project("delete-gone");
        gone.description = Some("gone".to_string());
        let mut kept = a_project("delete-kept");
        kept.description = Some("kept".to_string());
        store.create_project(&gone).await.unwrap();
        store.create_project(&kept).await.unwrap();

        store.delete_project(gone.id, &gone.name).await.unwrap();
        assert!(store.get_project(gone.id).await.unwrap().is_none());
        assert!(store
            .get_project_by_slug(&gone.slug)
            .await
            .unwrap()
            .is_none());
        assert_eq!(fields(&stored(store, kept.id).await), fields(&kept));

        store.delete_project(gone.id, &gone.name).await.unwrap();
        store
            .delete_project(Uuid::new_v4(), "never existed")
            .await
            .unwrap();

        // The slug is free again, and now names the new project.
        let mut reborn = a_project("delete-reborn");
        reborn.slug = gone.slug.clone();
        reborn.description = Some("reborn".to_string());
        store.create_project(&reborn).await.unwrap();
        assert_eq!(
            store
                .get_project_by_slug(&gone.slug)
                .await
                .unwrap()
                .map(|p| p.id),
            Some(reborn.id)
        );

        for p in [&kept, &reborn] {
            store.delete_project(p.id, &p.name).await.unwrap();
        }
    }

    /// `Project.id` and `Project.slug` are unique: a second project with a
    /// taken id or a taken slug is refused, and the first one is left as it was.
    pub async fn check_project_unique_id_and_slug(store: &dyn GraphStore) {
        let mut first = a_project("unique-first");
        first.description = Some("first".to_string());
        store.create_project(&first).await.unwrap();

        let mut same_id = a_project("unique-same-id");
        same_id.id = first.id;
        assert!(
            store.create_project(&same_id).await.is_err(),
            "a second project with a taken id must be refused"
        );
        assert_eq!(fields(&stored(store, first.id).await), fields(&first));
        assert!(store
            .get_project_by_slug(&same_id.slug)
            .await
            .unwrap()
            .is_none());

        let mut same_slug = a_project("unique-same-slug");
        same_slug.slug = first.slug.clone();
        assert!(
            store.create_project(&same_slug).await.is_err(),
            "a second project with a taken slug must be refused"
        );
        assert!(store.get_project(same_slug.id).await.unwrap().is_none());
        assert_eq!(
            store
                .get_project_by_slug(&first.slug)
                .await
                .unwrap()
                .map(|p| p.id),
            Some(first.id)
        );

        store.delete_project(first.id, &first.name).await.unwrap();
        // Whatever a non-conforming backend let through.
        store
            .delete_project(same_slug.id, &same_slug.name)
            .await
            .unwrap();
    }

    /// Eight concurrent creations of ONE slug (eight ids): exactly one wins, and
    /// the others leave nothing behind. The uniqueness of the slug holds under
    /// concurrency, not only in sequence.
    pub async fn check_project_concurrent_same_slug(store: &dyn GraphStore) {
        let slug = format!("conformance-race-{}", Uuid::new_v4());
        let contenders: Vec<ProjectNode> = (0..8)
            .map(|i| {
                let mut p = a_project(&format!("race-{i}"));
                p.slug = slug.clone();
                p.description = Some(format!("contender {i}"));
                p
            })
            .collect();
        let results = join_all(contenders.iter().map(|p| store.create_project(p))).await;
        let winners: Vec<usize> = results
            .iter()
            .enumerate()
            .filter(|(_, r)| r.is_ok())
            .map(|(i, _)| i)
            .collect();
        assert_eq!(
            winners.len(),
            1,
            "exactly one creation of a slug wins, got {} ({results:?})",
            winners.len()
        );
        let winner = &contenders[winners[0]];
        assert_eq!(
            store
                .get_project_by_slug(&slug)
                .await
                .unwrap()
                .map(|p| fields(&p)),
            Some(fields(winner)),
            "the slug names the winner, whole"
        );
        for (i, p) in contenders.iter().enumerate() {
            if i != winners[0] {
                assert!(
                    store.get_project(p.id).await.unwrap().is_none(),
                    "a refused creation leaves no project (contender {i})"
                );
            }
        }
        for p in &contenders {
            store.delete_project(p.id, &p.name).await.unwrap();
        }
    }

    /// The path policy of a project: none for an unknown project; declared
    /// from creation; its root normalized (no trailing `/`) and following an
    /// update of the root.
    pub async fn check_project_path_policy(store: &dyn GraphStore) {
        assert_eq!(
            store.path_policy(Uuid::new_v4()).await.unwrap(),
            PathPolicy::none(),
            "an unknown project has no vocabulary"
        );

        let rootless = a_project("policy-rootless");
        store.create_project(&rootless).await.unwrap();
        assert_eq!(
            store.path_policy(rootless.id).await.unwrap(),
            PathPolicy {
                declared_root: String::new(),
                canonical_root: String::new(),
                declared: true,
            }
        );

        let root = a_missing_root();
        let mut rooted = a_project("policy-rooted");
        rooted.root_path = format!("{root}/");
        store.create_project(&rooted).await.unwrap();
        assert_eq!(
            store.path_policy(rooted.id).await.unwrap(),
            PathPolicy {
                declared_root: root.clone(),
                canonical_root: root.clone(),
                declared: true,
            },
            "the trailing `/` of the root is not part of the policy"
        );

        let moved = a_missing_root();
        store
            .update_project(rooted.id, None, None, Some(moved.clone()), None)
            .await
            .unwrap();
        assert_eq!(
            store.path_policy(rooted.id).await.unwrap(),
            PathPolicy {
                declared_root: moved.clone(),
                canonical_root: moved,
                declared: true,
            },
            "the policy follows the root"
        );

        for p in [&rootless, &rooted] {
            store.delete_project(p.id, &p.name).await.unwrap();
        }
    }

    // ------------------------------------------------------------------
    // Release domain: releases, environments, deployments, milestones, and the
    // project list the release store serves (`list_projects_filtered`).
    // Timestamps are whole seconds so that every backend stores the same value.
    // ------------------------------------------------------------------

    fn a_release(project_id: Uuid, version: &str, created: i64) -> ReleaseNode {
        ReleaseNode {
            id: Uuid::new_v4(),
            version: version.to_string(),
            title: None,
            description: None,
            status: ReleaseStatus::Planned,
            target_date: None,
            released_at: None,
            created_at: at(created),
            project_id,
        }
    }

    fn json<T: serde::Serialize>(v: &T) -> serde_json::Value {
        serde_json::to_value(v).unwrap()
    }

    /// A release reads back the values it was created with, `update_release` changes
    /// exactly the fields it is given, an update on an unknown id is a no-op, and a
    /// deleted release is gone.
    pub async fn check_release_roundtrip(store: &dyn GraphStore) {
        let p = a_project("release-roundtrip");
        store.create_project(&p).await.unwrap();

        let mut r = a_release(p.id, "1.0.0", 10);
        r.title = Some("first".to_string());
        r.description = None;
        r.target_date = Some(at(100));
        store.create_release(&r).await.unwrap();

        let got = store.get_release(r.id).await.unwrap().unwrap();
        assert_eq!(
            json(&got),
            json(&r),
            "a release reads back what was created"
        );
        // An absent description is stored as "" and reads back as "" or None, but never
        // as a value of its own: the title and the dates stay as they were given.
        assert_eq!(got.title.as_deref(), Some("first"));
        assert_eq!(got.target_date, Some(at(100)));
        assert_eq!(got.released_at, None);

        store
            .update_release(
                r.id,
                Some(ReleaseStatus::InProgress),
                DateChange::Left,
                DateChange::Left,
                None,
                Some("notes".to_string()),
            )
            .await
            .unwrap();
        let got = store.get_release(r.id).await.unwrap().unwrap();
        assert_eq!(got.status, ReleaseStatus::InProgress, "status changed");
        assert_eq!(
            got.description.as_deref(),
            Some("notes"),
            "description changed"
        );
        assert_eq!(got.title.as_deref(), Some("first"), "title untouched");
        assert_eq!(got.target_date, Some(at(100)), "target_date untouched");

        // A date is taken away, the other is set.
        store
            .update_release(
                r.id,
                None,
                DateChange::Taken,
                DateChange::To(at(200)),
                None,
                None,
            )
            .await
            .unwrap();
        let got = store.get_release(r.id).await.unwrap().unwrap();
        assert_eq!((got.target_date, got.released_at), (None, Some(at(200))));
        assert_eq!(got.status, ReleaseStatus::InProgress, "status untouched");

        // Unknown id: nothing is created, nothing fails.
        store
            .update_release(
                Uuid::new_v4(),
                Some(ReleaseStatus::Released),
                DateChange::Left,
                DateChange::Left,
                None,
                None,
            )
            .await
            .unwrap();

        // A release of a project that does not exist is refused.
        let ghost = a_release(Uuid::new_v4(), "9.9.9", 1);
        assert!(store.create_release(&ghost).await.is_err());
        assert!(store.get_release(ghost.id).await.unwrap().is_none());

        store.delete_release(r.id).await.unwrap();
        assert!(store.get_release(r.id).await.unwrap().is_none());
        assert!(store
            .list_project_releases(p.id)
            .await
            .unwrap()
            .iter()
            .all(|x| x.id != r.id));
        store.delete_release(r.id).await.unwrap(); // second delete: no-op
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// `list_project_releases` is newest first, ties broken by id descending;
    /// `list_releases_filtered` filters by status (any case), sorts by the field asked
    /// (id ascending as the tie-break) and pages with the total.
    pub async fn check_release_list_order(store: &dyn GraphStore) {
        let p = a_project("release-order");
        store.create_project(&p).await.unwrap();
        let mut a = a_release(p.id, "1.0.0", 30);
        let mut b = a_release(p.id, "1.1.0", 20);
        let mut c = a_release(p.id, "2.0.0", 20);
        a.status = ReleaseStatus::Released;
        b.status = ReleaseStatus::Planned;
        c.status = ReleaseStatus::InProgress;
        b.target_date = Some(at(500));
        for r in [&a, &b, &c] {
            store.create_release(r).await.unwrap();
        }

        // Newest first; the tie on created_at (b, c) is broken by id, descending.
        let mut tie = [b.id, c.id];
        tie.sort();
        tie.reverse();
        let expected = vec![a.id, tie[0], tie[1]];
        let listed: Vec<Uuid> = store
            .list_project_releases(p.id)
            .await
            .unwrap()
            .iter()
            .map(|r| r.id)
            .collect();
        assert_eq!(listed, expected, "newest first, then id descending");

        let (all, total) = store
            .list_releases_filtered(p.id, None, 10, 0, None, "desc")
            .await
            .unwrap();
        assert_eq!(total, 3);
        // The filtered list breaks a tie on created_at by id ASCENDING (not descending
        // as the project list does): `b` and `c` share created_at.
        let (low, high) = if b.id < c.id {
            (b.id, c.id)
        } else {
            (c.id, b.id)
        };
        assert_eq!(
            ids(&all, |r| r.id),
            vec![a.id, low, high],
            "default sort: created_at desc, then id asc"
        );

        let (in_progress, total) = store
            .list_releases_filtered(
                p.id,
                Some(vec!["in_progress".to_string()]),
                10,
                0,
                None,
                "desc",
            )
            .await
            .unwrap();
        assert_eq!(total, 1, "a status filter counts its matches");
        assert_eq!(ids(&in_progress, |r| r.id), vec![c.id]);

        // Sorted by version ascending, then one row per page: the total stays 3.
        let (page1, total) = store
            .list_releases_filtered(p.id, None, 1, 0, Some("version"), "asc")
            .await
            .unwrap();
        assert_eq!(total, 3);
        assert_eq!(ids(&page1, |r| r.id), vec![a.id], "version 1.0.0 first");
        let (page2, _) = store
            .list_releases_filtered(p.id, None, 1, 1, Some("version"), "asc")
            .await
            .unwrap();
        assert_eq!(ids(&page2, |r| r.id), vec![b.id], "then 1.1.0");

        // A target_date sort puts the release without one first, ascending.
        let (by_target, _) = store
            .list_releases_filtered(p.id, None, 10, 0, Some("target_date"), "asc")
            .await
            .unwrap();
        assert_eq!(by_target.last().map(|r| r.id), Some(b.id));

        for r in [&a, &b, &c] {
            store.delete_release(r.id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// Environments: names are unique within a project, listed oldest first, updated
    /// field by field (an empty string clears an optional one), and deleting one
    /// deletes its deployments.
    pub async fn check_environment_lifecycle(store: &dyn GraphStore) {
        let p = a_project("env-lifecycle");
        store.create_project(&p).await.unwrap();
        let env = |name: &str, created: i64| EnvironmentNode {
            id: Uuid::new_v4(),
            project_id: p.id,
            name: name.to_string(),
            kind: EnvironmentKind::Staging,
            url: Some("https://example.test".to_string()),
            description: None,
            config: None,
            created_at: at(created),
        };
        let late = env("late", 50);
        let early = env("early", 10);
        store.create_environment(&late).await.unwrap();
        store.create_environment(&early).await.unwrap();

        let dup = EnvironmentNode {
            id: Uuid::new_v4(),
            ..env("late", 60)
        };
        assert!(
            store.create_environment(&dup).await.is_err(),
            "a second environment with the same name in the project is refused"
        );

        let listed = store.list_project_environments(p.id).await.unwrap();
        assert_eq!(
            ids(&listed, |e| e.id),
            vec![early.id, late.id],
            "oldest first"
        );

        store
            .update_environment(
                early.id,
                None,
                Some(EnvironmentKind::Production),
                Some(String::new()),
                Some("the live one".to_string()),
                None,
            )
            .await
            .unwrap();
        let got = store.get_environment(early.id).await.unwrap().unwrap();
        assert_eq!(got.kind, EnvironmentKind::Production);
        assert_eq!(got.url, None, "an empty string clears url");
        assert_eq!(got.description.as_deref(), Some("the live one"));
        assert_eq!(got.name, "early", "name untouched");

        let dep = DeploymentNode {
            id: Uuid::new_v4(),
            environment_id: early.id,
            version: Some("1.0.0".to_string()),
            commit_sha: None,
            status: DeploymentStatus::Pending,
            notes: None,
            created_by: "tester".to_string(),
            started_at: at(70),
            finished_at: None,
        };
        store.create_deployment(&dep).await.unwrap();
        let running = Some(DeploymentStatus::Running);
        let (end, why) = (Some(at(80)), Some("« why »".to_string()));
        for id in [dep.id, Uuid::new_v4()] {
            let update = store.update_deployment(id, running, None, None);
            update.await.unwrap();
            let update = store.update_deployment(id, None, end, why.clone());
            update.await.unwrap();
            let nothing = store.update_deployment(id, None, None, None);
            nothing.await.unwrap();
        }
        let wanted = DeploymentNode {
            status: DeploymentStatus::Running,
            finished_at: end,
            notes: why,
            ..dep.clone()
        };
        let got = store.get_deployment(dep.id).await.unwrap().unwrap();
        assert_eq!(json(&got), json(&wanted));
        store.delete_environment(early.id).await.unwrap();
        assert!(store.get_environment(early.id).await.unwrap().is_none());
        assert!(
            store.get_deployment(dep.id).await.unwrap().is_none(),
            "its deployments go with it"
        );

        let orphan = DeploymentNode {
            id: Uuid::new_v4(),
            environment_id: early.id,
            ..dep.clone()
        };
        assert!(
            store.create_deployment(&orphan).await.is_err(),
            "a deployment of an unknown environment is refused"
        );

        store.delete_environment(late.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// Deployments: newest first with the total, paged; the matrix gives each
    /// environment its latest deployment and the statuses of its last five.
    pub async fn check_deployment_matrix(store: &dyn GraphStore) {
        let p = a_project("deploy-matrix");
        store.create_project(&p).await.unwrap();
        let prod = EnvironmentNode {
            id: Uuid::new_v4(),
            project_id: p.id,
            name: "prod".to_string(),
            kind: EnvironmentKind::Production,
            url: None,
            description: None,
            config: None,
            created_at: at(1),
        };
        let dev = EnvironmentNode {
            id: Uuid::new_v4(),
            name: "dev".to_string(),
            kind: EnvironmentKind::Dev,
            created_at: at(2),
            ..prod.clone()
        };
        store.create_environment(&prod).await.unwrap();
        store.create_environment(&dev).await.unwrap();

        let statuses = [
            DeploymentStatus::Succeeded,
            DeploymentStatus::Failed,
            DeploymentStatus::Running,
            DeploymentStatus::Succeeded,
            DeploymentStatus::RolledBack,
            DeploymentStatus::Pending,
            DeploymentStatus::Succeeded,
        ];
        let mut made = Vec::new();
        for (i, s) in statuses.iter().enumerate() {
            let d = DeploymentNode {
                id: Uuid::new_v4(),
                environment_id: prod.id,
                version: None,
                commit_sha: None,
                status: *s,
                notes: None,
                created_by: "ci".to_string(),
                started_at: at(100 + i as i64),
                finished_at: None,
            };
            store.create_deployment(&d).await.unwrap();
            made.push(d);
        }

        let (page, total) = store
            .list_environment_deployments(prod.id, 3, 0)
            .await
            .unwrap();
        assert_eq!(total, 7);
        let newest_first: Vec<Uuid> = made.iter().rev().map(|d| d.id).collect();
        assert_eq!(
            ids(&page, |d| d.id),
            newest_first[..3].to_vec(),
            "newest first"
        );
        let (rest, _) = store
            .list_environment_deployments(prod.id, 10, 5)
            .await
            .unwrap();
        assert_eq!(
            ids(&rest, |d| d.id),
            newest_first[5..].to_vec(),
            "offset pages"
        );

        let matrix = store.get_deployment_matrix(p.id).await.unwrap();
        assert_eq!(matrix.len(), 2);
        assert_eq!(
            matrix[0].environment.name, "prod",
            "environments oldest first"
        );
        assert_eq!(matrix[1].environment.name, "dev");
        assert_eq!(
            matrix[0].latest_deployment.as_ref().map(|d| d.id),
            Some(made[6].id)
        );
        assert_eq!(
            matrix[0].recent_statuses,
            statuses.iter().rev().take(5).copied().collect::<Vec<_>>(),
            "the last five statuses, newest first"
        );
        assert!(matrix[1].latest_deployment.is_none());
        assert!(matrix[1].recent_statuses.is_empty());

        store.delete_environment(prod.id).await.unwrap();
        store.delete_environment(dev.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// Milestones: created, read, listed by target date (undated ones first), updated
    /// field by field, filtered by status, and deleted.
    pub async fn check_milestone_lifecycle(store: &dyn GraphStore) {
        let p = a_project("milestone");
        store.create_project(&p).await.unwrap();
        let jalon = |title: &str, target: Option<i64>, created: i64| MilestoneNode {
            id: Uuid::new_v4(),
            title: title.to_string(),
            description: None,
            status: MilestoneStatus::Open,
            target_date: target.map(at),
            closed_at: None,
            created_at: at(created),
            project_id: p.id,
        };
        let later = jalon("later", Some(900), 1);
        let sooner = jalon("sooner", Some(300), 2);
        let undated = jalon("undated", None, 3);
        for j in [&later, &sooner, &undated] {
            store.create_milestone(j).await.unwrap();
        }
        assert_eq!(
            json(&store.get_milestone(later.id).await.unwrap().unwrap()),
            json(&later)
        );

        let listed = store.list_project_milestones(p.id).await.unwrap();
        assert_eq!(
            ids(&listed, |j| j.id),
            vec![undated.id, sooner.id, later.id],
            "target_date ascending, an absent one first"
        );

        // list_milestones_filtered: ORDER BY <field> <dir>, m.id — every sort key,
        // both directions (the stored target_date of an absent one is "").
        for (sort_by, order, want) in [
            (None, "desc", vec![later.id, sooner.id, undated.id]),
            (None, "asc", vec![undated.id, sooner.id, later.id]),
            (Some("title"), "asc", vec![later.id, sooner.id, undated.id]),
            (Some("title"), "desc", vec![undated.id, sooner.id, later.id]),
            (
                Some("created_at"),
                "desc",
                vec![undated.id, sooner.id, later.id],
            ),
            (
                Some("created_at"),
                "asc",
                vec![later.id, sooner.id, undated.id],
            ),
        ] {
            let (page, total) = store
                .list_milestones_filtered(p.id, None, 10, 0, sort_by, order)
                .await
                .unwrap();
            assert_eq!(
                (ids(&page, |j| j.id), total),
                (want, 3),
                "list_milestones_filtered sorted by {sort_by:?} {order}"
            );
        }

        store
            .update_milestone(
                later.id,
                Some(MilestoneStatus::InProgress),
                DateChange::Left,
                DateChange::Left,
                Some("renamed".to_string()),
                None,
            )
            .await
            .unwrap();
        let got = store.get_milestone(later.id).await.unwrap().unwrap();
        assert_eq!(got.status, MilestoneStatus::InProgress);
        assert_eq!(got.title, "renamed");
        assert_eq!(got.target_date, Some(at(900)), "target_date untouched");

        // Its dates are taken away: read back, and in the order of those that have none.
        for (due, ended) in [
            (DateChange::Left, DateChange::To(at(950))),
            (DateChange::Taken, DateChange::Taken),
        ] {
            store
                .update_milestone(later.id, None, due, ended, None, None)
                .await
                .unwrap();
            let got = store.get_milestone(later.id).await.unwrap().unwrap();
            assert_eq!(got.closed_at, ended.new_date());
            assert_eq!(got.target_date.is_some(), due.is_left());
        }
        let all = store.list_project_milestones(p.id).await.unwrap();
        let got = all.iter().find(|it| it.id == later.id).unwrap();
        assert_eq!((got.target_date, got.closed_at), (None, None));
        assert_eq!(got.title, "renamed");

        let (open, total) = store
            .list_milestones_filtered(p.id, Some(vec!["open".to_string()]), 10, 0, None, "desc")
            .await
            .unwrap();
        assert_eq!(total, 2);
        assert_eq!(open.len(), 2);

        store.delete_milestone(later.id).await.unwrap();
        assert!(store.get_milestone(later.id).await.unwrap().is_none());
        store.delete_milestone(sooner.id).await.unwrap();
        store.delete_milestone(undated.id).await.unwrap();

        let ghost = jalon("ghost", None, 4);
        let ghost = MilestoneNode {
            project_id: Uuid::new_v4(),
            ..ghost
        };
        assert!(store.create_milestone(&ghost).await.is_err());
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// `list_projects_filtered`: the search matches the name, the slug and the description
    /// (case-insensitively), the sort is by name by default, and the total counts the matches before the page.
    pub async fn check_project_list_filtered(store: &dyn GraphStore) {
        let tag = Uuid::new_v4();
        let mut a = a_project("filtered-a");
        a.name = format!("filtered {tag} b");
        a.description = Some(format!("Marker {tag}"));
        let mut b = a_project("filtered-b");
        b.name = format!("filtered {tag} a");
        b.description = Some(format!("other {tag}"));
        store.create_project(&a).await.unwrap();
        store.create_project(&b).await.unwrap();

        // Both carry the tag in their description, so the search lists both, sorted by
        // name ascending (`… a` is `b`, `… b` is `a`). The shared instance may hold many
        // projects: the page is the whole set of the tag, so a small page is enough.
        let (all, total) = store
            .list_projects_filtered(Some(&tag.to_string()), 50, 0, Some("name"), "asc")
            .await
            .unwrap();
        assert_eq!(total, 2, "the total counts the matches of the search");
        assert_eq!(ids(&all, |p| p.id), vec![b.id, a.id], "name ascending");
        let (upper, _) = store
            .list_projects_filtered(Some(&format!("MARKER {tag}")), 50, 0, None, "asc")
            .await
            .unwrap();
        assert_eq!(ids(&upper, |p| p.id), vec![a.id], "the match ignores case");
        for words in [format!("FILTERED {tag} B"), a.slug.to_uppercase()] {
            let (named, _) = store
                .list_projects_filtered(Some(&words), 50, 0, None, "asc")
                .await
                .unwrap();
            assert_eq!(ids(&named, |p| p.id), vec![a.id], "{words}");
        }

        // last_synced: an absent one sorts last ascending and first descending.
        store.update_project_synced(a.id).await.unwrap();
        for (order, want) in [("asc", vec![a.id, b.id]), ("desc", vec![b.id, a.id])] {
            let (page, _) = store
                .list_projects_filtered(Some(&tag.to_string()), 50, 0, Some("last_synced"), order)
                .await
                .unwrap();
            assert_eq!(ids(&page, |p| p.id), want, "last_synced {order}");
        }

        store.delete_project(a.id, &a.name).await.unwrap();
        store.delete_project(b.id, &b.name).await.unwrap();
    }

    // ------------------------------------------------------------------
    // The workspace domain (`WorkspaceStore`), on its own.
    //
    // Same discipline as the project checks: they call nothing but the
    // workspace contract and `create_project` / `delete_project` for the
    // projects they attach. Neo4j is the reference; where the obrain adapter
    // is strict (a duplicate slug, a duplicate component name) no check here
    // asserts the Neo4j laxity.
    // ------------------------------------------------------------------

    fn a_ws(label: &str) -> WorkspaceNode {
        let id = Uuid::new_v4();
        WorkspaceNode {
            id,
            name: format!("conformance ws {label} {id}"),
            slug: format!("conformance-ws-{label}-{}", id.simple()),
            description: None,
            created_at: at(0),
            updated_at: None,
            metadata: serde_json::json!({}),
        }
    }

    /// Created workspaces read back identical by id and by slug; an absent one
    /// reads as absent; `updated_at` stays unset until an update sets it.
    pub async fn check_workspace_roundtrip(store: &dyn GraphStore) {
        let mut ws = a_ws("roundtrip");
        ws.description = Some("une description — avec un accent : é".to_string());
        ws.created_at = at(7) + Duration::nanoseconds(123_456_789);
        ws.metadata = serde_json::json!({"lane": "backend", "n": 3});
        store.create_workspace(&ws).await.unwrap();

        let by_id = store.get_workspace(ws.id).await.unwrap().expect("by id");
        assert_eq!(
            serde_json::to_value(&by_id).unwrap(),
            serde_json::to_value(&ws).unwrap()
        );
        let by_slug = store
            .get_workspace_by_slug(&ws.slug)
            .await
            .unwrap()
            .expect("by slug");
        assert_eq!(by_slug.id, ws.id);
        assert!(by_id.updated_at.is_none(), "updated_at unset by create");
        assert!(store.get_workspace(Uuid::new_v4()).await.unwrap().is_none());
        assert!(store
            .get_workspace_by_slug(&format!("conformance-absent-{}", Uuid::new_v4()))
            .await
            .unwrap()
            .is_none());
        store.delete_workspace(ws.id).await.unwrap();
        assert!(store.get_workspace(ws.id).await.unwrap().is_none());
    }

    /// `list_workspaces` is ordered by name then id, ascending, and total: three
    /// workspaces sharing one name come out by id.
    pub async fn check_workspace_list_order(store: &dyn GraphStore) {
        let mut made = Vec::new();
        for _ in 0..3 {
            let mut ws = a_ws("order");
            ws.name = "conformance ws same-name".to_string();
            store.create_workspace(&ws).await.unwrap();
            made.push(ws);
        }
        let mut expected: Vec<Uuid> = made.iter().map(|w| w.id).collect();
        expected.sort();
        let listed: Vec<Uuid> = store
            .list_workspaces()
            .await
            .unwrap()
            .into_iter()
            .map(|w| w.id)
            .filter(|id| expected.contains(id))
            .collect();
        assert_eq!(listed, expected, "name then id, ascending");
        for ws in &made {
            store.delete_workspace(ws.id).await.unwrap();
        }
    }

    /// A slug is validated on update, its uniqueness is checked against the
    /// OTHER workspaces, and a changed slug is the only one that resolves.
    pub async fn check_workspace_slug_rules(store: &dyn GraphStore) {
        let a = a_ws("slug-a");
        let b = a_ws("slug-b");
        store.create_workspace(&a).await.unwrap();
        store.create_workspace(&b).await.unwrap();

        let invalid = store
            .update_workspace(a.id, None, None, None, Some("Bad_Slug".into()))
            .await;
        assert!(invalid.is_err(), "an invalid slug is refused");

        let taken = store
            .update_workspace(a.id, None, None, None, Some(b.slug.clone()))
            .await
            .expect_err("a slug of another workspace is refused");
        assert!(taken.to_string().contains("CONFLICT"), "{taken}");

        let fresh = format!("conformance-ws-renamed-{}", a.id.simple());
        store
            .update_workspace(
                a.id,
                Some("renamed".into()),
                None,
                None,
                Some(fresh.clone()),
            )
            .await
            .unwrap();
        let moved = store
            .get_workspace_by_slug(&fresh)
            .await
            .unwrap()
            .expect("new slug");
        assert_eq!(moved.id, a.id);
        assert_eq!(moved.name, "renamed");
        assert!(moved.updated_at.is_some(), "an update sets updated_at");
        assert!(store
            .get_workspace_by_slug(&a.slug)
            .await
            .unwrap()
            .is_none());

        // Keeping one's own slug is not a conflict.
        store
            .update_workspace(a.id, None, Some("again".into()), None, Some(fresh.clone()))
            .await
            .unwrap();
        store.delete_workspace(a.id).await.unwrap();
        store.delete_workspace(b.id).await.unwrap();
    }

    /// Membership is a set: adding twice counts once, removing takes it away,
    /// an unknown project is a silent no-op, and deleting the workspace keeps
    /// the projects.
    pub async fn check_workspace_membership(store: &dyn GraphStore) {
        let ws = a_ws("members");
        let p = a_project("member-p");
        let q = a_project("member-q");
        store.create_workspace(&ws).await.unwrap();
        store.create_project(&p).await.unwrap();
        store.create_project(&q).await.unwrap();

        store.add_project_to_workspace(ws.id, p.id).await.unwrap();
        store.add_project_to_workspace(ws.id, p.id).await.unwrap();
        store
            .add_project_to_workspace(ws.id, Uuid::new_v4())
            .await
            .unwrap();
        let listed = store.list_workspace_projects(ws.id).await.unwrap();
        assert_eq!(listed.iter().map(|x| x.id).collect::<Vec<_>>(), vec![p.id]);
        assert_eq!(
            store
                .get_project_workspace(p.id)
                .await
                .unwrap()
                .map(|w| w.id),
            Some(ws.id)
        );

        store
            .remove_project_from_workspace(ws.id, p.id)
            .await
            .unwrap();
        assert!(store
            .list_workspace_projects(ws.id)
            .await
            .unwrap()
            .is_empty());
        assert!(store.get_project_workspace(p.id).await.unwrap().is_none());

        store.add_project_to_workspace(ws.id, q.id).await.unwrap();
        store.delete_workspace(ws.id).await.unwrap();
        assert!(
            store.get_project(q.id).await.unwrap().is_some(),
            "the project survives"
        );
        assert!(store.get_project_workspace(q.id).await.unwrap().is_none());
        store.delete_project(p.id, &p.name).await.unwrap();
        store.delete_project(q.id, &q.name).await.unwrap();
    }

    /// Milestones: ordered by target date (absent first), then title, then id;
    /// the status filter pages with a total; an update answers whether the id
    /// exists; a milestone under an absent workspace is not created.
    pub async fn check_workspace_milestones(store: &dyn GraphStore) {
        let ws = a_ws("milestones");
        store.create_workspace(&ws).await.unwrap();
        let mk = |title: &str, day: Option<i64>, status: MilestoneStatus| WorkspaceMilestoneNode {
            id: Uuid::new_v4(),
            workspace_id: ws.id,
            title: title.to_string(),
            description: Some(format!("about {title}")),
            status,
            target_date: day.map(at),
            closed_at: None,
            created_at: at(1),
            tags: vec!["t".into()],
        };
        let late = mk("late", Some(900), MilestoneStatus::Open);
        let soon = mk("soon", Some(100), MilestoneStatus::Completed);
        let undated = mk("undated", None, MilestoneStatus::Open);
        for m in [&late, &soon, &undated] {
            store.create_workspace_milestone(m).await.unwrap();
        }

        let order: Vec<Uuid> = store
            .list_workspace_milestones(ws.id)
            .await
            .unwrap()
            .into_iter()
            .map(|m| m.id)
            .collect();
        assert_eq!(
            order,
            vec![undated.id, soon.id, late.id],
            "target date, absent first"
        );

        let (page, total) = store
            .list_workspace_milestones_filtered(ws.id, Some("open"), 1, 0)
            .await
            .unwrap();
        assert_eq!(total, 2, "two open milestones");
        assert_eq!(page.len(), 1);
        assert_eq!(page[0].id, undated.id);
        let (page, total) = store
            .list_workspace_milestones_filtered(ws.id, Some("open"), 10, 1)
            .await
            .unwrap();
        assert_eq!((total, page.len()), (2, 1));
        assert_eq!(page[0].id, late.id);

        assert!(store
            .update_workspace_milestone(
                soon.id,
                Some("sooner".into()),
                None,
                Some(MilestoneStatus::InProgress),
                DateChange::Left,
                DateChange::Left
            )
            .await
            .unwrap());
        let read = store
            .get_workspace_milestone(soon.id)
            .await
            .unwrap()
            .expect("updated");
        assert_eq!(read.title, "sooner");
        assert_eq!(read.status, MilestoneStatus::InProgress);
        assert!(read.target_date.is_some(), "target_date untouched");
        assert!(store
            .update_workspace_milestone(
                soon.id,
                None,
                None,
                None,
                DateChange::Taken,
                DateChange::To(at(900))
            )
            .await
            .unwrap());
        let read = store.get_workspace_milestone(soon.id).await.unwrap();
        let read = read.expect("updated");
        assert_eq!((read.target_date, read.closed_at), (None, Some(at(900))));
        assert!(store
            .update_workspace_milestone(
                soon.id,
                None,
                None,
                None,
                DateChange::Left,
                DateChange::Taken
            )
            .await
            .unwrap());
        let read = store.get_workspace_milestone(soon.id).await.unwrap();
        assert_eq!(read.expect("updated").closed_at, None);
        assert!(!store
            .update_workspace_milestone(
                Uuid::new_v4(),
                Some("x".into()),
                None,
                None,
                DateChange::Left,
                DateChange::Left
            )
            .await
            .unwrap());

        let orphan = WorkspaceMilestoneNode {
            workspace_id: Uuid::new_v4(),
            ..mk("orphan", None, MilestoneStatus::Open)
        };
        store.create_workspace_milestone(&orphan).await.unwrap();
        assert!(store
            .get_workspace_milestone(orphan.id)
            .await
            .unwrap()
            .is_none());

        store.delete_workspace_milestone(late.id).await.unwrap();
        assert!(store
            .get_workspace_milestone(late.id)
            .await
            .unwrap()
            .is_none());
        store.delete_workspace(ws.id).await.unwrap();
        assert!(
            store
                .get_workspace_milestone(undated.id)
                .await
                .unwrap()
                .is_none(),
            "cascade"
        );
    }

    /// Resources: listed by name then id per workspace; a project implementing
    /// or using one is listed by it; deleting it removes the links.
    pub async fn check_workspace_resources(store: &dyn GraphStore) {
        let ws = a_ws("resources");
        let p = a_project("resource-user");
        store.create_workspace(&ws).await.unwrap();
        store.create_project(&p).await.unwrap();
        let mk = |name: &str| ResourceNode {
            id: Uuid::new_v4(),
            workspace_id: Some(ws.id),
            project_id: None,
            name: name.to_string(),
            resource_type: ResourceType::ApiContract,
            file_path: format!("specs/{name}.yaml"),
            url: None,
            format: None,
            version: Some("1".into()),
            description: None,
            created_at: at(2),
            updated_at: None,
            metadata: serde_json::json!({}),
        };
        let beta = mk("beta");
        let alpha = mk("alpha");
        store.create_resource(&beta).await.unwrap();
        store.create_resource(&alpha).await.unwrap();

        let names: Vec<String> = store
            .list_workspace_resources(ws.id)
            .await
            .unwrap()
            .into_iter()
            .map(|r| r.name)
            .collect();
        assert_eq!(names, vec!["alpha", "beta"]);

        store
            .link_project_implements_resource(p.id, alpha.id)
            .await
            .unwrap();
        store
            .link_project_uses_resource(p.id, alpha.id)
            .await
            .unwrap();
        assert_eq!(
            store
                .get_resource_implementers(alpha.id)
                .await
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            store.get_resource_consumers(alpha.id).await.unwrap().len(),
            1
        );
        assert!(store
            .get_resource_consumers(beta.id)
            .await
            .unwrap()
            .is_empty());

        assert!(store
            .update_resource(alpha.id, None, None, None, Some("2".into()), None)
            .await
            .unwrap());
        assert_eq!(
            store
                .get_resource(alpha.id)
                .await
                .unwrap()
                .unwrap()
                .version
                .as_deref(),
            Some("2")
        );
        assert!(!store
            .update_resource(Uuid::new_v4(), None, None, None, None, None)
            .await
            .unwrap());

        store.delete_resource(alpha.id).await.unwrap();
        assert!(store.get_resource(alpha.id).await.unwrap().is_none());
        assert!(store
            .get_resource_implementers(alpha.id)
            .await
            .unwrap()
            .is_empty());
        store.delete_workspace(ws.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// Components: upsert is keyed by (workspace, name) and returns the same id
    /// on the second call; dependencies and mappings show in the topology with
    /// their protocol and flag; deleting a component detaches it.
    pub async fn check_workspace_components(store: &dyn GraphStore) {
        let ws = a_ws("components");
        let p = a_project("component-home");
        store.create_workspace(&ws).await.unwrap();
        store.create_project(&p).await.unwrap();
        let api = store
            .upsert_derived_component(DerivedComponentWrite {
                workspace_id: ws.id,
                name: "api".into(),
                component_type: ComponentType::Service,
                description: Some("the api".into()),
                runtime: Some("rust".into()),
                tags: vec!["core".into()],
                config: serde_json::json!({"port": 8080}),
            })
            .await
            .unwrap();
        let again = store
            .upsert_derived_component(DerivedComponentWrite {
                workspace_id: ws.id,
                name: "api".into(),
                component_type: ComponentType::Service,
                description: None,
                runtime: None,
                tags: vec![],
                config: serde_json::json!({"port": 9090}),
            })
            .await
            .unwrap();
        assert_eq!(again, api, "upsert is keyed by (workspace, name)");
        let kept = store.get_component(api).await.unwrap().expect("api");
        assert_eq!(
            kept.description.as_deref(),
            Some("the api"),
            "an absent description keeps the stored one"
        );
        assert_eq!(
            kept.runtime.as_deref(),
            Some("rust"),
            "an empty runtime keeps the stored one"
        );
        assert_eq!(
            kept.tags,
            vec!["core".to_string()],
            "tags kept when present"
        );
        assert_eq!(
            kept.config,
            serde_json::json!({"port": 9090}),
            "config always replaced"
        );

        let db = store
            .upsert_derived_component(DerivedComponentWrite {
                workspace_id: ws.id,
                name: "db".into(),
                component_type: ComponentType::Database,
                description: None,
                runtime: None,
                tags: vec![],
                config: serde_json::json!({}),
            })
            .await
            .unwrap();
        store
            .add_component_dependency(api, db, Some("sql".into()), false)
            .await
            .unwrap();
        store.map_component_to_project(api, p.id).await.unwrap();

        let topo = store.get_workspace_topology(ws.id).await.unwrap();
        let (_, project_name, deps) = topo
            .iter()
            .find(|(c, _, _)| c.id == api)
            .expect("api in the topology");
        assert_eq!(project_name.as_deref(), Some(p.name.as_str()));
        assert_eq!(deps.len(), 1);
        assert_eq!(
            (deps[0].to_id, deps[0].protocol.as_deref(), deps[0].required),
            (db, Some("sql"), false)
        );
        let (_, none, _) = topo
            .iter()
            .find(|(c, _, _)| c.id == db)
            .expect("db in the topology");
        assert!(none.is_none(), "an unmapped component has no project");

        store.remove_component_dependency(api, db).await.unwrap();
        let topo = store.get_workspace_topology(ws.id).await.unwrap();
        assert!(
            topo.iter().all(|(_, _, d)| d.is_empty()),
            "dependency removed"
        );

        assert!(store
            .update_component(
                db,
                ComponentUpdate {
                    name: Some("database".into()),
                    ..Default::default()
                }
            )
            .await
            .unwrap());
        assert_eq!(store.list_components(ws.id).await.unwrap().len(), 2);
        // The (workspace, name) identity follows the rename: the new name finds
        // the component, the old one is free and creates another.
        let derived = |name: &str| DerivedComponentWrite {
            workspace_id: ws.id,
            name: name.into(),
            component_type: ComponentType::Database,
            description: None,
            runtime: None,
            tags: vec![],
            config: serde_json::json!({}),
        };
        assert_eq!(
            store
                .upsert_derived_component(derived("database"))
                .await
                .unwrap(),
            db,
            "the renamed component is found by its new name"
        );
        let fresh = store.upsert_derived_component(derived("db")).await.unwrap();
        assert_ne!(fresh, db, "the old name no longer finds it");
        assert_eq!(store.list_components(ws.id).await.unwrap().len(), 3);
        store.delete_component(fresh).await.unwrap();

        // Nothing keeps a name for one component: a second "api" is another one, by creation or by renaming. A derivation
        // refreshes both, and what becomes of one leaves the other as it is.
        let kept = store.get_component(api).await.unwrap().expect("api");
        let second = ComponentNode {
            id: Uuid::new_v4(),
            ..kept.clone()
        };
        store.create_component(&second).await.unwrap();
        let named = |name: &str| ComponentUpdate {
            name: Some(name.into()),
            ..Default::default()
        };
        assert!(store.update_component(db, named("api")).await.unwrap());
        let all = store.list_components(ws.id).await.unwrap();
        assert!(all.len() == 3 && all.iter().all(|c| c.name == "api"));
        let found = store.upsert_derived_component(derived("api")).await;
        assert!([api, second.id, db].contains(&found.unwrap()));
        let all = store.list_components(ws.id).await.unwrap();
        assert_eq!(all.len(), 3, "it creates no fourth");
        assert!(all.iter().all(|c| c.config == serde_json::json!({})));
        store.delete_component(second.id).await.unwrap();
        assert!(store.update_component(db, named("db")).await.unwrap());
        let found = store.upsert_derived_component(derived("api")).await;
        assert_eq!(found.unwrap(), api, "the one that still has this name");

        store.delete_component(api).await.unwrap();
        assert!(store.get_component(api).await.unwrap().is_none());
        store.delete_workspace(ws.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    // ------------------------------------------------------------------
    // The note domain (NoteStore, the ported part). Each check works on fresh
    // ids and deletes what it created. Neo4j is the reference.
    // ------------------------------------------------------------------

    /// A note with a project: every field the write path stores is set to a
    /// value that is not the default, so a lossy round-trip shows.
    pub async fn check_note_roundtrip(store: &dyn GraphStore) {
        let p = a_project("note-rt");
        store.create_project(&p).await.unwrap();
        let mut n = a_note(Some(p.id), "une note « avec accents » et\nun saut de ligne");
        n.importance = NoteImportance::High;
        n.tags = vec!["alpha".into(), "beta".into()];
        n.confidence = Some(0.25);
        n.staleness_score = 0.5;
        n.valid_from = Some(Utc.with_ymd_and_hms(2026, 1, 2, 3, 4, 5).unwrap());
        n.scope = NoteScope::File("src/lib.rs".into());
        store.create_note(&n).await.unwrap();
        let got = store
            .get_note(n.id)
            .await
            .unwrap()
            .expect("the note reads back");
        assert_eq!(got.id, n.id);
        assert_eq!(got.project_id, Some(p.id));
        assert_eq!(got.content, n.content);
        assert_eq!(got.importance, NoteImportance::High);
        assert_eq!(got.status, n.status);
        assert_eq!(got.tags, n.tags);
        assert_eq!(got.confidence, Some(0.25));
        assert!((got.staleness_score - 0.5).abs() < 1e-12);
        assert_eq!(got.valid_from, n.valid_from);
        assert_eq!(got.scope, NoteScope::File("src/lib.rs".into()));
        assert_eq!(got.created_at, n.created_at);
        assert_eq!(got.created_by, n.created_by);
        assert!(store.get_note(Uuid::new_v4()).await.unwrap().is_none());
        store.delete_note(n.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// Update, rescope (both ways), delete, and the absent-note answers.
    pub async fn check_note_update_rescope_delete(store: &dyn GraphStore) {
        let p = a_project("note-urd");
        store.create_project(&p).await.unwrap();
        let n = a_note(None, "orpheline");
        store.create_note(&n).await.unwrap();
        // Global until rescoped (no global listing: a shared Neo4j may hold legacy notes).
        assert_eq!(
            store.get_note(n.id).await.unwrap().unwrap().project_id,
            None
        );
        store.rescope_note(n.id, Some(p.id)).await.unwrap();
        let (dans_p, total) = store
            .list_notes(Some(p.id), None, &NoteFilters::default())
            .await
            .unwrap();
        assert!(dans_p.iter().any(|x| x.id == n.id) && total >= 1);
        store.rescope_note(n.id, None).await.unwrap();
        assert_eq!(
            store.get_note(n.id).await.unwrap().unwrap().project_id,
            None
        );
        let u = store
            .update_note(
                n.id,
                Some("nouveau contenu".into()),
                Some(NoteImportance::Critical),
                Some(NoteStatus::NeedsReview),
                Some(vec!["t".into()]),
                Some(1.0),
            )
            .await
            .unwrap()
            .expect("the note is updated");
        assert_eq!(u.content, "nouveau contenu");
        assert_eq!(u.importance, NoteImportance::Critical);
        assert_eq!(u.status, NoteStatus::NeedsReview);
        assert_eq!(u.tags, vec!["t".to_string()]);
        assert_eq!(u.staleness_score, 1.0, "a whole number is still a score");
        assert!(store
            .update_note(Uuid::new_v4(), Some("x".into()), None, None, None, None)
            .await
            .unwrap()
            .is_none());
        assert!(store.delete_note(n.id).await.unwrap());
        assert!(!store.delete_note(n.id).await.unwrap());
        assert!(store.get_note(n.id).await.unwrap().is_none());
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// Sort by a field, a total order (id breaks ties), and paging over a tie.
    pub async fn check_note_list_order_and_paging(store: &dyn GraphStore) {
        let p = a_project("note-list");
        store.create_project(&p).await.unwrap();
        let mut ids = Vec::new();
        for (k, s) in [0.3, 0.1, 0.3, 0.9, 0.5].iter().enumerate() {
            let mut n = a_note(Some(p.id), &format!("note {k}"));
            n.staleness_score = *s;
            store.create_note(&n).await.unwrap();
            ids.push(n.id);
        }
        let f = NoteFilters {
            sort_by: Some("staleness_score".into()),
            sort_order: Some("asc".into()),
            ..Default::default()
        };
        let (liste, total) = store.list_notes(Some(p.id), None, &f).await.unwrap();
        assert_eq!(total, 5);
        let scores: Vec<f64> = liste.iter().map(|n| n.staleness_score).collect();
        assert_eq!(scores, vec![0.1, 0.3, 0.3, 0.5, 0.9]);
        // Ties on 0.3 are ordered by id: the page boundary does not move.
        let tie: Vec<Uuid> = liste
            .iter()
            .filter(|n| n.staleness_score == 0.3)
            .map(|n| n.id)
            .collect();
        let mut tie_sorted = tie.clone();
        tie_sorted.sort();
        assert_eq!(tie, tie_sorted);
        let page = |offset: i64| NoteFilters {
            sort_by: Some("staleness_score".into()),
            sort_order: Some("asc".into()),
            limit: Some(2),
            offset: Some(offset),
            ..Default::default()
        };
        let (p1, _) = store.list_notes(Some(p.id), None, &page(0)).await.unwrap();
        let (p2, _) = store.list_notes(Some(p.id), None, &page(2)).await.unwrap();
        let joined: Vec<Uuid> = p1.iter().chain(p2.iter()).map(|n| n.id).collect();
        assert_eq!(
            joined,
            liste.iter().take(4).map(|n| n.id).collect::<Vec<_>>()
        );
        for id in ids {
            store.delete_note(id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// Links to a project and to a note: created, read back with their hashes,
    /// updated in place (MERGE), removed; a link to an absent target is a no-op.
    pub async fn check_note_entity_links(store: &dyn GraphStore) {
        let p = a_project("note-links");
        store.create_project(&p).await.unwrap();
        let n = a_note(Some(p.id), "lie au projet");
        let m = a_note(Some(p.id), "lie à une note");
        store.create_note(&n).await.unwrap();
        store.create_note(&m).await.unwrap();
        store
            .link_note_to_entity(
                n.id,
                &EntityType::Project,
                &p.id.to_string(),
                Some("sig"),
                None,
            )
            .await
            .unwrap();
        let for_p = store
            .get_notes_for_entity(&EntityType::Project, &p.id.to_string())
            .await
            .unwrap();
        assert_eq!(ids(&for_p, |x| x.id), vec![n.id]);
        // Updated in place: one link, new hash.
        store
            .link_note_to_entity(
                n.id,
                &EntityType::Project,
                &p.id.to_string(),
                Some("sig2"),
                Some("body"),
            )
            .await
            .unwrap();
        let anchors = store.get_note_anchors(n.id).await.unwrap();
        assert_eq!(anchors.len(), 1, "MERGE: one edge per pair");
        assert_eq!(anchors[0].signature_hash.as_deref(), Some("sig2"));
        assert_eq!(anchors[0].body_hash.as_deref(), Some("body"));
        assert!(anchors[0].is_valid);
        store
            .link_note_to_entity(n.id, &EntityType::Note, &m.id.to_string(), None, None)
            .await
            .unwrap();
        let for_m = store
            .get_notes_for_entity(&EntityType::Note, &m.id.to_string())
            .await
            .unwrap();
        assert_eq!(ids(&for_m, |x| x.id), vec![n.id]);
        // An absent target: no edge, no error (Neo4j's MATCH finds nothing).
        store
            .link_note_to_entity(
                n.id,
                &EntityType::Project,
                &Uuid::new_v4().to_string(),
                None,
                None,
            )
            .await
            .unwrap();
        assert_eq!(store.get_note_anchors(n.id).await.unwrap().len(), 2);
        store
            .unlink_note_from_entity(n.id, &EntityType::Note, &m.id.to_string())
            .await
            .unwrap();
        assert!(store
            .get_notes_for_entity(&EntityType::Note, &m.id.to_string())
            .await
            .unwrap()
            .is_empty());
        store.delete_note(n.id).await.unwrap();
        store.delete_note(m.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// Supersession archives the old note, names its successor, and a
    /// confirmation does not resurrect it; confirming the successor makes it active.
    pub async fn check_note_supersede_and_confirm(store: &dyn GraphStore) {
        let p = a_project("note-supersede");
        store.create_project(&p).await.unwrap();
        let old = a_note(Some(p.id), "ancienne");
        let new = a_note(Some(p.id), "nouvelle");
        store.create_note(&old).await.unwrap();
        store.create_note(&new).await.unwrap();
        store.supersede_note(old.id, new.id).await.unwrap();
        let o = store.get_note(old.id).await.unwrap().unwrap();
        let w = store.get_note(new.id).await.unwrap().unwrap();
        assert_eq!(o.status, NoteStatus::Archived);
        assert_eq!(o.superseded_by, Some(new.id));
        assert_eq!(w.supersedes, Some(old.id));
        let c = store.confirm_note(old.id, "alice").await.unwrap().unwrap();
        assert_eq!(
            c.status,
            NoteStatus::Archived,
            "a superseded note is not resurrected"
        );
        assert_eq!(c.human_confirmed_by.as_deref(), Some("alice"));
        assert_eq!(c.staleness_score, 0.0);
        let cw = store
            .confirm_note(new.id, "system/heuristic")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(cw.status, NoteStatus::Active);
        assert_eq!(cw.human_confirmed_by, None, "a heuristic never signs");
        assert_eq!(cw.staleness_score, 0.0);
        assert!(store
            .confirm_note(Uuid::new_v4(), "alice")
            .await
            .unwrap()
            .is_none());
        store.delete_note(old.id).await.unwrap();
        store.delete_note(new.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// The review queue: only `stale` and `needs_review` notes of the project.
    pub async fn check_note_needing_review(store: &dyn GraphStore) {
        let p = a_project("note-review");
        store.create_project(&p).await.unwrap();
        let mut a = a_note(Some(p.id), "stale");
        a.status = NoteStatus::Stale;
        let mut b = a_note(Some(p.id), "active");
        b.status = NoteStatus::Active;
        let mut c = a_note(Some(p.id), "review");
        c.status = NoteStatus::NeedsReview;
        for n in [&a, &b, &c] {
            store.create_note(n).await.unwrap();
        }
        let liste = store
            .get_notes_needing_review(Some(p.id), None)
            .await
            .unwrap();
        let mut got = ids(&liste, |x| x.id);
        got.sort();
        let mut want = vec![a.id, c.id];
        want.sort();
        assert_eq!(got, want);
        for n in [a, b, c] {
            store.delete_note(n.id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// What matters most comes first wherever a list of notes says so: whoever keeps a few of them keeps those. By their
    /// words, the critical ones would come last.
    pub async fn check_the_most_important_notes_come_first(store: &dyn GraphStore) {
        use NoteImportance::{Critical, High, Low, Medium};
        let p = a_project("note-importance");
        store.create_project(&p).await.unwrap();
        let project = p.id.to_string();
        let mut notes = vec![];
        for importance in [High, Low, Critical, Medium] {
            let mut note = a_note(Some(p.id), "worth something");
            (note.importance, note.status) = (importance, NoteStatus::NeedsReview);
            store.create_note(&note).await.unwrap();
            store
                .link_note_to_entity(note.id, &EntityType::Project, &project, None, None)
                .await
                .unwrap();
            notes.push(note.id);
        }
        let worth = |found: &[Note]| found.iter().map(|n| n.importance).collect::<Vec<_>>();
        let best_first = [Critical, High, Medium, Low];
        let of_project = store.get_notes_for_entity(&EntityType::Project, &project);
        assert_eq!(worth(&of_project.await.unwrap()), best_first);
        let to_review = store.get_notes_needing_review(Some(p.id), None);
        assert_eq!(worth(&to_review.await.unwrap()), best_first);
        for (order, expected) in [("desc", best_first), ("asc", [Low, Medium, High, Critical])] {
            let by_importance = NoteFilters {
                sort_by: Some("importance".into()),
                sort_order: Some(order.into()),
                ..Default::default()
            };
            let listed = store.list_notes(Some(p.id), None, &by_importance).await;
            assert_eq!(worth(&listed.unwrap().0), expected, "{order}");
        }
        for id in notes {
            store.delete_note(id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.ok();
    }

    // ------------------------------------------------------------------
    // Plans: the core the obrain backend ports (`plan_checks!`).
    // ------------------------------------------------------------------

    /// `ORDER BY p.priority DESC, p.created_at DESC, p.id DESC`.
    fn plan_order(a: &PlanNode, b: &PlanNode) -> std::cmp::Ordering {
        b.priority
            .cmp(&a.priority)
            .then_with(|| b.created_at.cmp(&a.created_at))
            .then_with(|| b.id.cmp(&a.id))
    }

    /// The lists of a project's plans: only the project's, only the active ones
    /// where the contract says so, in the total order `priority DESC, created_at
    /// DESC, id DESC` (ties on the priority AND on `created_at`), the status filter
    /// as Neo4j normalises it (`in_progress` and `Draft` match, an unknown value
    /// matches nothing), and the pagination with its total counted before the page.
    pub async fn check_plan_project_lists(store: &dyn GraphStore) {
        let p = a_project("plan-lists");
        let q = a_project("plan-lists-other");
        store.create_project(&p).await.unwrap();
        store.create_project(&q).await.unwrap();

        let with = |title: &str, priority: i32, t: i64, status: PlanStatus| {
            let mut x = a_plan(p.id, title, priority, at(t));
            x.status = status;
            x
        };
        // Inserted in an order that is none of the expected orders.
        let e = with("e", 1, 0, PlanStatus::Cancelled);
        let a = with("a", 5, 10, PlanStatus::Draft);
        let d = with("d", 9, 0, PlanStatus::Completed);
        let b = with("b", 5, 10, PlanStatus::InProgress);
        let c = with("c", 5, 20, PlanStatus::Approved);
        let mut other = a_plan(q.id, "other", 3, at(5));
        other.status = PlanStatus::Draft;
        for x in [&e, &a, &d, &b, &c, &other] {
            store.create_plan(x).await.unwrap();
        }

        let mut all = vec![a.clone(), b.clone(), c.clone(), d.clone(), e.clone()];
        all.sort_by(plan_order);
        let active: Vec<Uuid> = all
            .iter()
            .filter(|x| {
                matches!(
                    x.status,
                    PlanStatus::Draft | PlanStatus::Approved | PlanStatus::InProgress
                )
            })
            .map(|x| x.id)
            .collect();
        assert_eq!(active.len(), 3);

        assert_eq!(
            ids(&store.list_project_plans(p.id).await.unwrap(), |x| x.id),
            active,
            "list_project_plans: the active plans of the project, priority DESC, created_at DESC, id DESC"
        );
        assert_eq!(store.count_project_plans(p.id).await.unwrap(), 3);
        assert_eq!(
            ids(&store.list_project_plans(q.id).await.unwrap(), |x| x.id),
            vec![other.id]
        );
        assert!(store
            .list_project_plans(Uuid::new_v4())
            .await
            .unwrap()
            .is_empty());
        assert_eq!(store.count_project_plans(Uuid::new_v4()).await.unwrap(), 0);

        let ours: HashSet<Uuid> = [a.id, b.id, c.id, d.id, e.id, other.id].into();
        let mut expected_active: Vec<PlanNode> =
            vec![a.clone(), b.clone(), c.clone(), other.clone()];
        expected_active.sort_by(plan_order);
        let listed: Vec<Uuid> = store
            .list_active_plans()
            .await
            .unwrap()
            .into_iter()
            .map(|x| x.id)
            .filter(|id| ours.contains(id))
            .collect();
        assert_eq!(
            listed,
            ids(&expected_active, |x| x.id),
            "list_active_plans: every project's active plans, in the same order"
        );

        let (page, total) = store
            .list_plans_for_project(p.id, None, 10, 0)
            .await
            .unwrap();
        assert_eq!(
            (ids(&page, |x| x.id), total),
            (ids(&all, |x| x.id), 5),
            "list_plans_for_project without a filter: every status, the same order"
        );
        let (page, total) = store
            .list_plans_for_project(p.id, None, 2, 1)
            .await
            .unwrap();
        assert_eq!(
            (ids(&page, |x| x.id), total),
            (ids(&all[1..3], |x| x.id), 5),
            "SKIP 1 LIMIT 2, the total counted before the page"
        );
        let filter = vec![
            "in_progress".to_string(),
            "Draft".to_string(),
            "inconnu".to_string(),
        ];
        let mut drafted = vec![a.clone(), b.clone()];
        drafted.sort_by(plan_order);
        let (page, total) = store
            .list_plans_for_project(p.id, Some(filter), 10, 0)
            .await
            .unwrap();
        assert_eq!(
            (ids(&page, |x| x.id), total),
            (ids(&drafted, |x| x.id), 2),
            "the filter: in_progress and Draft match, an unknown value matches nothing"
        );
        let (page, total) = store
            .list_plans_for_project(Uuid::new_v4(), None, 10, 0)
            .await
            .unwrap();
        assert!(page.is_empty() && total == 0);

        for x in [&e, &a, &d, &b, &c, &other] {
            store.delete_plan(x.id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.ok();
        store.delete_project(q.id, &q.name).await.ok();
    }

    /// A plan reads back as written; an update and a status change are read back;
    /// on an absent plan they are silent no-ops; a deleted plan is gone, and
    /// deleting it again is not an error.
    pub async fn check_plan_update_and_delete(store: &dyn GraphStore) {
        let p = a_project("plan-update");
        store.create_project(&p).await.unwrap();
        let x = a_plan(p.id, "before", 2, at(0));
        store.create_plan(&x).await.unwrap();
        let back = store.get_plan(x.id).await.unwrap().expect("read by id");
        assert_eq!(
            serde_json::to_value(&back).unwrap(),
            serde_json::to_value(&x).unwrap(),
            "the plan reads back identical"
        );

        store
            .update_plan(
                x.id,
                &project_orchestrator::plan::models::UpdatePlanRequest {
                    title: Some("after".to_string()),
                    description: None,
                    priority: Some(7),
                },
            )
            .await
            .unwrap();
        store
            .update_plan_status(x.id, PlanStatus::InProgress)
            .await
            .unwrap();
        let back = store.get_plan(x.id).await.unwrap().unwrap();
        assert_eq!(
            (
                back.title.as_str(),
                back.description.as_str(),
                back.priority,
                back.status
            ),
            ("after", "conformance plan", 7, PlanStatus::InProgress)
        );

        let absent = Uuid::new_v4();
        store
            .update_plan_status(absent, PlanStatus::Completed)
            .await
            .unwrap();
        store
            .update_plan(
                absent,
                &project_orchestrator::plan::models::UpdatePlanRequest {
                    title: Some("x".to_string()),
                    description: None,
                    priority: None,
                },
            )
            .await
            .unwrap();
        assert!(store.get_plan(absent).await.unwrap().is_none());

        store.delete_plan(x.id).await.unwrap();
        assert!(store.get_plan(x.id).await.unwrap().is_none());
        assert_eq!(store.count_project_plans(p.id).await.unwrap(), 0);
        store.delete_plan(x.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.ok();
    }

    // ------------------------------------------------------------------
    // Auth: users, refresh tokens, MCP tokens (`AuthStore`). Neo4j has no user
    // delete in the trait: users are left behind, under fresh emails and ids.
    // ------------------------------------------------------------------

    fn a_user(
        provider: project_orchestrator::neo4j::models::AuthProvider,
        label: &str,
        created_at: DateTime<Utc>,
    ) -> project_orchestrator::neo4j::models::UserNode {
        use project_orchestrator::neo4j::models::{AuthProvider, UserNode};
        let id = Uuid::new_v4();
        let oidc = provider == AuthProvider::Oidc;
        UserNode {
            id,
            email: format!("conformance-{label}-{id}@example.test"),
            name: format!("conformance {label}"),
            picture_url: None,
            auth_provider: provider,
            external_id: oidc.then(|| format!("sub-{id}")),
            password_hash: (!oidc).then(|| format!("hash-{id}")),
            created_at,
            last_login_at: created_at,
        }
    }

    /// The MERGE keys: a password user merges on (provider, email) and never has
    /// its hash rewritten; an OIDC user merges on (provider, external_id) and its
    /// email follows the provider. Every lookup finds the merged user; the id a
    /// second upsert offers never becomes a user.
    pub async fn check_auth_user_merge(store: &dyn GraphStore) {
        use project_orchestrator::neo4j::models::AuthProvider;
        let p = a_user(AuthProvider::Password, "merge-pw", at(0));
        let created = store.upsert_user(&p).await.unwrap();
        assert_eq!(created.id, p.id);
        let mut again = a_user(AuthProvider::Password, "merge-pw-2", at(5));
        again.email = p.email.clone();
        again.name = "renamed".to_string();
        let merged = store.upsert_user(&again).await.unwrap();
        assert_eq!(merged.id, p.id, "the password MERGE keeps the stored id");
        assert_eq!(merged.name, "renamed", "ON MATCH refreshes the name");
        assert_eq!(
            merged.password_hash, p.password_hash,
            "ON MATCH never rewrites the password hash"
        );
        assert!(store.get_user_by_id(again.id).await.unwrap().is_none());
        let by_key = store
            .get_user_by_email_and_provider(&p.email, "password")
            .await
            .unwrap()
            .expect("found by (email, provider)");
        assert_eq!(by_key.id, p.id);
        assert_eq!(by_key.password_hash, p.password_hash);
        assert!(store
            .get_user_by_email_and_provider(&p.email, "oidc")
            .await
            .unwrap()
            .is_none());

        let email = format!("opened-{}@example.test", Uuid::new_v4());
        let opened = store.create_password_user(&email, "opened", "its hash");
        let opened = opened.await.unwrap();
        assert_eq!((&*opened.email, &*opened.name), (&*email, "opened"));
        assert_eq!(opened.password_hash.as_deref(), Some("its hash"));
        let read = store.get_user_by_email_and_provider(&email, "password");
        assert_eq!(read.await.unwrap().map(|u| u.id), Some(opened.id));

        let o = a_user(AuthProvider::Oidc, "merge-oidc", at(0));
        store.upsert_user(&o).await.unwrap();
        let mut login = a_user(AuthProvider::Oidc, "merge-oidc-2", at(5));
        login.external_id = o.external_id.clone();
        login.name = "from the provider".to_string();
        let merged = store.upsert_user(&login).await.unwrap();
        assert_eq!(merged.id, o.id, "the OIDC MERGE keeps the stored id");
        assert_eq!(merged.email, login.email, "the email follows the provider");
        assert_eq!(merged.name, "from the provider");
        let by_sub = store
            .get_user_by_provider_id("oidc", o.external_id.as_deref().unwrap())
            .await
            .unwrap()
            .expect("found by (provider, external_id)");
        assert_eq!(by_sub.id, o.id);
        assert_eq!(by_sub.email, login.email);
        assert!(
            store.get_user_by_email(&o.email).await.unwrap().is_none(),
            "the old email no longer finds the user"
        );
        assert_eq!(
            store
                .get_user_by_email(&login.email)
                .await
                .unwrap()
                .map(|u| u.id),
            Some(o.id)
        );

        let mut sans_sub = a_user(AuthProvider::Oidc, "merge-nosub", at(0));
        sans_sub.external_id = None;
        let err = store.upsert_user(&sans_sub).await.unwrap_err();
        assert!(err.to_string().contains("external_id"), "{err}");
        assert!(store.get_user_by_id(sans_sub.id).await.unwrap().is_none());
    }

    /// `list_users`: newest `created_at` first, then id descending.
    pub async fn check_auth_list_users_order(store: &dyn GraphStore) {
        use project_orchestrator::neo4j::models::AuthProvider;
        let mut mine = Vec::new();
        for (i, s) in [10, 30, 20, 30].into_iter().enumerate() {
            let u = a_user(AuthProvider::Password, &format!("order-{i}"), at(s));
            store.upsert_user(&u).await.unwrap();
            mine.push(u);
        }
        let ours: HashSet<Uuid> = mine.iter().map(|u| u.id).collect();
        let got: Vec<Uuid> = store
            .list_users()
            .await
            .unwrap()
            .into_iter()
            .filter(|u| ours.contains(&u.id))
            .map(|u| u.id)
            .collect();
        let mut want = mine.clone();
        want.sort_by(|a, b| b.created_at.cmp(&a.created_at).then(b.id.cmp(&a.id)));
        assert_eq!(got, want.iter().map(|u| u.id).collect::<Vec<_>>());
    }

    /// Refresh tokens: valid until consumed, consumed once (the observed state is
    /// returned, with the user), an expired token is not consumable and is revoked
    /// anyway, `revoke_*` answer true for a known token even if already revoked,
    /// and `revoke_all_user_tokens` counts what it revoked.
    pub async fn check_auth_refresh_rotation(store: &dyn GraphStore) {
        use project_orchestrator::neo4j::models::AuthProvider;
        let u = store
            .upsert_user(&a_user(AuthProvider::Password, "refresh", Utc::now()))
            .await
            .unwrap();
        let futur = Utc::now() + Duration::hours(1);
        let h = format!("conformance-rt-{}", Uuid::new_v4());
        store.create_refresh_token(u.id, &h, futur).await.unwrap();
        let v = store
            .validate_refresh_token(&h)
            .await
            .unwrap()
            .expect("valid");
        assert_eq!((v.user_id, v.revoked), (u.id, false));

        let (jeton, user) = store
            .consume_refresh_token(&h)
            .await
            .unwrap()
            .expect("the first consumption succeeds");
        assert_eq!(jeton.token_hash, h);
        assert!(!jeton.revoked, "the state observed before the revoke");
        assert_eq!(user.map(|x| x.id), Some(u.id));
        assert!(store.consume_refresh_token(&h).await.unwrap().is_none());
        assert!(store.validate_refresh_token(&h).await.unwrap().is_none());
        assert!(
            store.revoke_refresh_token(&h).await.unwrap(),
            "known, already revoked"
        );
        // Two renewals at once: one gets in.
        let encore = format!("conformance-rt-{}", Uuid::new_v4());
        store
            .create_refresh_token(u.id, &encore, futur)
            .await
            .unwrap();
        let ensemble = tokio::join!(
            store.consume_refresh_token(&encore),
            store.consume_refresh_token(&encore),
        );
        let entres = [ensemble.0, ensemble.1].map(|un| un.unwrap().is_some());
        assert_eq!(entres.iter().filter(|entre| **entre).count(), 1);
        // The next one of the same user took the place of the first, and will take that of this one.
        assert!(!store.revoke_refresh_token(&h).await.unwrap());
        assert!(store.revoke_refresh_token(&encore).await.unwrap());
        assert!(!store
            .revoke_refresh_token(&format!("conformance-absent-{}", Uuid::new_v4()))
            .await
            .unwrap());
        assert!(store
            .consume_refresh_token(&format!("conformance-absent-{}", Uuid::new_v4()))
            .await
            .unwrap()
            .is_none());

        // Expired: never consumable, revoked by the attempt all the same.
        let expire = format!("conformance-rt-exp-{}", Uuid::new_v4());
        store
            .create_refresh_token(u.id, &expire, Utc::now() - Duration::hours(1))
            .await
            .unwrap();
        assert!(store
            .validate_refresh_token(&expire)
            .await
            .unwrap()
            .is_none());
        assert!(store
            .consume_refresh_token(&expire)
            .await
            .unwrap()
            .is_none());

        // A consumable token of a user with no `User` row (the root account).
        let orphelin = Uuid::new_v4();
        let ho = format!("conformance-rt-orphan-{}", Uuid::new_v4());
        store
            .create_refresh_token(orphelin, &ho, futur)
            .await
            .unwrap();
        let (_, user) = store.consume_refresh_token(&ho).await.unwrap().unwrap();
        assert!(user.is_none());

        for _ in 0..2 {
            let x = format!("conformance-rt-all-{}", Uuid::new_v4());
            store.create_refresh_token(u.id, &x, futur).await.unwrap();
        }
        assert_eq!(store.revoke_all_user_tokens(u.id).await.unwrap(), 2);
        assert_eq!(store.revoke_all_user_tokens(u.id).await.unwrap(), 0);
    }

    /// MCP tokens: active until revoked by their OWNER or expired; listed newest
    /// first; the purge removes the dead ones only.
    pub async fn check_auth_mcp_tokens(store: &dyn GraphStore) {
        let owner = Uuid::new_v4();
        let other = Uuid::new_v4();
        let futur = Utc::now() + Duration::days(1);
        let jti = |k: &str| format!("conformance-jti-{k}-{owner}");
        // Distinct `created_at` (set by the store): the order is not a tie.
        store
            .create_mcp_token(owner, &jti("a"), "a", "mcp:read", futur)
            .await
            .unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        store
            .create_mcp_token(owner, &jti("b"), "b", "mcp:write", futur)
            .await
            .unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        store
            .create_mcp_token(
                owner,
                &jti("c"),
                "c",
                "mcp:read",
                Utc::now() - Duration::hours(1),
            )
            .await
            .unwrap();

        assert!(store.is_mcp_token_active(&jti("a")).await.unwrap());
        assert!(
            !store.is_mcp_token_active(&jti("c")).await.unwrap(),
            "expired"
        );
        assert!(!store
            .is_mcp_token_active(&format!("conformance-absent-{}", Uuid::new_v4()))
            .await
            .unwrap());
        assert!(
            !store.revoke_mcp_token(other, &jti("a")).await.unwrap(),
            "another user's token is not found"
        );
        assert!(store.is_mcp_token_active(&jti("a")).await.unwrap());
        assert!(store.revoke_mcp_token(owner, &jti("a")).await.unwrap());
        assert!(!store.is_mcp_token_active(&jti("a")).await.unwrap());
        assert!(
            store.revoke_mcp_token(owner, &jti("a")).await.unwrap(),
            "already revoked"
        );

        let liste = store.list_mcp_tokens(owner).await.unwrap();
        assert_eq!(
            liste.iter().map(|t| t.jti.clone()).collect::<Vec<_>>(),
            vec![jti("c"), jti("b"), jti("a")],
            "newest created_at first"
        );
        let b = &liste[1];
        assert_eq!(
            (b.user_id, b.label.as_str(), b.scope.as_str(), b.revoked),
            (owner, "b", "mcp:write", false)
        );
        assert!(liste[2].revoked);
        assert!(store.list_mcp_tokens(other).await.unwrap().is_empty());

        assert_eq!(store.purge_mcp_tokens(other).await.unwrap(), 0);
        assert_eq!(
            store.purge_mcp_tokens(owner).await.unwrap(),
            2,
            "revoked + expired"
        );
        let reste = store.list_mcp_tokens(owner).await.unwrap();
        assert_eq!(
            reste.iter().map(|t| t.jti.clone()).collect::<Vec<_>>(),
            vec![jti("b")]
        );
        assert!(store.is_mcp_token_active(&jti("b")).await.unwrap());
        assert!(store.revoke_mcp_token(owner, &jti("b")).await.unwrap());
        assert_eq!(store.purge_mcp_tokens(owner).await.unwrap(), 1);
    }

    // ------------------------------------------------------------------
    // Commit domain: the node part of `CommitStore` (create, get, delete). What a
    // commit touched, and what changes with it, are checked with the code
    // (`check_the_commits_say_what_they_touched`), and its links with the tasks
    // (`check_task_commits_are_linked_once`).
    // ------------------------------------------------------------------

    pub fn a_commit(label: &str) -> CommitNode {
        CommitNode {
            hash: format!("{:040x}", Uuid::new_v4().as_u128()),
            message: format!("conformance {label}"),
            author: "conformance <conformance@example.invalid>".to_string(),
            timestamp: Utc.with_ymd_and_hms(2026, 1, 2, 3, 4, 5).unwrap()
                + Duration::nanoseconds(987_654_321),
        }
    }

    fn commit_fields(c: &CommitNode) -> (String, String, String, DateTime<Utc>) {
        (
            c.hash.clone(),
            c.message.clone(),
            c.author.clone(),
            c.timestamp,
        )
    }

    /// `create_commit` then `get_commit` gives every field back, the instant to
    /// the nanosecond; a hash that is not there reads as `None`, not an error.
    pub async fn check_commit_roundtrip(store: &dyn GraphStore) {
        let c = a_commit("roundtrip");
        store.create_commit(&c).await.unwrap();
        let got = store.get_commit(&c.hash).await.unwrap();
        assert_eq!(
            got.as_ref().map(commit_fields),
            Some(commit_fields(&c)),
            "every field reads back, the instant to the nanosecond"
        );
        let absent = format!("{:040x}", Uuid::new_v4().as_u128());
        assert!(store.get_commit(&absent).await.unwrap().is_none());
        store.delete_commit(&c.hash).await.unwrap();
    }

    /// `create_commit` is a MERGE on `hash`: a second create with the same hash
    /// rewrites the three values and does not make a second commit.
    pub async fn check_commit_upsert_on_hash(store: &dyn GraphStore) {
        let first = a_commit("upsert-first");
        store.create_commit(&first).await.unwrap();
        let mut second = first.clone();
        second.message = "conformance upsert-second".to_string();
        second.author = "someone else".to_string();
        second.timestamp = first.timestamp + Duration::seconds(60);
        store.create_commit(&second).await.unwrap();
        let got = store.get_commit(&first.hash).await.unwrap().unwrap();
        assert_eq!(commit_fields(&got), commit_fields(&second));
        store.delete_commit(&first.hash).await.unwrap();
        assert!(store.get_commit(&first.hash).await.unwrap().is_none());
    }

    /// A message above the blob threshold (256 bytes) is the case the full flush
    /// exists for; it reads back whole, on creation and on update.
    pub async fn check_commit_long_message(store: &dyn GraphStore) {
        let mut c = a_commit("long");
        c.message = format!("{} — fin", "x".repeat(1000));
        store.create_commit(&c).await.unwrap();
        let got = store.get_commit(&c.hash).await.unwrap().unwrap();
        assert_eq!(commit_fields(&got), commit_fields(&c));
        c.message = format!("{} — fin 2", "y".repeat(700));
        store.create_commit(&c).await.unwrap();
        let got = store.get_commit(&c.hash).await.unwrap().unwrap();
        assert_eq!(commit_fields(&got), commit_fields(&c));
        store.delete_commit(&c.hash).await.unwrap();
    }

    /// `delete_commit` is idempotent: deleting a commit that is not there is Ok.
    pub async fn check_commit_delete_idempotent(store: &dyn GraphStore) {
        let c = a_commit("delete");
        store.create_commit(&c).await.unwrap();
        store.delete_commit(&c.hash).await.unwrap();
        assert!(store.get_commit(&c.hash).await.unwrap().is_none());
        store.delete_commit(&c.hash).await.unwrap();
        store
            .delete_commit(&format!("{:040x}", Uuid::new_v4().as_u128()))
            .await
            .unwrap();
    }

    // ------------------------------------------------------------------
    // Persona and feature graph: the node part every backend serves.
    // ------------------------------------------------------------------

    fn a_persona_of(
        project: Option<Uuid>,
        label: &str,
        energy: f64,
    ) -> project_orchestrator::neo4j::models::PersonaNode {
        use project_orchestrator::neo4j::models::{PersonaNode, PersonaOrigin, PersonaStatus};
        PersonaNode {
            id: Uuid::new_v4(),
            project_id: project,
            name: format!("conformance persona {label}"),
            description: format!("{label} description"),
            status: PersonaStatus::Active,
            complexity_default: Some("complex".to_string()),
            timeout_secs: Some(600),
            max_cost_usd: Some(1.5),
            model_preference: Some("opus".to_string()),
            system_prompt_override: None,
            energy,
            cohesion: 0.25,
            activation_count: 2,
            success_rate: 0.75,
            avg_duration_secs: 30.0,
            // Neo4j's CREATE writes neither of these: absent here, absent back.
            last_activated: None,
            energy_boost_accumulated: 0.125,
            energy_history: vec![0.5, 0.75],
            origin: PersonaOrigin::AutoBuild,
            created_at: Utc.timestamp_opt(1_700_000_000, 0).unwrap(),
            updated_at: None,
        }
    }

    /// A persona reads back as written; the project listing sorts by energy
    /// (distinct here), filters by status and pages; the update replaces the
    /// mutable fields; the deletion answers whether it deleted.
    pub async fn check_persona_roundtrip(store: &dyn GraphStore) {
        use project_orchestrator::neo4j::models::PersonaStatus;
        let p = a_project("persona");
        store.create_project(&p).await.unwrap();
        let mut a = a_persona_of(Some(p.id), "a", 0.25);
        let b = a_persona_of(Some(p.id), "b", 0.75);
        let mut c = a_persona_of(Some(p.id), "c", 0.5);
        c.status = PersonaStatus::Dormant;
        let g = a_persona_of(None, "global", 0.5);
        for x in [&a, &b, &c, &g] {
            store.create_persona(x).await.unwrap();
        }
        let back = store.get_persona(a.id).await.unwrap().expect("read by id");
        assert_eq!(
            serde_json::to_value(&back).unwrap(),
            serde_json::to_value(&a).unwrap(),
            "the persona read back differs"
        );
        assert!(store.get_persona(Uuid::new_v4()).await.unwrap().is_none());

        let (listed, total) = store.list_personas(p.id, None, 10, 0).await.unwrap();
        assert_eq!(total, 3);
        assert_eq!(
            ids(&listed, |x| x.id),
            vec![b.id, c.id, a.id],
            "energy DESC"
        );
        let (listed, total) = store
            .list_personas(p.id, Some(PersonaStatus::Dormant), 10, 0)
            .await
            .unwrap();
        assert_eq!((ids(&listed, |x| x.id), total), (vec![c.id], 1));
        let (listed, total) = store.list_personas(p.id, None, 1, 1).await.unwrap();
        assert_eq!((ids(&listed, |x| x.id), total), (vec![c.id], 3));
        let globals = store.list_global_personas().await.unwrap();
        assert!(globals.iter().any(|x| x.id == g.id));
        assert!(globals.iter().all(|x| x.project_id.is_none()));

        a.name = format!("{} renamed", a.name);
        a.energy = 0.875;
        store.update_persona(&a).await.unwrap();
        let back = store.get_persona(a.id).await.unwrap().unwrap();
        assert_eq!((back.name.as_str(), back.energy), (a.name.as_str(), 0.875));
        let (listed, _) = store.list_personas(p.id, None, 10, 0).await.unwrap();
        assert_eq!(ids(&listed, |x| x.id), vec![a.id, b.id, c.id]);

        assert!(store.delete_persona(a.id).await.unwrap());
        assert!(!store.delete_persona(a.id).await.unwrap());
        assert!(store.get_persona(a.id).await.unwrap().is_none());
        for x in [b.id, c.id, g.id] {
            store.delete_persona(x).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.ok();
    }

    fn a_feature_graph(
        project: Uuid,
        label: &str,
        at: i64,
    ) -> project_orchestrator::neo4j::models::FeatureGraphNode {
        // Whole seconds: Neo4j sorts `updated_at` as a string.
        let t = Utc.timestamp_opt(1_700_000_000 + at, 0).unwrap();
        project_orchestrator::neo4j::models::FeatureGraphNode {
            id: Uuid::new_v4(),
            name: format!("conformance fg {label}"),
            description: Some(format!("{label} description")),
            project_id: project,
            created_at: t,
            updated_at: t,
            entity_count: None,
            // Every option set: Neo4j stores an absent one as "" / 0.
            entry_function: Some("main".to_string()),
            build_depth: Some(2),
            include_relations: Some(vec!["CALLS".to_string()]),
            filter_community: None,
        }
    }

    /// A feature graph reads back as written; a project's graphs list by
    /// `updated_at DESC` with their entity count; an empty graph's detail is empty;
    /// the deletion answers whether it deleted.
    pub async fn check_feature_graph_roundtrip(store: &dyn GraphStore) {
        let p = a_project("featuregraph");
        store.create_project(&p).await.unwrap();
        let old = a_feature_graph(p.id, "old", 0);
        let new = a_feature_graph(p.id, "new", 60);
        for g in [&old, &new] {
            store.create_feature_graph(g).await.unwrap();
        }
        let back = store
            .get_feature_graph(old.id)
            .await
            .unwrap()
            .expect("read by id");
        assert_eq!(
            serde_json::to_value(&back).unwrap(),
            serde_json::to_value(&old).unwrap(),
            "the feature graph read back differs"
        );
        assert!(store
            .get_feature_graph(Uuid::new_v4())
            .await
            .unwrap()
            .is_none());
        let listed = store.list_feature_graphs(Some(p.id)).await.unwrap();
        assert_eq!(ids(&listed, |x| x.id), vec![new.id, old.id]);
        assert!(listed.iter().all(|g| g.entity_count == Some(0)));
        assert!(store
            .list_feature_graphs(None)
            .await
            .unwrap()
            .iter()
            .any(|g| g.id == old.id));
        let detail = store
            .get_feature_graph_detail(old.id)
            .await
            .unwrap()
            .expect("detail");
        assert!(detail.entities.is_empty() && detail.relations.is_empty());
        assert_eq!(detail.graph.id, old.id);

        assert!(store.delete_feature_graph(old.id).await.unwrap());
        assert!(!store.delete_feature_graph(old.id).await.unwrap());
        assert!(store.get_feature_graph(old.id).await.unwrap().is_none());
        store.delete_feature_graph(new.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.ok();
    }

    // ------------------------------------------------------------------
    // Plan: constraints, and the HAS_PLAN links to projects.
    // ------------------------------------------------------------------

    /// The constraints of a plan: created under an existing plan only, one id
    /// once, read back by id and by plan, updated field by field (nothing to set
    /// and a missing constraint are no-ops), deleted. Those of a plan are listed
    /// by type then by description, whatever order they came in.
    pub async fn check_plan_constraints(store: &dyn GraphStore) {
        let p = a_project("constraints");
        store.create_project(&p).await.unwrap();
        let plan = a_plan(p.id, "constraints plan", 1, Utc::now());
        let other = a_plan(p.id, "other plan", 1, Utc::now());
        store.create_plan(&plan).await.unwrap();
        store.create_plan(&other).await.unwrap();
        let c = |t: ConstraintType, d: &str, e: Option<&str>| ConstraintNode {
            id: Uuid::new_v4(),
            constraint_type: t,
            description: d.to_string(),
            enforced_by: e.map(str::to_string),
        };
        let a = c(
            ConstraintType::Security,
            "no secrets in logs",
            Some("review"),
        );
        let b = c(ConstraintType::Performance, "p99 under 50 ms", None);
        let d = c(ConstraintType::Security, "a key per user", None);
        let o = c(ConstraintType::Style, "other plan", None);
        for of_the_plan in [&a, &b, &d] {
            store.create_constraint(plan.id, of_the_plan).await.unwrap();
        }
        store.create_constraint(other.id, &o).await.unwrap();

        assert!(
            store
                .create_constraint(Uuid::new_v4(), &c(ConstraintType::Other, "x", None))
                .await
                .is_err(),
            "a constraint under a missing plan is refused"
        );
        assert!(
            store.create_constraint(plan.id, &a).await.is_err(),
            "Constraint.id is unique"
        );

        let got = store.get_constraint(a.id).await.unwrap().unwrap();
        assert_eq!(
            (got.constraint_type, got.description, got.enforced_by),
            (
                ConstraintType::Security,
                "no secrets in logs".to_string(),
                Some("review".to_string())
            )
        );
        assert_eq!(
            store
                .get_constraint(b.id)
                .await
                .unwrap()
                .unwrap()
                .enforced_by,
            None,
            "an absent enforced_by reads back None"
        );
        let of_plan = store.get_plan_constraints(plan.id).await.unwrap();
        assert_eq!(ids(&of_plan, |x| x.id), [b.id, d.id, a.id]);
        assert!(store
            .get_plan_constraints(Uuid::new_v4())
            .await
            .unwrap()
            .is_empty());

        store
            .update_constraint(b.id, None, Some(ConstraintType::Testing), Some("ci".into()))
            .await
            .unwrap();
        store
            .update_constraint(b.id, None, None, None)
            .await
            .unwrap();
        store
            .update_constraint(Uuid::new_v4(), Some("nobody".into()), None, None)
            .await
            .unwrap();
        let got = store.get_constraint(b.id).await.unwrap().unwrap();
        assert_eq!(
            (got.constraint_type, got.description, got.enforced_by),
            (
                ConstraintType::Testing,
                "p99 under 50 ms".to_string(),
                Some("ci".to_string())
            )
        );

        store.delete_constraint(a.id).await.unwrap();
        store.delete_constraint(a.id).await.unwrap();
        assert!(store.get_constraint(a.id).await.unwrap().is_none());
        let of_plan = store.get_plan_constraints(plan.id).await.unwrap();
        assert_eq!(ids(&of_plan, |x| x.id), [d.id, b.id]);

        for x in [b.id, d.id, o.id] {
            store.delete_constraint(x).await.unwrap();
        }
        for x in [plan.id, other.id] {
            store.delete_plan(x).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// `link_plan_to_project` adds a project (it is not a move), overwrites
    /// `project_id`, and linking twice changes nothing; the project-scoped reads
    /// see the plan in every project it is linked to; `unlink_plan_from_project`
    /// removes every link and clears `project_id`; a missing plan or project is
    /// a no-op.
    pub async fn check_plan_project_links(store: &dyn GraphStore) {
        let a = a_project("links-a");
        let b = a_project("links-b");
        store.create_project(&a).await.unwrap();
        store.create_project(&b).await.unwrap();
        let plan = a_plan(a.id, "linked plan", 1, Utc::now());
        store.create_plan(&plan).await.unwrap();
        assert_eq!(
            store.list_plan_project_slugs(plan.id).await.unwrap(),
            vec![a.slug.clone()]
        );

        store.link_plan_to_project(plan.id, b.id).await.unwrap();
        store.link_plan_to_project(plan.id, b.id).await.unwrap();
        store
            .link_plan_to_project(Uuid::new_v4(), b.id)
            .await
            .unwrap();
        store
            .link_plan_to_project(plan.id, Uuid::new_v4())
            .await
            .unwrap();
        assert_eq!(
            store.get_plan(plan.id).await.unwrap().unwrap().project_id,
            Some(b.id),
            "project_id names the last project linked"
        );
        let mut want = vec![a.slug.clone(), b.slug.clone()];
        want.sort();
        assert_eq!(store.list_plan_project_slugs(plan.id).await.unwrap(), want);
        assert!(store
            .list_plan_project_slugs(Uuid::new_v4())
            .await
            .unwrap()
            .is_empty());
        for proj in [a.id, b.id] {
            assert_eq!(
                ids(&store.list_project_plans(proj).await.unwrap(), |x| x.id),
                vec![plan.id]
            );
            assert_eq!(store.count_project_plans(proj).await.unwrap(), 1);
            let (plans, total) = store
                .list_plans_for_project(proj, None, 10, 0)
                .await
                .unwrap();
            assert_eq!((ids(&plans, |x| x.id), total), (vec![plan.id], 1));
        }

        store.unlink_plan_from_project(plan.id).await.unwrap();
        store.unlink_plan_from_project(plan.id).await.unwrap();
        assert_eq!(
            store.get_plan(plan.id).await.unwrap().unwrap().project_id,
            None
        );
        assert!(store
            .list_plan_project_slugs(plan.id)
            .await
            .unwrap()
            .is_empty());
        for proj in [a.id, b.id] {
            assert_eq!(store.count_project_plans(proj).await.unwrap(), 0);
            assert!(store.list_project_plans(proj).await.unwrap().is_empty());
        }

        store.delete_plan(plan.id).await.unwrap();
        for proj in [&a, &b] {
            store.delete_project(proj.id, &proj.name).await.unwrap();
        }
    }

    // ------------------------------------------------------------------
    // Tasks, steps, dependencies, waves, day plan (PlanStore, task half).
    // Neo4j is the reference; run on the mock and on obrain too.
    // ------------------------------------------------------------------

    fn a_full_task(title: &str, priority: i32, created: i64) -> TaskNode {
        let mut t = a_task(Some(title));
        t.priority = Some(priority);
        t.created_at = at(created);
        t.tags = vec!["t1".into(), "t2".into()];
        t.acceptance_criteria = vec!["it works".into()];
        t.estimated_complexity = Some(2);
        t.estimated_minutes = Some(45);
        t.due_date = chrono::NaiveDate::from_ymd_opt(2026, 12, 24);
        t
    }

    fn a_step(order: u32, description: &str, verification: Option<&str>) -> StepNode {
        StepNode {
            id: Uuid::new_v4(),
            order,
            description: description.to_string(),
            status: StepStatus::Pending,
            verification: verification.map(str::to_string),
            created_at: at(order as i64),
            updated_at: None,
            completed_at: None,
            execution_context: None,
            persona: None,
        }
    }

    /// A project and a plan to hang tasks on.
    async fn task_fixture(store: &dyn GraphStore, label: &str) -> (ProjectNode, PlanNode) {
        let p = a_project(label);
        store.create_project(&p).await.unwrap();
        let plan = a_plan(p.id, label, 0, at(0));
        store.create_plan(&plan).await.unwrap();
        (p, plan)
    }

    async fn task_cleanup(store: &dyn GraphStore, p: &ProjectNode, plan: &PlanNode) {
        for t in store.get_plan_tasks(plan.id).await.unwrap_or_default() {
            store.delete_task(t.id).await.ok();
        }
        store.delete_plan(plan.id).await.ok();
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// A task reads back with what `create_task` stores, in the plan-task order
    /// (priority DESC, created_at, id); its updates, status changes, interruption,
    /// enrichment and deletion behave as Neo4j's.
    pub async fn check_task_roundtrip_and_lifecycle(store: &dyn GraphStore) {
        let (p, plan) = task_fixture(store, "task-rt").await;
        let t1 = a_full_task("t1", 1, 10);
        let t2 = a_full_task("t2", 5, 20);
        let t3 = a_full_task("t3", 1, 5);
        for t in [&t1, &t2, &t3] {
            store.create_task(plan.id, t).await.unwrap();
        }
        let order = ids(&store.get_plan_tasks(plan.id).await.unwrap(), |t| t.id);
        assert_eq!(order, vec![t2.id, t3.id, t1.id]);

        let got = store.get_task(t1.id).await.unwrap().unwrap();
        assert_eq!(got.title.as_deref(), Some("t1"));
        assert_eq!(got.description, t1.description);
        assert_eq!(got.status, TaskStatus::Pending);
        assert_eq!(got.priority, Some(1));
        assert_eq!(got.tags, t1.tags);
        assert_eq!(got.acceptance_criteria, t1.acceptance_criteria);
        assert_eq!(got.estimated_complexity, Some(2));
        assert_eq!(got.estimated_minutes, Some(45));
        assert_eq!(got.due_date, t1.due_date);
        assert_eq!(got.created_at, t1.created_at);
        assert_eq!(
            store.get_plan_id_for_task(t1.id).await.unwrap(),
            Some(plan.id)
        );
        assert_eq!(
            store
                .get_project_for_task(t1.id)
                .await
                .unwrap()
                .map(|x| x.id),
            Some(p.id)
        );
        assert!(store.get_task(Uuid::new_v4()).await.unwrap().is_none());
        assert_eq!(
            store.get_plan_id_for_task(Uuid::new_v4()).await.unwrap(),
            None
        );

        store
            .update_task(
                t1.id,
                &UpdateTaskRequest {
                    title: Some("t1b".into()),
                    priority: Some(7),
                    tags: Some(vec!["x".into()]),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let got = store.get_task(t1.id).await.unwrap().unwrap();
        assert_eq!(
            (got.title.as_deref(), got.priority, got.tags.clone()),
            (Some("t1b"), Some(7), vec!["x".to_string()])
        );
        assert!(got.updated_at.is_some());
        assert_eq!(
            ids(&store.get_plan_tasks(plan.id).await.unwrap(), |t| t.id),
            vec![t1.id, t2.id, t3.id]
        );

        store
            .update_task_status(t1.id, TaskStatus::InProgress)
            .await
            .unwrap();
        let got = store.get_task(t1.id).await.unwrap().unwrap();
        assert_eq!(got.status, TaskStatus::InProgress);
        assert!(got.started_at.is_some());
        store
            .update_task_status(t1.id, TaskStatus::Blocked)
            .await
            .unwrap();
        let got = store.get_task(t1.id).await.unwrap().unwrap();
        assert!(
            (got.frustration_score - 0.2).abs() < 1e-9,
            "{}",
            got.frustration_score
        );
        assert!(store.interrupt_task(t1.id, "server stopped").await.unwrap());
        let got = store.get_task(t1.id).await.unwrap().unwrap();
        assert_eq!(got.status, TaskStatus::Interrupted);
        assert_eq!(got.interrupted_reason.as_deref(), Some("server stopped"));
        assert!(got.interrupted_at.is_some());
        store
            .update_task_status(t1.id, TaskStatus::Completed)
            .await
            .unwrap();
        let got = store.get_task(t1.id).await.unwrap().unwrap();
        assert_eq!(got.status, TaskStatus::Completed);
        assert!(got.completed_at.is_some());
        assert!(got.interrupted_reason.is_none() && got.interrupted_at.is_none());
        assert!(!store.interrupt_task(t1.id, "too late").await.unwrap());
        assert!(!store
            .interrupt_task(Uuid::new_v4(), "nobody")
            .await
            .unwrap());

        store
            .update_task_enrichment(t2.id, Some("{\"ctx\":1}"), None, Some("prompt"))
            .await
            .unwrap();
        let got = store.get_task(t2.id).await.unwrap().unwrap();
        assert_eq!(got.execution_context.as_deref(), Some("{\"ctx\":1}"));
        assert_eq!(got.persona, None);
        assert_eq!(got.prompt_cache.as_deref(), Some("prompt"));

        store.delete_task(t3.id).await.unwrap();
        assert!(store.get_task(t3.id).await.unwrap().is_none());
        assert_eq!(
            ids(&store.get_plan_tasks(plan.id).await.unwrap(), |t| t.id),
            vec![t1.id, t2.id]
        );
        task_cleanup(store, &p, &plan).await;
    }

    /// Dependencies and everything computed from them: dependencies, blockers,
    /// blocked-by (priority DESC, id DESC), blocked tasks, next available task,
    /// the dependency graph, the critical path and the waves.
    pub async fn check_task_dependencies_and_waves(store: &dyn GraphStore) {
        let (p, plan) = task_fixture(store, "task-deps").await;
        let a = a_full_task("a", 3, 1);
        let b = a_full_task("b", 2, 2);
        let c = a_full_task("c", 1, 3);
        let d = a_full_task("d", 0, 4);
        let e = a_full_task("e", 0, 5);
        for t in [&a, &b, &c, &d, &e] {
            store.create_task(plan.id, t).await.unwrap();
        }
        // b -> a, c -> a, d -> b, d -> c ("x -> y": x depends on y).
        for (x, y) in [(&b, &a), (&c, &a), (&d, &b), (&d, &c)] {
            store.add_task_dependency(x.id, y.id).await.unwrap();
        }
        assert_eq!(
            ids(&store.get_task_dependencies(d.id).await.unwrap(), |t| t.id),
            vec![b.id, c.id]
        );
        assert_eq!(
            ids(&store.get_tasks_blocked_by(a.id).await.unwrap(), |t| t.id),
            vec![b.id, c.id]
        );
        assert_eq!(
            ids(&store.get_task_blockers(d.id).await.unwrap(), |t| t.id),
            vec![b.id, c.id]
        );
        let bloquees: std::collections::HashMap<Uuid, HashSet<Uuid>> = store
            .find_blocked_tasks(plan.id)
            .await
            .unwrap()
            .into_iter()
            .map(|(t, bs)| (t.id, id_set(&bs, |x| x.id)))
            .collect();
        assert_eq!(bloquees.len(), 3);
        assert_eq!(bloquees[&d.id], HashSet::from([b.id, c.id]));
        assert_eq!(bloquees[&b.id], HashSet::from([a.id]));
        assert_eq!(
            store
                .get_next_available_task(plan.id)
                .await
                .unwrap()
                .map(|t| t.id),
            Some(a.id)
        );

        let (taches, aretes) = store.get_plan_dependency_graph(plan.id).await.unwrap();
        assert_eq!(id_set(&taches, |t| t.id).len(), 5);
        let aretes: HashSet<(Uuid, Uuid)> = aretes.into_iter().collect();
        assert_eq!(
            aretes,
            HashSet::from([(b.id, a.id), (c.id, a.id), (d.id, b.id), (d.id, c.id)])
        );

        let vagues = store.compute_waves(plan.id).await.unwrap();
        let par_vague: Vec<Vec<Uuid>> = vagues
            .waves
            .iter()
            .map(|w| w.tasks.iter().map(|t| t.id).collect())
            .collect();
        assert_eq!(
            par_vague,
            vec![vec![a.id, e.id], vec![b.id, c.id], vec![d.id]]
        );
        assert_eq!(vagues.summary.total_tasks, 5);
        assert_eq!(vagues.summary.total_waves, 3);
        assert_eq!(vagues.summary.max_parallel, 2);
        assert_eq!(vagues.summary.critical_path_length, 3);
        assert_eq!(vagues.summary.dependency_edges, 4);

        // One longest chain only (no tie for the backends to break differently).
        store.remove_task_dependency(d.id, c.id).await.unwrap();
        assert_eq!(
            ids(&store.get_task_dependencies(d.id).await.unwrap(), |t| t.id),
            vec![b.id]
        );
        assert_eq!(
            ids(&store.get_plan_critical_path(plan.id).await.unwrap(), |t| t
                .id),
            vec![a.id, b.id, d.id]
        );

        store
            .update_task_status(a.id, TaskStatus::Completed)
            .await
            .unwrap();
        assert!(store.get_task_blockers(b.id).await.unwrap().is_empty());
        // a is done: b (priority 2) is next.
        assert_eq!(
            store
                .get_next_available_task(plan.id)
                .await
                .unwrap()
                .map(|t| t.id),
            Some(b.id)
        );
        task_cleanup(store, &p, &plan).await;
    }

    /// Steps: order, fields, updates, status, progress, the cascade on task
    /// completion, deletion.
    pub async fn check_step_lifecycle(store: &dyn GraphStore) {
        let (p, plan) = task_fixture(store, "steps").await;
        let t = a_full_task("with steps", 1, 1);
        store.create_task(plan.id, &t).await.unwrap();
        let s0 = a_step(0, "first", Some("check it"));
        let s1 = a_step(1, "second", None);
        let s2 = a_step(2, "third", None);
        for s in [&s2, &s0, &s1] {
            store.create_step(t.id, s).await.unwrap();
        }
        assert_eq!(
            ids(&store.get_task_steps(t.id).await.unwrap(), |s| s.id),
            vec![s0.id, s1.id, s2.id]
        );
        let got = store.get_step(s0.id).await.unwrap().unwrap();
        assert_eq!(
            (
                got.order,
                got.description.as_str(),
                got.verification.as_deref()
            ),
            (0, "first", Some("check it"))
        );
        assert_eq!(got.status, StepStatus::Pending);
        assert_eq!(
            store.get_step(s1.id).await.unwrap().unwrap().verification,
            None
        );

        store
            .update_step(
                s0.id,
                &project_orchestrator::plan::models::UpdateStepRequest {
                    description: Some("first, reworded".into()),
                    status: None,
                    verification: None,
                },
            )
            .await
            .unwrap();
        let got = store.get_step(s0.id).await.unwrap().unwrap();
        assert_eq!(got.description, "first, reworded");
        assert!(got.updated_at.is_some());

        store
            .update_step_status(s0.id, StepStatus::InProgress)
            .await
            .unwrap();
        store
            .update_step_status(s1.id, StepStatus::Completed)
            .await
            .unwrap();
        assert_eq!(
            store.get_step(s0.id).await.unwrap().unwrap().status,
            StepStatus::InProgress
        );
        assert!(store
            .get_step(s1.id)
            .await
            .unwrap()
            .unwrap()
            .completed_at
            .is_some());
        assert_eq!(store.get_task_step_progress(t.id).await.unwrap(), (1, 3));
        assert_eq!(
            store.complete_pending_steps_for_task(t.id).await.unwrap(),
            2
        );
        assert_eq!(store.get_task_step_progress(t.id).await.unwrap(), (3, 3));
        assert_eq!(
            store.complete_pending_steps_for_task(t.id).await.unwrap(),
            0
        );

        store.delete_step(s2.id).await.unwrap();
        assert!(store.get_step(s2.id).await.unwrap().is_none());
        assert_eq!(store.get_task_step_progress(t.id).await.unwrap(), (2, 2));
        assert_eq!(
            store.get_task_step_progress(Uuid::new_v4()).await.unwrap(),
            (0, 0)
        );

        // Deleting the task takes its steps with it.
        store.delete_task(t.id).await.unwrap();
        assert!(store.get_step(s0.id).await.unwrap().is_none());
        task_cleanup(store, &p, &plan).await;
    }

    /// The day plan: the position in the list is the order (unknown ids skipped,
    /// their position kept), add appends once, remove removes, dates are separate.
    pub async fn check_day_plan(store: &dyn GraphStore) {
        let (p, plan) = task_fixture(store, "day").await;
        let a = a_full_task("a", 1, 1);
        let b = a_full_task("b", 1, 2);
        let c = a_full_task("c", 1, 3);
        for t in [&a, &b, &c] {
            store.create_task(plan.id, t).await.unwrap();
        }
        let user = Uuid::new_v4();
        let date = "2026-11-13";
        assert!(store.get_day_plan(user, date).await.unwrap().is_empty());
        store
            .set_day_plan(user, date, &[b.id, Uuid::new_v4(), a.id])
            .await
            .unwrap();
        assert_eq!(
            store.get_day_plan(user, date).await.unwrap(),
            vec![(b.id, 0), (a.id, 2)]
        );
        store.add_to_day(user, date, c.id).await.unwrap();
        store.add_to_day(user, date, a.id).await.unwrap();
        assert_eq!(
            store.get_day_plan(user, date).await.unwrap(),
            vec![(b.id, 0), (a.id, 2), (c.id, 3)]
        );
        store.remove_from_day(user, date, b.id).await.unwrap();
        assert_eq!(
            store.get_day_plan(user, date).await.unwrap(),
            vec![(a.id, 2), (c.id, 3)]
        );
        assert!(store
            .get_day_plan(user, "2026-11-14")
            .await
            .unwrap()
            .is_empty());
        store.set_day_plan(user, date, &[c.id]).await.unwrap();
        assert_eq!(
            store.get_day_plan(user, date).await.unwrap(),
            vec![(c.id, 0)]
        );
        store.set_day_plan(user, date, &[]).await.unwrap();
        task_cleanup(store, &p, &plan).await;
    }

    /// Concurrent status changes and step completions, each on its own task: every
    /// call lands, none is lost.
    pub async fn check_task_concurrent_status_and_steps(store: &dyn GraphStore) {
        let (p, plan) = task_fixture(store, "task-conc").await;
        let mut taches = Vec::new();
        for i in 0..8 {
            let t = a_full_task(&format!("c{i}"), 1, i);
            store.create_task(plan.id, &t).await.unwrap();
            for k in 0..3 {
                store
                    .create_step(t.id, &a_step(k, "s", None))
                    .await
                    .unwrap();
            }
            taches.push(t);
        }
        let statuts = join_all(
            taches
                .iter()
                .map(|t| store.update_task_status(t.id, TaskStatus::Completed)),
        );
        let etapes = join_all(
            taches
                .iter()
                .map(|t| store.complete_pending_steps_for_task(t.id)),
        );
        let (statuts, etapes) = futures::join!(statuts, etapes);
        assert!(statuts.iter().all(|r| r.is_ok()));
        assert!(etapes.iter().all(|r| matches!(r, Ok(3))), "{etapes:?}");
        for t in &taches {
            let got = store.get_task(t.id).await.unwrap().unwrap();
            assert_eq!(got.status, TaskStatus::Completed);
            assert_eq!(store.get_task_step_progress(t.id).await.unwrap(), (3, 3));
        }
        task_cleanup(store, &p, &plan).await;
    }

    // ------------------------------------------------------------------
    // Analytics, sub-lot A1: analysis profiles, topology rules, user
    // profiles, routing arms and decisions, frustration, step parent.
    // ------------------------------------------------------------------

    fn a_profile(
        name: &str,
        project: Option<&str>,
        builtin: bool,
    ) -> project_orchestrator::graph::models::AnalysisProfile {
        project_orchestrator::graph::models::AnalysisProfile {
            id: format!("conformance-{}", Uuid::new_v4()),
            project_id: project.map(str::to_string),
            name: name.to_string(),
            description: None,
            edge_weights: [("IMPORTS".to_string(), 0.5), ("CALLS".to_string(), 2.0)]
                .into_iter()
                .collect(),
            fusion_weights: Default::default(),
            is_builtin: builtin,
        }
    }

    /// Analysis profiles: the roundtrip of every field, the visibility of a
    /// project's profiles (global ones plus its own), the order (built-in first,
    /// then name, then id), the upsert by id, and the refusal to delete a built-in.
    pub async fn check_analytics_profiles(store: &dyn GraphStore) {
        let p = a_project("prof");
        store.create_project(&p).await.unwrap();
        let pid = p.id.to_string();
        let global_b = a_profile("b-global", None, false);
        let global_a = a_profile("a-global", None, false);
        let builtin = a_profile("z-builtin", None, true);
        let mut scoped = a_profile("c-scoped", Some(&pid), false);
        scoped.description = Some("d".into());
        let other_project = a_project("prof-other");
        store.create_project(&other_project).await.unwrap();
        let other = a_profile("other", Some(&other_project.id.to_string()), false);
        for x in [&global_b, &global_a, &builtin, &scoped, &other] {
            store.create_analysis_profile(x).await.unwrap();
        }
        let got = store
            .get_analysis_profile(&scoped.id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            serde_json::to_value(&got).unwrap(),
            serde_json::to_value(&scoped).unwrap()
        );
        assert!(store
            .get_analysis_profile("absent")
            .await
            .unwrap()
            .is_none());

        let mine = |v: Vec<project_orchestrator::graph::models::AnalysisProfile>| {
            v.into_iter()
                .filter(|x| {
                    x.id == global_a.id
                        || x.id == global_b.id
                        || x.id == builtin.id
                        || x.id == scoped.id
                        || x.id == other.id
                })
                .map(|x| x.name)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            mine(store.list_analysis_profiles(Some(&pid)).await.unwrap()),
            ["z-builtin", "a-global", "b-global", "c-scoped"]
        );
        assert_eq!(
            mine(store.list_analysis_profiles(None).await.unwrap()),
            ["z-builtin", "a-global", "b-global"]
        );

        // Upsert by id: the same id rewrites, never duplicates.
        let mut renamed = global_a.clone();
        renamed.name = "a-renamed".into();
        renamed.edge_weights.insert("EXTENDS".into(), 3.0);
        store.create_analysis_profile(&renamed).await.unwrap();
        let got = store
            .get_analysis_profile(&global_a.id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            serde_json::to_value(&got).unwrap(),
            serde_json::to_value(&renamed).unwrap()
        );
        assert_eq!(
            mine(store.list_analysis_profiles(None).await.unwrap()),
            ["z-builtin", "a-renamed", "b-global"]
        );

        let err = store
            .delete_analysis_profile(&builtin.id)
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("built-in"), "{err:#}");
        assert!(store
            .get_analysis_profile(&builtin.id)
            .await
            .unwrap()
            .is_some());
        store.delete_analysis_profile(&scoped.id).await.unwrap();
        assert!(store
            .get_analysis_profile(&scoped.id)
            .await
            .unwrap()
            .is_none());
        store.delete_analysis_profile("absent").await.unwrap();
        // The other project's profile is visible to it, and to it only.
        assert_eq!(
            mine(
                store
                    .list_analysis_profiles(Some(&other_project.id.to_string()))
                    .await
                    .unwrap()
            ),
            ["z-builtin", "a-renamed", "b-global", "other"]
        );
        for id in [&global_a.id, &global_b.id, &other.id] {
            store.delete_analysis_profile(id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.ok();
        store
            .delete_project(other_project.id, &other_project.name)
            .await
            .ok();
    }

    /// Topology rules: roundtrip, the per-project listing and its order
    /// (rule type, source pattern, id), and deletion (absent is a no-op).
    pub async fn check_analytics_topology_rules(store: &dyn GraphStore) {
        use project_orchestrator::graph::models::{
            TopologyRule, TopologyRuleType, TopologySeverity,
        };
        let project = format!("conformance-{}", Uuid::new_v4());
        let rule = |kind, src: &str, target: Option<&str>, threshold: Option<u32>| TopologyRule {
            id: Uuid::new_v4().to_string(),
            project_id: project.clone(),
            rule_type: kind,
            source_pattern: src.to_string(),
            target_pattern: target.map(str::to_string),
            threshold,
            severity: TopologySeverity::Warning,
            description: format!("rule {src}"),
        };
        let r1 = rule(
            TopologyRuleType::MustNotImport,
            "src/b/**",
            Some("src/api/**"),
            None,
        );
        let r2 = rule(TopologyRuleType::MaxFanOut, "src/**", None, Some(7));
        let r3 = rule(
            TopologyRuleType::MustNotImport,
            "src/a/**",
            Some("src/db/**"),
            None,
        );
        for r in [&r1, &r2, &r3] {
            store.create_topology_rule(r).await.unwrap();
        }
        let listed = store.list_topology_rules(&project).await.unwrap();
        // max_fan_out < must_not_import in string order; then the source pattern.
        assert_eq!(
            listed.iter().map(|r| r.id.clone()).collect::<Vec<_>>(),
            [r2.id.clone(), r3.id.clone(), r1.id.clone()]
        );
        let back = listed.iter().find(|r| r.id == r2.id).unwrap();
        assert_eq!(
            (
                back.rule_type.clone(),
                back.threshold,
                back.target_pattern.clone(),
                back.severity.clone()
            ),
            (
                TopologyRuleType::MaxFanOut,
                Some(7),
                None,
                TopologySeverity::Warning
            )
        );
        let back = listed.iter().find(|r| r.id == r1.id).unwrap();
        assert_eq!(
            (back.target_pattern.as_deref(), back.description.as_str()),
            (Some("src/api/**"), "rule src/b/**")
        );
        assert!(store
            .list_topology_rules("another-project")
            .await
            .unwrap()
            .is_empty());
        let gone = store.delete_topology_rule(&r2.id).await.unwrap();
        assert_eq!(
            gone.as_deref(),
            Some(project.as_str()),
            "it says whose it was"
        );
        assert!(store.delete_topology_rule(&r2.id).await.unwrap().is_none());
        assert_eq!(store.list_topology_rules(&project).await.unwrap().len(), 2);
        for r in [&r1, &r3] {
            store.delete_topology_rule(&r.id).await.unwrap();
        }
        assert!(store
            .list_topology_rules(&project)
            .await
            .unwrap()
            .is_empty());
    }

    /// User profiles: create-or-get is idempotent, an update is read back, and the
    /// WORKS_ON relation counts its upserts and lists the latest activity first.
    pub async fn check_analytics_user_profile(store: &dyn GraphStore) {
        let user = format!("conformance-user-{}", Uuid::new_v4());
        assert!(store.get_user_profile(&user).await.unwrap().is_none());
        let created = store.create_or_get_user_profile(&user).await.unwrap();
        assert_eq!(
            (
                created.user_id.as_str(),
                created.verbosity,
                created.language.as_str(),
                created.interaction_count
            ),
            (user.as_str(), 0.5, "en", 0)
        );
        let again = store.create_or_get_user_profile(&user).await.unwrap();
        assert_eq!(
            again.id, created.id,
            "the second call gets, it does not create"
        );

        let mut changed = created.clone();
        changed.verbosity = 0.9;
        changed.commit_style = 0.1;
        changed.language = "fr".into();
        changed.expertise_level = 0.7;
        changed.interaction_count = 42;
        store.update_user_profile(&changed).await.unwrap();
        let got = store.get_user_profile(&user).await.unwrap().unwrap();
        assert_eq!(
            (
                got.id,
                got.verbosity,
                got.commit_style,
                got.language.as_str(),
                got.expertise_level,
                got.interaction_count
            ),
            (created.id, 0.9, 0.1, "fr", 0.7, 42)
        );
        assert!(got.updated_at >= created.updated_at);
        assert_eq!(got.created_at, created.created_at);

        let (p1, p2) = (a_project("works1"), a_project("works2"));
        store.create_project(&p1).await.unwrap();
        store.create_project(&p2).await.unwrap();
        assert!(store.get_works_on(&user).await.unwrap().is_empty());
        store.upsert_works_on(&user, p1.id).await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        store.upsert_works_on(&user, p2.id).await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        store.upsert_works_on(&user, p1.id).await.unwrap();
        let works = store.get_works_on(&user).await.unwrap();
        assert_eq!(
            works
                .iter()
                .map(|w| (w.project_id, w.frequency))
                .collect::<Vec<_>>(),
            [(p1.id, 2), (p2.id, 1)]
        );
        assert!(works.iter().all(|w| w.user_id == user));
        assert!(works[0].last_active >= works[1].last_active);
        for p in [&p1, &p2] {
            store.delete_project(p.id, &p.name).await.ok();
        }
    }

    fn a_decision(
        slug: &str,
        session: Option<Uuid>,
        at: DateTime<Utc>,
    ) -> project_orchestrator::chat::provider::cognitive::decision::CognitiveDecision {
        use project_orchestrator::chat::provider::cognitive::decision::{CognitiveDecision, Pick};
        use project_orchestrator::chat::provider::cognitive::mode::{
            LearningStage, ProviderRoutingMode,
        };
        use project_orchestrator::chat::provider::cognitive::signature::{
            TaskClass, TaskSignature,
        };
        CognitiveDecision {
            snapshot: None,
            arms_snapshot: Vec::new(),
            id: Uuid::new_v4(),
            at,
            signature: TaskSignature::utility(TaskClass::UtilityCompaction, 9_000, Some(slug)),
            chosen: Some(Pick::new("prov", "model-x")),
            score: Some(0.5),
            explored: false,
            exploration_epsilon: 0.0,
            confidence: None,
            reason: "conformance".into(),
            alternatives: vec![],
            applied: true,
            mode: ProviderRoutingMode::Full,
            stage: LearningStage::Auto,
            session_id: session,
            task_id: None,
            run_id: None,
            turn_index: None,
            outcome: None,
            used: None,
        }
    }

    /// Routing arms and decisions: an observation moves the Beta posterior and the
    /// running means as Neo4j's statement does, arms list by provider and model, and
    /// decisions list newest first, filtered, paged, with their outcome written back.
    pub async fn check_analytics_routing(store: &dyn GraphStore) {
        use project_orchestrator::chat::provider::cognitive::decision::DecisionOutcome;
        use project_orchestrator::chat::provider::cognitive::store::{
            ArmKey, ArmObservation, DecisionFilter,
        };
        let class = format!("conf-class-{}", Uuid::new_v4());
        let key = ArmKey::new(class.clone(), "prov", "m1");
        assert!(store.get_routing_arm(&key).await.unwrap().is_none());
        let obs = |reward: f64, cost: Option<f64>, latency: Option<u64>| ArmObservation {
            reward,
            success_threshold: 0.5,
            decay: 1.0,
            cost_usd: cost,
            latency_ms: latency,
        };
        let a = store
            .observe_routing_arm(&key, &obs(1.0, Some(0.25), Some(100)))
            .await
            .unwrap();
        assert_eq!(
            (
                a.alpha,
                a.beta,
                a.n,
                a.cost_sum_usd,
                a.cost_n,
                a.latency_sum_ms,
                a.latency_n
            ),
            (2.0, 1.0, 1, 0.25, 1, 100, 1)
        );
        let a = store
            .observe_routing_arm(&key, &obs(0.25, None, None))
            .await
            .unwrap();
        assert_eq!(
            (a.alpha, a.beta, a.n, a.cost_n, a.latency_n),
            (2.25, 1.75, 2, 1, 1)
        );
        // A forgetting factor discounts the counts BEFORE the observation.
        let mut o = obs(1.0, None, Some(50));
        o.decay = 0.5;
        let a = store.observe_routing_arm(&key, &o).await.unwrap();
        assert_eq!((a.alpha, a.beta, a.n, a.latency_n), (2.125, 0.875, 3, 2));
        let got = store.get_routing_arm(&key).await.unwrap().unwrap();
        assert_eq!(
            (
                got.key.clone(),
                got.alpha,
                got.beta,
                got.n,
                got.latency_sum_ms
            ),
            (key.clone(), 2.125, 0.875, 3, 150)
        );
        store
            .observe_routing_arm(
                &ArmKey::new(class.clone(), "aaa", "m9"),
                &obs(0.0, None, None),
            )
            .await
            .unwrap();
        store
            .observe_routing_arm(
                &ArmKey::new(class.clone(), "prov", "m0"),
                &obs(0.0, None, None),
            )
            .await
            .unwrap();
        store
            .observe_routing_arm(
                &ArmKey::new("other-class", "prov", "m1"),
                &obs(0.0, None, None),
            )
            .await
            .unwrap();
        let listed = store.list_routing_arms(&class).await.unwrap();
        assert_eq!(
            listed
                .iter()
                .map(|x| (x.key.provider_id.as_str(), x.key.model.as_str()))
                .collect::<Vec<_>>(),
            [("aaa", "m9"), ("prov", "m0"), ("prov", "m1")]
        );

        let slug = format!("conf-{}", Uuid::new_v4());
        let session = Uuid::new_v4();
        let d1 = a_decision(&slug, Some(session), at(10));
        let d2 = a_decision(&slug, None, at(20));
        let d3 = a_decision(&slug, Some(session), at(30));
        for d in [&d2, &d1, &d3] {
            store.put_routing_decision(d).await.unwrap();
        }
        assert_eq!(
            store.get_routing_decision(d1.id).await.unwrap().unwrap(),
            d1
        );
        assert!(store
            .get_routing_decision(Uuid::new_v4())
            .await
            .unwrap()
            .is_none());
        let filter = DecisionFilter {
            project_slug: Some(slug.clone()),
            ..Default::default()
        };
        let ids_of = |v: Vec<
            project_orchestrator::chat::provider::cognitive::decision::CognitiveDecision,
        >| { v.into_iter().map(|d| d.id).collect::<Vec<_>>() };
        assert_eq!(
            ids_of(store.list_routing_decisions(&filter).await.unwrap()),
            [d3.id, d2.id, d1.id]
        );
        let mut f = filter.clone();
        f.session_id = Some(session);
        assert_eq!(
            ids_of(store.list_routing_decisions(&f).await.unwrap()),
            [d3.id, d1.id]
        );
        let mut f = filter.clone();
        f.since = Some(at(20));
        assert_eq!(
            ids_of(store.list_routing_decisions(&f).await.unwrap()),
            [d3.id, d2.id]
        );
        let mut f = filter.clone();
        f.limit = Some(1);
        f.offset = 1;
        assert_eq!(
            ids_of(store.list_routing_decisions(&f).await.unwrap()),
            [d2.id]
        );

        let outcome = DecisionOutcome {
            success: Some(true),
            reward: Some(0.75),
            duration_ms: Some(1234),
            ..Default::default()
        };
        assert!(store
            .set_routing_decision_outcome(d2.id, outcome.clone())
            .await
            .unwrap());
        assert!(!store
            .set_routing_decision_outcome(Uuid::new_v4(), outcome.clone())
            .await
            .unwrap());
        let back = store.get_routing_decision(d2.id).await.unwrap().unwrap();
        assert_eq!(back.outcome, Some(outcome));
        let mut expected = d2.clone();
        expected.outcome = back.outcome.clone();
        assert_eq!(back, expected, "only the outcome changes");
        // Replacing a decision by id keeps one.
        let mut replaced = d1.clone();
        replaced.reason = "replaced".into();
        store.put_routing_decision(&replaced).await.unwrap();
        assert_eq!(
            store
                .get_routing_decision(d1.id)
                .await
                .unwrap()
                .unwrap()
                .reason,
            "replaced"
        );
        assert_eq!(
            store.list_routing_decisions(&filter).await.unwrap().len(),
            3
        );
    }

    /// Frustration is clamped (increment at 1, decrement at 0) and an unknown task
    /// reads 0; a step names its parent task; the health check answers.
    pub async fn check_analytics_frustration_and_step_parent(store: &dyn GraphStore) {
        let (p, plan) = task_fixture(store, "frustration").await;
        let t = a_full_task("frustrating", 1, 1);
        store.create_task(plan.id, &t).await.unwrap();
        let s = a_step(0, "step", None);
        store.create_step(t.id, &s).await.unwrap();
        assert_eq!(store.get_frustration(t.id).await.unwrap(), 0.0);
        assert_eq!(store.increment_frustration(t.id, 0.25).await.unwrap(), 0.25);
        assert_eq!(store.increment_frustration(t.id, 0.5).await.unwrap(), 0.75);
        assert_eq!(store.increment_frustration(t.id, 0.5).await.unwrap(), 1.0);
        assert_eq!(store.get_frustration(t.id).await.unwrap(), 1.0);
        assert_eq!(store.decrement_frustration(t.id, 0.25).await.unwrap(), 0.75);
        assert_eq!(store.decrement_frustration(t.id, 5.0).await.unwrap(), 0.0);
        assert_eq!(store.get_frustration(t.id).await.unwrap(), 0.0);
        let unknown = Uuid::new_v4();
        assert_eq!(store.get_frustration(unknown).await.unwrap(), 0.0);
        assert_eq!(
            store.increment_frustration(unknown, 0.5).await.unwrap(),
            0.0
        );

        assert_eq!(
            store.get_step_parent_task_id(s.id).await.unwrap(),
            Some(t.id)
        );
        assert_eq!(
            store.get_step_parent_task_id(Uuid::new_v4()).await.unwrap(),
            None
        );
        assert!(store.health_check().await.unwrap());
        task_cleanup(store, &p, &plan).await;
    }
    /// What the durable self knows (`KNOWS`): `created` says who drew the edge, the last
    /// measure wins, the two scales (global, the project asked), the strongest first with
    /// the instant of `at` then the id breaking a tie, the bound and the total it withheld,
    /// the release of one rule, and a project's sync state. Same on every backend.
    pub async fn check_analytics_agent_knowledge(store: &dyn GraphStore) {
        use project_orchestrator::graph::rules::{KnowledgeScope, Provenance};
        let prov = |rule: &str, score: Option<f64>, at: &str| {
            let mut p = Provenance::new(rule, "measure");
            p.at = at.to_string();
            p.score = score;
            p.accountable().unwrap()
        };
        let root = store.agent_identity_namespace().await.unwrap();
        store.ensure_agent(root, None).await.unwrap();
        let p = a_project("agent-knowledge");
        store.create_project(&p).await.unwrap();
        assert_eq!(store.project_synced(p.id).await.unwrap(), Some(false));
        store.update_project_synced(p.id).await.unwrap();
        assert_eq!(store.project_synced(p.id).await.unwrap(), Some(true));
        assert_eq!(store.project_synced(Uuid::new_v4()).await.unwrap(), None);
        let mut ids = Vec::new();
        for i in 0..4 {
            let n = a_note(None, &format!("agent-knowledge {i}"));
            store.create_note(&n).await.unwrap();
            ids.push(n.id);
        }
        let (g, pr) = (KnowledgeScope::Global, KnowledgeScope::Project);
        let old = "2026-01-01T00:00:00Z";
        let new = "2026-02-01T00:00:00Z";
        assert!(store
            .link_agent_knows(root, ids[0], g, None, &prov("ak-a", Some(0.5), old))
            .await
            .unwrap());
        assert!(store
            .link_agent_knows(root, ids[1], g, None, &prov("ak-a", Some(0.5), new))
            .await
            .unwrap());
        assert!(store
            .link_agent_knows(root, ids[2], pr, Some(p.id), &prov("ak-b", Some(0.9), old))
            .await
            .unwrap());
        assert!(store
            .link_agent_knows(
                root,
                ids[3],
                pr,
                Some(Uuid::new_v4()),
                &prov("ak-b", Some(0.99), old)
            )
            .await
            .unwrap());
        assert!(
            !store
                .link_agent_knows(root, ids[0], g, None, &prov("ak-a", Some(0.5), old))
                .await
                .unwrap(),
            "a second call is not a creation"
        );
        assert!(!store
            .link_agent_knows(root, Uuid::new_v4(), g, None, &prov("ak-a", None, old))
            .await
            .unwrap());
        let k = store.agent_knows(root, None, 10).await.unwrap();
        assert_eq!((k.notes, k.available), (vec![ids[1], ids[0]], 2));
        let k = store.agent_knows(root, Some(p.id), 10).await.unwrap();
        assert_eq!(k.notes, vec![ids[2], ids[1], ids[0]]);
        let k = store.agent_knows(root, Some(p.id), 1).await.unwrap();
        assert_eq!(
            (k.notes.clone(), k.available, k.withheld()),
            (vec![ids[2]], 3, 2)
        );
        assert_eq!(
            store
                .release_agent_knows(root, "ak-b", &[ids[2]])
                .await
                .unwrap(),
            1
        );
        assert_eq!(
            store
                .release_agent_knows(root, "ak-b", &[ids[2]])
                .await
                .unwrap(),
            0
        );
        let k = store.agent_knows(root, Some(p.id), 10).await.unwrap();
        assert_eq!(k.notes, vec![ids[2], ids[1], ids[0]]);
        assert_eq!(
            store.release_agent_knows(root, "ak-b", &[]).await.unwrap(),
            1
        );
        let k = store.agent_knows(root, Some(p.id), 10).await.unwrap();
        assert_eq!(k.notes, vec![ids[1], ids[0]]);
        for id in ids {
            store.delete_note(id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.ok();
    }
    // ------------------------------------------------------------------
    // Analytics, sub-lot A2: the synapses of the notes, their energy, their
    // scars. What the three stores agree on (what is specific to obrain, and
    // what the mock cannot be the reference for, is in `tests/obrain_neural.rs`).
    // ------------------------------------------------------------------
    fn close_to(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-3
    }
    async fn a_note_of(store: &dyn GraphStore, p: Uuid, energy: f64) -> Note {
        let mut n = a_note(Some(p), "neural");
        n.energy = energy;
        store.create_note(&n).await.unwrap();
        n
    }
    /// The `SYNAPSE` layer between notes: both directions on creation, the update of an
    /// existing weight (no second edge), the read order (heaviest first), the Hebbian
    /// reinforcement (only notes of one project, `0.5` for a new pair, capped at 1.0), the
    /// weights and pairs of a project, the weakening of one node, and the deletion.
    pub async fn check_neural_synapses(store: &dyn GraphStore) {
        let p = a_project("neural-syn");
        store.create_project(&p).await.unwrap();
        let (a, b, c) = (
            a_note_of(store, p.id, 1.0).await.id,
            a_note_of(store, p.id, 1.0).await.id,
            a_note_of(store, p.id, 1.0).await.id,
        );
        assert_eq!(store.create_synapses(a, &[]).await.unwrap(), 0);
        assert_eq!(
            store
                .create_synapses(a, &[(b, 0.8), (c, 0.6)])
                .await
                .unwrap(),
            4
        );
        assert_eq!(
            store.get_synapses(a).await.unwrap(),
            vec![(b, 0.8), (c, 0.6)]
        );
        assert_eq!(store.get_synapses(b).await.unwrap(), vec![(a, 0.8)]);
        // The same pair again rewrites the weight in both directions.
        assert_eq!(store.create_synapses(a, &[(b, 0.3)]).await.unwrap(), 2);
        assert_eq!(
            store.get_synapses(a).await.unwrap(),
            vec![(c, 0.6), (b, 0.3)]
        );
        assert_eq!(store.get_synapses(b).await.unwrap(), vec![(a, 0.3)]);
        assert!(store.get_synapses(Uuid::new_v4()).await.unwrap().is_empty());
        assert_eq!(store.delete_synapses(Uuid::new_v4()).await.unwrap(), 0);
        let mut w = store.get_all_synapse_weights(Some(p.id)).await.unwrap();
        w.sort_by(|x, y| x.partial_cmp(y).unwrap());
        assert_eq!(w, vec![0.3, 0.3, 0.6, 0.6]);
        // One row per pair, whichever id is first.
        let paires = |v: Vec<(String, String, f64)>| {
            let mut v: Vec<(String, String, String)> = v
                .into_iter()
                .map(|(x, y, w)| {
                    let (lo, hi) = if x < y { (x, y) } else { (y, x) };
                    (lo, hi, format!("{w:.3}"))
                })
                .collect();
            v.sort();
            v
        };
        let mut attendu = vec![
            {
                let (x, y) = (a.to_string(), b.to_string());
                if x < y {
                    (x, y, "0.300".to_string())
                } else {
                    (y, x, "0.300".to_string())
                }
            },
            {
                let (x, y) = (a.to_string(), c.to_string());
                if x < y {
                    (x, y, "0.600".to_string())
                } else {
                    (y, x, "0.600".to_string())
                }
            },
        ];
        attendu.sort();
        assert_eq!(
            paires(store.get_project_note_synapses(p.id, 0.0).await.unwrap()),
            attendu
        );
        assert_eq!(
            store
                .get_project_note_synapses(p.id, 0.5)
                .await
                .unwrap()
                .len(),
            1,
            "the minimum filters"
        );
        // Reinforcement: 0.3 + 0.1, 0.6 + 0.1, and the new pair (b, c) starts at 0.5.
        assert!(store.reinforce_synapses(&[a], 0.1).await.is_err());
        assert_eq!(store.reinforce_synapses(&[a, b, c], 0.1).await.unwrap(), 6);
        let sb = store.get_synapses(b).await.unwrap();
        assert!(sb.iter().any(|s| s.0 == a && close_to(s.1, 0.4)), "{sb:?}");
        assert!(sb.iter().any(|s| s.0 == c && close_to(s.1, 0.5)), "{sb:?}");
        let sa = store.get_synapses(a).await.unwrap();
        assert!(sa.iter().any(|s| s.0 == c && close_to(s.1, 0.7)), "{sa:?}");
        // A note of no project is not reinforced with anything.
        let libre = a_note(None, "no project");
        store.create_note(&libre).await.unwrap();
        assert_eq!(
            store.reinforce_synapses(&[a, libre.id], 0.1).await.unwrap(),
            0
        );
        assert_eq!(
            store
                .reinforce_synapses(&[a, b, Uuid::new_v4()], 0.1)
                .await
                .unwrap(),
            2
        );
        // Weakening `b`: 0.5 - 0.1 and 0.5 - 0.1 are under 0.45 and go; a-b became 0.5 too.
        let avant = store.get_synapses(b).await.unwrap().len();
        assert_eq!(avant, 2);
        let n = store.weaken_node_synapses(b, 0.1, 0.45).await.unwrap();
        assert_eq!(n, 4, "two neighbours, both directions");
        assert!(store.get_synapses(b).await.unwrap().is_empty());
        // `a` keeps its edge to `c`.
        assert_eq!(store.get_synapses(a).await.unwrap().len(), 1);
        assert_eq!(store.delete_synapses(a).await.unwrap(), 2);
        assert!(store.get_synapses(c).await.unwrap().is_empty());
        for id in [a, b, c, libre.id] {
            store.delete_note(id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.ok();
    }
    /// The neighbours of a note, by id, with their weight.
    async fn neighbours(store: &dyn GraphStore, id: Uuid) -> HashMap<Uuid, f64> {
        store.get_synapses(id).await.unwrap().into_iter().collect()
    }
    async fn set_status(store: &dyn GraphStore, id: Uuid, status: NoteStatus) {
        let updated = store.update_note(id, None, None, Some(status), None, None);
        assert!(updated.await.unwrap().is_some());
    }
    /// The degree ceiling of a co-activation (`notes::coactivation::plan_pairs`, one rule for
    /// every store): a note that has `max_degree` outgoing synapses gets no NEW one, from
    /// `reinforce_synapses` nor from `coactivate_session`. The edge it already has is still
    /// reinforced, two notes with room are wired in the same call, and the answer counts the
    /// directed edges really written. An archived edge is not revived on a full note, and keeps
    /// its archive: once there is room it comes back at the weight it had.
    pub async fn check_neural_degree_ceiling(store: &dyn GraphStore) {
        let ceiling = DecayPolicy::default().max_degree;
        let p = a_project("neural-ceiling");
        store.create_project(&p).await.unwrap();
        let mut ids = Vec::new();
        for _ in 0..ceiling + 3 {
            ids.push(a_note_of(store, p.id, 1.0).await.id);
        }
        let (full, x, y) = (ids[0], ids[1], ids[2]);
        let around: Vec<(Uuid, f64)> = ids[3..].iter().map(|id| (*id, 0.6)).collect();
        let known = around[0].0;
        store.create_synapses(full, &around).await.unwrap();
        assert_eq!(neighbours(store, full).await.len(), ceiling);

        // (full, x) and (full, y) are refused, (full, known) is reinforced both ways, and
        // (x, y), (x, known), (y, known) are created both ways.
        let set = [full, x, y, known];
        assert_eq!(store.reinforce_synapses(&set, 0.1).await.unwrap(), 8);
        let of_full = neighbours(store, full).await;
        assert_eq!(of_full.len(), ceiling, "no new edge on a full note");
        assert!(!of_full.contains_key(&x) && !of_full.contains_key(&y));
        assert!(close_to(of_full[&known], 0.7), "{}", of_full[&known]);
        let of_x = neighbours(store, x).await;
        assert_eq!(of_x.len(), 2);
        assert!(close_to(of_x[&y], 0.5) && close_to(of_x[&known], 0.5));

        // The same ceiling for a session: (full, x) refused, (full, known) and (x, known) +0.2.
        let prov = AccountableProvenance::new("co_activation", "3 notes read together").unwrap();
        let written = store
            .coactivate_session(p.id, &[full, x, known], Uuid::new_v4(), &prov)
            .await
            .unwrap();
        assert_eq!(written, 4);
        let of_full = neighbours(store, full).await;
        assert_eq!(of_full.len(), ceiling);
        assert!(close_to(of_full[&known], 0.9), "{}", of_full[&known]);
        assert!(close_to(neighbours(store, x).await[&known], 0.7));

        // An archived pair. `gone` leaves (its edges are archived), `x` takes its place.
        let gone = around[1].0;
        set_status(store, gone, NoteStatus::Archived).await;
        assert_eq!(
            store.archive_inactive_synapses(Some(p.id)).await.unwrap(),
            2
        );
        store.create_synapses(full, &[(x, 0.3)]).await.unwrap();
        assert_eq!(neighbours(store, full).await.len(), ceiling);
        // `gone` comes back: `full` is full again, so the pair is refused...
        set_status(store, gone, NoteStatus::Active).await;
        assert_eq!(
            store.reinforce_synapses(&[full, gone], 0.1).await.unwrap(),
            0
        );
        assert!(neighbours(store, gone).await.is_empty());
        // ...and its archive was left alone: with room, it revives at 0.6, not at 0.5.
        set_status(store, x, NoteStatus::Obsolete).await;
        assert!(store.archive_inactive_synapses(Some(p.id)).await.unwrap() >= 2);
        assert_eq!(
            store.reinforce_synapses(&[full, gone], 0.1).await.unwrap(),
            2
        );
        let of_gone = neighbours(store, gone).await;
        assert!(close_to(of_gone[&full], 0.6), "{}", of_gone[&full]);

        for id in ids {
            store.delete_note(id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.ok();
    }
    /// The LAST free slot of a note goes to the first pair that asks for it, in the order of the
    /// set and not of the ids; the next one is refused in the same call, and again in a later one.
    /// A pair is decided once, however often its notes are repeated in the set. The same for
    /// `reinforce_synapses` and for `coactivate_session`.
    pub async fn check_neural_last_free_slot(store: &dyn GraphStore) {
        async fn wire(store: &dyn GraphStore, p: Uuid, set: &[Uuid], by_a_session: bool) -> usize {
            if !by_a_session {
                return store.reinforce_synapses(set, 0.1).await.unwrap();
            }
            let prov = AccountableProvenance::new("co_activation", "notes read together").unwrap();
            let wired = store.coactivate_session(p, set, Uuid::new_v4(), &prov);
            wired.await.unwrap()
        }
        let ceiling = DecayPolicy::default().max_degree;
        let p = a_project("neural-slot");
        store.create_project(&p).await.unwrap();
        let mut ids = Vec::new();
        for by_a_session in [false, true] {
            let mut n = Vec::new();
            for _ in 0..ceiling + 2 {
                n.push(a_note_of(store, p.id, 1.0).await.id);
            }
            ids.extend(n.iter().copied());
            let hub = n[0];
            let (low, high) = (n[1].min(n[2]), n[1].max(n[2]));
            let around: Vec<(Uuid, f64)> = n[3..].iter().map(|id| (*id, 0.6)).collect();
            store.create_synapses(hub, &around).await.unwrap();
            assert_eq!(neighbours(store, hub).await.len(), ceiling - 1);

            // Once with the higher id first, once with the lower.
            let (first, second) = if by_a_session {
                (low, high)
            } else {
                (high, low)
            };
            let set = [hub, first, first, second];
            // (hub, first) and (first, second), both ways.
            assert_eq!(wire(store, p.id, &set, by_a_session).await, 4);
            let of_hub = neighbours(store, hub).await;
            assert_eq!(of_hub.len(), ceiling);
            assert!(!of_hub.contains_key(&second));
            assert!(close_to(of_hub[&first], 0.5), "{}", of_hub[&first]);
            let of_second = neighbours(store, second).await;
            assert_eq!(of_second.len(), 1);
            assert!(close_to(of_second[&first], 0.5), "{}", of_second[&first]);

            let refused = wire(store, p.id, &[second, hub], by_a_session).await;
            assert_eq!(refused, 0);
            assert_eq!(neighbours(store, hub).await.len(), ceiling);
        }
        for id in ids {
            store.delete_note(id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.ok();
    }
    /// The edges that lead nowhere: an end is an `obsolete` or `archived` note (a `stale` one
    /// keeps its links). The count is directed, read-only, scoped to the edges with an end in the
    /// project given, and says how many were reinforced `protected_after` times. The archive
    /// moves exactly those, a second call finds nothing, and a note that comes back gets its edge
    /// back at the weight it had.
    pub async fn check_neural_dead_ends(store: &dyn GraphStore) {
        let (p, q) = (a_project("neural-dead"), a_project("neural-other"));
        store.create_project(&p).await.unwrap();
        store.create_project(&q).await.unwrap();
        let mut ids = Vec::new();
        for _ in 0..5 {
            ids.push(a_note_of(store, p.id, 1.0).await.id);
        }
        let (a, b, c, d, e) = (ids[0], ids[1], ids[2], ids[3], ids[4]);
        let far = a_note_of(store, q.id, 1.0).await.id;
        store
            .create_synapses(a, &[(b, 0.8), (c, 0.6), (d, 0.4), (e, 0.3)])
            .await
            .unwrap();
        store.create_synapses(b, &[(c, 0.5)]).await.unwrap();
        for _ in 0..DecayPolicy::default().protected_after {
            store.reinforce_synapses(&[a, b], 0.05).await.unwrap();
        }
        assert_eq!(
            store.count_inactive_synapses(Some(p.id)).await.unwrap(),
            (0, 0)
        );

        set_status(store, b, NoteStatus::Archived).await;
        set_status(store, d, NoteStatus::Stale).await;
        set_status(store, e, NoteStatus::Obsolete).await;
        // a-b (proven) and b-c by `b`, a-e by `e`: both directions. a-d keeps its links.
        assert_eq!(
            store.count_inactive_synapses(Some(p.id)).await.unwrap(),
            (6, 2)
        );
        for elsewhere in [q.id, Uuid::new_v4()] {
            assert_eq!(
                store
                    .count_inactive_synapses(Some(elsewhere))
                    .await
                    .unwrap(),
                (0, 0)
            );
            assert_eq!(
                store
                    .archive_inactive_synapses(Some(elsewhere))
                    .await
                    .unwrap(),
                0
            );
        }
        assert_eq!(
            neighbours(store, a).await.len(),
            4,
            "counting wrote nothing"
        );

        assert_eq!(
            store.archive_inactive_synapses(Some(p.id)).await.unwrap(),
            6
        );
        assert_eq!(
            store.count_inactive_synapses(Some(p.id)).await.unwrap(),
            (0, 0)
        );
        assert_eq!(
            store.archive_inactive_synapses(Some(p.id)).await.unwrap(),
            0
        );
        let of_a = neighbours(store, a).await;
        assert_eq!(of_a.len(), 2, "{of_a:?}");
        assert!(close_to(of_a[&c], 0.6) && close_to(of_a[&d], 0.4));
        assert!(neighbours(store, b).await.is_empty());

        // An edge towards another project belongs to the stock of both.
        store.create_synapses(far, &[(e, 0.4)]).await.unwrap();
        for project in [p.id, q.id] {
            assert_eq!(
                store.count_inactive_synapses(Some(project)).await.unwrap(),
                (2, 0)
            );
        }

        // `b` comes back: a reinforcement revives a-b at 0.8 + 3 × 0.05.
        set_status(store, b, NoteStatus::Active).await;
        assert_eq!(store.reinforce_synapses(&[a, b], 0.1).await.unwrap(), 2);
        let of_b = neighbours(store, b).await;
        assert_eq!(of_b.len(), 1);
        assert!(close_to(of_b[&a], 0.95), "{}", of_b[&a]);

        for id in ids.into_iter().chain([far]) {
            store.delete_note(id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.ok();
        store.delete_project(q.id, &q.name).await.ok();
    }
    /// The energy and the scars of a note: a boost adds to the stored energy (capped at 1.0),
    /// the reactivation counter counts the notes it found, a scar is added and capped and
    /// healed, and healing an unknown node answers `false`.
    pub async fn check_neural_energy_and_scars(store: &dyn GraphStore) {
        let p = a_project("neural-energy");
        store.create_project(&p).await.unwrap();
        let n = a_note_of(store, p.id, 0.4).await;
        let m = a_note_of(store, p.id, 1.0).await;
        store.boost_energy(n.id, 0.3).await.unwrap();
        let e = store.get_note(n.id).await.unwrap().unwrap().energy;
        assert!(close_to(e, 0.7), "{e}");
        store.boost_energy(n.id, 0.9).await.unwrap();
        assert!(close_to(
            store.get_note(n.id).await.unwrap().unwrap().energy,
            1.0
        ));
        store.boost_energy(Uuid::new_v4(), 0.5).await.unwrap();
        assert_eq!(store.track_reactivation(&[]).await.unwrap(), 0);
        assert_eq!(
            store
                .track_reactivation(&[n.id, m.id, Uuid::new_v4()])
                .await
                .unwrap(),
            2
        );
        assert_eq!(store.track_reactivation(&[n.id]).await.unwrap(), 1);
        let lue = store.get_note(n.id).await.unwrap().unwrap();
        assert_eq!(lue.reactivation_count, 2);
        assert!(lue.last_reactivated.is_some());
        assert_eq!(
            store
                .get_note(m.id)
                .await
                .unwrap()
                .unwrap()
                .reactivation_count,
            1
        );
        assert_eq!(store.apply_scars(&[], 0.3).await.unwrap(), 0);
        assert_eq!(
            store
                .apply_scars(&[n.id, Uuid::new_v4()], 0.3)
                .await
                .unwrap(),
            1
        );
        assert!(close_to(
            store.get_note(n.id).await.unwrap().unwrap().scar_intensity,
            0.3
        ));
        store.apply_scars(&[n.id], 0.5).await.unwrap();
        store.apply_scars(&[n.id], 0.5).await.unwrap();
        assert!(
            close_to(
                store.get_note(n.id).await.unwrap().unwrap().scar_intensity,
                1.0
            ),
            "capped"
        );
        assert!(store.heal_scars(n.id).await.unwrap());
        assert_eq!(
            store.get_note(n.id).await.unwrap().unwrap().scar_intensity,
            0.0
        );
        assert!(!store.heal_scars(Uuid::new_v4()).await.unwrap());
        for id in [n.id, m.id] {
            store.delete_note(id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.ok();
    }
    // ------------------------------------------------------------------
    // Analytics, the memory layer and its maintenance: the shadow traces, the notes the
    // heuristic wrote, the scope of a protocol. What the stores agree on (what is specific
    // to obrain is in `tests/obrain_memoire.rs`).
    // ------------------------------------------------------------------
    fn a_shadow_trace(
        session: Uuid,
        project: Uuid,
        secs: i64,
        notes: &[Uuid],
    ) -> project_orchestrator::neurons::synaptic_shadow::SynapseShadowTrace {
        use project_orchestrator::neurons::synaptic_shadow::{
            ShadowSeed, ShadowSelection, StopReason, SynapseShadowTrace,
        };
        let t0 = Utc.timestamp_opt(1_700_000_000, 0).unwrap();
        SynapseShadowTrace {
            id: Uuid::new_v4(),
            schema_version: 1,
            layer_version: "conformance".into(),
            session_id: session,
            project_id: project,
            requested_mode: Default::default(),
            effective_mode: Default::default(),
            session_started_at: t0,
            created_at: t0 + Duration::seconds(secs),
            seeds: vec![ShadowSeed {
                note_id: notes[0],
                affinity: 0.5,
            }],
            selected: notes
                .iter()
                .map(|n| ShadowSelection {
                    note_id: *n,
                    score: 0.7,
                    hops: 1,
                    via: None,
                    tokens: 10,
                    explored: false,
                    created_at: None,
                })
                .collect(),
            tokens_used: 10 * notes.len(),
            token_budget: 1200,
            stopped_by: StopReason::Exhausted,
            weights_fingerprint: "w".into(),
            config_fingerprint: "c".into(),
            edges_read: 1,
            rewarded: vec![],
        }
    }
    /// The shadow traces: recorded and read back, the latest `keep` of a session kept, listed by
    /// session (oldest first) and by note (latest first, limited), a reward claimed once.
    pub async fn check_memory_shadow_traces(store: &dyn GraphStore) {
        use project_orchestrator::neurons::synaptic_shadow::ShadowTraceFilter;
        let (s1, s2, pid) = (Uuid::new_v4(), Uuid::new_v4(), Uuid::new_v4());
        let (n1, n2) = (Uuid::new_v4(), Uuid::new_v4());
        let t = [
            a_shadow_trace(s1, pid, 10, &[n1]),
            a_shadow_trace(s1, pid, 20, &[n1, n2]),
            a_shadow_trace(s1, pid, 30, &[n2]),
            a_shadow_trace(s1, pid, 40, &[n1]),
            a_shadow_trace(s2, pid, 5, &[n1]),
        ];
        for x in &t {
            store.record_synapse_shadow_trace(x, 3).await.unwrap();
        }
        assert!(store
            .get_synapse_shadow_trace(t[0].id)
            .await
            .unwrap()
            .is_none());
        assert_eq!(
            store
                .get_synapse_shadow_trace(t[1].id)
                .await
                .unwrap()
                .map(|x| x.id),
            Some(t[1].id)
        );
        let ids = |v: Vec<project_orchestrator::neurons::synaptic_shadow::SynapseShadowTrace>| {
            v.into_iter().map(|x| x.id).collect::<Vec<_>>()
        };
        assert_eq!(
            ids(store
                .list_synapse_shadow_traces(&ShadowTraceFilter::Session(s1))
                .await
                .unwrap()),
            vec![t[1].id, t[2].id, t[3].id]
        );
        assert_eq!(
            ids(store
                .list_synapse_shadow_traces(&ShadowTraceFilter::ContainingNote {
                    note_id: n1,
                    limit: 2
                })
                .await
                .unwrap()),
            vec![t[3].id, t[1].id]
        );
        assert!(store
            .claim_shadow_trace_reward(t[2].id, "task_closure")
            .await
            .unwrap());
        assert!(!store
            .claim_shadow_trace_reward(t[2].id, "task_closure")
            .await
            .unwrap());
        assert!(!store
            .claim_shadow_trace_reward(Uuid::new_v4(), "task_closure")
            .await
            .unwrap());
        assert_eq!(
            store
                .get_synapse_shadow_trace(t[2].id)
                .await
                .unwrap()
                .unwrap()
                .rewarded,
            vec!["task_closure".to_string()]
        );
    }
    /// The notes the heuristic wrote: counted by shape (one shape here, so the order of the
    /// groups is not in question), archived when active and unconfirmed, by scope.
    pub async fn check_memory_auto_observed(store: &dyn GraphStore) {
        let (p, q) = (a_project("auto-p"), a_project("auto-q"));
        store.create_project(&p).await.unwrap();
        store.create_project(&q).await.unwrap();
        let mk = |project: Uuid, by: &str, content: &str| {
            let mut n = a_note(Some(project), content);
            n.created_by = by.to_string();
            n
        };
        let auto = [
            mk(p.id, "system/observation-detector", "0123456789"),
            mk(p.id, "system/rfc-detector", "012345678901234567890"),
            mk(q.id, "system/observation-detector", "ailleurs"),
        ];
        let mut confirmee = mk(p.id, "system/observation-detector", "confirmee");
        confirmee.human_confirmed_at = Some(Utc::now());
        let humaine = mk(p.id, "person", "humaine");
        for n in auto.iter().chain([&confirmee, &humaine]) {
            store.create_note(n).await.unwrap();
        }
        let r = store.auto_observed_report(Some(p.id)).await.unwrap();
        assert_eq!(r.len(), 1, "{r:?}");
        assert_eq!(r[0]["notes"], 3);
        assert_eq!(r[0]["status"], "active");
        // (10 + 21 + 9) / 3, truncated.
        assert_eq!(r[0]["avg_size"], 13);
        assert!(store
            .auto_observed_report(Some(Uuid::new_v4()))
            .await
            .unwrap()
            .is_empty());
        assert_eq!(
            store
                .archive_unconfirmed_auto_observed(Some(p.id))
                .await
                .unwrap(),
            2
        );
        assert_eq!(
            store
                .archive_unconfirmed_auto_observed(Some(p.id))
                .await
                .unwrap(),
            0
        );
        let statut = |id: Uuid| async move { store.get_note(id).await.unwrap().unwrap().status };
        assert_eq!(statut(auto[0].id).await, NoteStatus::Archived);
        assert_eq!(statut(confirmee.id).await, NoteStatus::Active);
        assert_eq!(statut(humaine.id).await, NoteStatus::Active);
        assert_eq!(
            statut(auto[2].id).await,
            NoteStatus::Active,
            "another project"
        );
        assert!(store.archive_unconfirmed_auto_observed(None).await.unwrap() >= 1);
        assert_eq!(statut(auto[2].id).await, NoteStatus::Archived);
        for n in auto.iter().chain([&confirmee, &humaine]) {
            store.delete_note(n.id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.ok();
        store.delete_project(q.id, &q.name).await.ok();
    }
    /// `rescope_protocol` attaches a protocol to a project, then makes it transverse.
    pub async fn check_memory_rescope_protocol(store: &dyn GraphStore) {
        let (p, q) = (a_project("rescope-p"), a_project("rescope-q"));
        store.create_project(&p).await.unwrap();
        store.create_project(&q).await.unwrap();
        let proto = Protocol::new(Some(p.id), "rescope protocol", Uuid::new_v4());
        store.upsert_protocol(&proto).await.unwrap();
        store.rescope_protocol(proto.id, Some(q.id)).await.unwrap();
        assert_eq!(
            store
                .get_protocol(proto.id)
                .await
                .unwrap()
                .unwrap()
                .project_id,
            Some(q.id)
        );
        store.rescope_protocol(proto.id, None).await.unwrap();
        assert_eq!(
            store
                .get_protocol(proto.id)
                .await
                .unwrap()
                .unwrap()
                .project_id,
            None
        );
        store.delete_protocol(proto.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.ok();
        store.delete_project(q.id, &q.name).await.ok();
    }

    /// The life of a claim. Nothing is written without what it stands on. A contradiction or a
    /// withdrawal is told to every deduction that rests on it, directly or not, and undoing it
    /// gives them back. The journal of a node keeps each change, oldest first, with the other
    /// side of a contradiction. Writing a node again changes none of that.
    pub async fn check_claim_is_written_revised_and_restored(store: &dyn GraphStore) {
        use project_orchestrator::epistemic::Change;

        let source = Source {
            id: Uuid::new_v4(),
            kind: SourceKind::Page,
            url: Some("https://example.org/seuil".to_string()),
            sha256: "00".to_string(),
            retrieved_at: at(0),
            motivated_by: None,
        };
        let ingestion = Ingestion::new(&source, "conformance", at(1));
        let read = |statement: &str| {
            Observation::new(&ingestion, statement, EpistemicStatus::Relu, a_frame()).unwrap()
        };
        let (old, new) = (read("le seuil est 3"), read("le seuil est 5"));

        assert!(
            store.create_ingestion(&ingestion).await.is_err(),
            "an ingestion without its source is refused"
        );
        store.create_epistemic_source(&source).await.unwrap();
        assert!(
            store.create_observation(&old).await.is_err(),
            "an observation without its ingestion is refused"
        );
        store.create_ingestion(&ingestion).await.unwrap();
        let mut stray = read("d'une autre source");
        stray.source_id = Uuid::new_v4();
        assert!(
            store.create_observation(&stray).await.is_err(),
            "an ingestion does not carry the observation of another source"
        );
        store.create_observation(&old).await.unwrap();
        store.create_observation(&new).await.unwrap();

        let concluded = |statement: &str, premises: Vec<Uuid>| {
            Deduction::new(statement, "compare", 1, premises).unwrap()
        };
        // The API answers by the reason of a refusal: any other error is a fault of the base.
        let why = |refused: anyhow::Error| refused.downcast::<RevisionError>().unwrap();
        let nobody = Uuid::new_v4();
        let unfounded = concluded("sans appui", vec![old.id, nobody]);
        let refused = store.create_deduction(&unfounded).await.unwrap_err();
        let missing = RevisionError::MissingPremises(vec![nobody]);
        assert_eq!(
            why(refused),
            missing,
            "one absent premise refuses the whole deduction"
        );
        for id in [stray.id, unfounded.id] {
            assert!(
                store.epistemic_standing(id).await.is_err(),
                "what was refused was not written"
            );
        }
        let reached = concluded("atteint à 3", vec![old.id]);
        let alert = concluded("alerte à 3", vec![reached.id]);
        let apart = concluded("atteint à 5", vec![new.id]);
        for d in [&reached, &alert, &apart] {
            store.create_deduction(d).await.unwrap();
        }

        let expect = |standings: [(Uuid, Standing); 5], when: &'static str| async move {
            for (i, (id, expected)) in standings.into_iter().enumerate() {
                assert_eq!(
                    store.epistemic_standing(id).await.unwrap(),
                    expected,
                    "{when}, node {i}"
                );
            }
        };
        let each = |s: [Standing; 5]| {
            let [a, b, c, d, e] = s;
            [
                (old.id, a),
                (new.id, b),
                (reached.id, c),
                (alert.id, d),
                (apart.id, e),
            ]
        };
        use Standing::{Retracted as R, ToRevalidate as T, Valid as V};
        expect(each([V, V, V, V, V]), "written").await;

        let sorted_ids = |mut v: Vec<Uuid>| {
            v.sort();
            v
        };
        let hit = store
            .set_contradiction(old.id, new.id, true, "nouvelle mesure")
            .await
            .unwrap();
        assert_eq!(
            sorted_ids(hit),
            sorted_ids(vec![reached.id, alert.id, apart.id]),
            "what rests on either side"
        );
        expect(each([T, T, T, T, T]), "contested").await;
        // A retried write is not a revision.
        store.create_observation(&old).await.unwrap();
        store.create_deduction(&alert).await.unwrap();
        expect(each([T, T, T, T, T]), "written again while contested").await;
        store
            .set_contradiction(old.id, new.id, false, "tranché")
            .await
            .unwrap();
        expect(each([V, V, V, V, V]), "settled").await;

        let hit = store
            .set_retracted(old.id, true, "page retirée")
            .await
            .unwrap();
        assert_eq!(sorted_ids(hit), sorted_ids(vec![reached.id, alert.id]));
        expect(each([R, V, T, T, V]), "withdrawn").await;
        store.create_observation(&old).await.unwrap();
        expect(each([R, V, T, T, V]), "written again while withdrawn").await;
        let hit = store
            .set_retracted(reached.id, true, "règle retirée")
            .await
            .unwrap();
        assert_eq!(hit, vec![alert.id]);
        store
            .set_retracted(old.id, false, "page revenue")
            .await
            .unwrap();
        expect(
            each([V, V, R, T, V]),
            "the premise is back, the deduction is not",
        )
        .await;
        store
            .set_retracted(reached.id, false, "règle revenue")
            .await
            .unwrap();
        expect(each([V, V, V, V, V]), "restored").await;

        let refused = [
            store.set_retracted(nobody, true, "x").await.unwrap_err(),
            store.epistemic_standing(nobody).await.unwrap_err(),
        ];
        for refused in refused {
            assert_eq!(why(refused), RevisionError::UnknownNode(nobody));
        }
        for (with, expected) in [
            (nobody, RevisionError::UnknownNode(nobody)),
            (old.id, RevisionError::SelfContradiction),
        ] {
            let refused = store.set_contradiction(old.id, with, true, "x").await;
            assert_eq!(why(refused.unwrap_err()), expected);
        }

        // The in-memory store also journals the birth of a node; a base does not.
        let revisions = |node: Uuid| async move {
            let journal = store.revision_journal(node).await.unwrap();
            assert!(journal.iter().all(|e| e.node == node));
            assert!(journal.windows(2).all(|w| w[0].at <= w[1].at));
            journal
                .into_iter()
                .filter(|e| e.change != Change::Added)
                .map(|e| (e.change, e.cause))
                .collect::<Vec<_>>()
        };
        let told = |change: Change, cause: &str| (change, cause.to_string());
        assert_eq!(
            revisions(old.id).await,
            vec![
                told(
                    Change::ContradictionOpened { with: new.id },
                    "nouvelle mesure"
                ),
                told(Change::ContradictionResolved { with: new.id }, "tranché"),
                told(Change::Retracted, "page retirée"),
                told(Change::Restored, "page revenue"),
            ],
            "every change once, none for what was refused"
        );
        assert_eq!(
            revisions(new.id).await,
            vec![
                told(
                    Change::ContradictionOpened { with: old.id },
                    "nouvelle mesure"
                ),
                told(Change::ContradictionResolved { with: old.id }, "tranché"),
            ],
            "the other side tells it from its own"
        );
        assert!(revisions(Uuid::new_v4()).await.is_empty());
    }

    /// The reasoning tree of a protocol run is the last one persisted for it.
    pub async fn check_reasoning_tree_of_a_run(store: &dyn GraphStore) {
        let p = a_project("run-tree");
        store.create_project(&p).await.unwrap();
        let proto = Protocol::new(Some(p.id), "run tree protocol", Uuid::new_v4());
        store.upsert_protocol(&proto).await.unwrap();
        let run = a_run(&proto, None, at(0));
        store.create_protocol_run(&run).await.unwrap();
        let tree = |request: &str| {
            project_orchestrator::reasoning::ReasoningTree::new(request, Some(p.id))
        };

        assert_eq!(store.get_run_reasoning_tree_id(run.id).await.unwrap(), None);
        let first = tree("premier");
        assert_eq!(
            store
                .persist_reasoning_tree(&first, Some("ProtocolRun"), Some(run.id))
                .await
                .unwrap(),
            first.id
        );
        // A tree of nothing, or of a note, is not the run's.
        store
            .persist_reasoning_tree(&tree("de rien"), None, None)
            .await
            .unwrap();
        store
            .persist_reasoning_tree(&tree("d'une note"), Some("Note"), Some(Uuid::new_v4()))
            .await
            .unwrap();
        assert_eq!(
            store.get_run_reasoning_tree_id(run.id).await.unwrap(),
            Some(first.id)
        );
        // Neo4j dates a tree to the millisecond.
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        let last = tree("dernier");
        store
            .persist_reasoning_tree(&last, Some("run"), Some(run.id))
            .await
            .unwrap();
        assert_eq!(
            store.get_run_reasoning_tree_id(run.id).await.unwrap(),
            Some(last.id)
        );
        assert_eq!(
            store
                .get_run_reasoning_tree_id(Uuid::new_v4())
                .await
                .unwrap(),
            None
        );

        store.delete_protocol(proto.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.ok();
    }

    // The block below is main's, word for word but for two imports this module already has (its
    // fixtures `a_workspace` and `a_persona` are not the `a_ws` and `a_persona_of` of the domains
    // above) and for the cleanup of the projects, tolerated as everywhere in this file: a backend
    // may refuse the cascade by name. A change there merges without a conflict elsewhere.
    // ------------------------------------------------------------------
    // Epistemic: consultations (RFC 2026-12 « agents d'espace », §3.4).
    // Nodes of the epistemic layer and ConsultRun have no delete in the
    // trait: they are left behind, on fresh ids, like alerts.
    // ------------------------------------------------------------------

    use project_orchestrator::epistemic::model::{
        CitedNode, ConsultBudget, ConsultOutcome, ConsultRun, ConsultRunUpdate, ConsultScope,
        ConsultStatus, ScopeEntities, VoiceSpend,
    };
    use project_orchestrator::epistemic::{
        Deduction, EpistemicStatus, Ingestion, Observation, RevisionError, Source, SourceKind,
        Standing, TemporalFrame,
    };
    use project_orchestrator::neo4j::models::{
        ChatSessionNode, FunctionNode, PersonaNode, Visibility,
    };

    pub fn a_chat_session() -> ChatSessionNode {
        let now = Utc::now();
        serde_json::from_value(serde_json::json!({
            "id": Uuid::new_v4(),
            "cli_session_id": null,
            "project_slug": null,
            "cwd": "/tmp/conformance",
            "title": "conformance consult",
            "model": "conformance-model",
            "created_at": now,
            "updated_at": now,
        }))
        .expect("a minimal chat session")
    }

    pub fn a_persona(project_id: Option<Uuid>, label: &str) -> PersonaNode {
        let id = Uuid::new_v4();
        serde_json::from_value(serde_json::json!({
            "id": id,
            "project_id": project_id,
            "name": format!("conformance-{label}-{id}"),
            "status": "active",
            "energy": 0.5,
            "success_rate": 0.5,
            "activation_count": 0,
            "created_at": Utc::now(),
        }))
        .expect("a minimal persona")
    }

    pub fn a_workspace(label: &str) -> WorkspaceNode {
        let id = Uuid::new_v4();
        WorkspaceNode {
            id,
            name: format!("conformance {label} {id}"),
            slug: format!("conformance-{label}-{id}"),
            description: None,
            created_at: Utc::now(),
            updated_at: None,
            metadata: serde_json::json!({}),
        }
    }

    pub fn a_function(file_path: &str, name: &str) -> FunctionNode {
        FunctionNode {
            name: name.to_string(),
            visibility: Visibility::Public,
            params: vec![],
            return_type: None,
            generics: vec![],
            is_async: false,
            is_unsafe: false,
            complexity: 1,
            file_path: file_path.to_string(),
            line_start: 1,
            line_end: 2,
            docstring: None,
            owner: None,
        }
    }

    pub fn a_consult_run(scope: ConsultScope, parent: Uuid) -> ConsultRun {
        ConsultRun {
            id: Uuid::new_v4(),
            question: "où vit la politique de permissions ?".to_string(),
            scope,
            scope_reason: "question sans fichier : repli au projet".to_string(),
            status: ConsultStatus::Launched,
            budget: ConsultBudget {
                max_voices: 1,
                max_tokens_per_voice: Some(20_000),
                max_duration_secs: Some(120),
            },
            spent: vec![],
            digest: None,
            motivated_by: parent,
            created_at: at(0),
            completed_at: None,
        }
    }

    fn a_frame() -> TemporalFrame {
        TemporalFrame {
            event_time: None,
            published_at: None,
            ingested_at: at(1),
            requested_at: None,
        }
    }

    /// An observation drawn from a cited graph node: source, ingestion, observation.
    async fn observe_node(
        store: &dyn GraphStore,
        entity_type: &str,
        entity_id: &str,
        content_hash: &str,
    ) -> Observation {
        let source = Source {
            id: Uuid::new_v4(),
            kind: SourceKind::GraphNode {
                entity_type: entity_type.to_string(),
                entity_id: entity_id.to_string(),
            },
            url: None,
            sha256: content_hash.to_string(),
            retrieved_at: at(1),
            motivated_by: None,
        };
        store.create_epistemic_source(&source).await.unwrap();
        let ingestion = Ingestion::new(&source, "consult:conformance", at(1));
        store.create_ingestion(&ingestion).await.unwrap();
        let observation = Observation::new(
            &ingestion,
            format!("{entity_type} {entity_id} tel que lu"),
            EpistemicStatus::Relu,
            a_frame(),
        )
        .unwrap();
        store.create_observation(&observation).await.unwrap();
        observation
    }

    /// A run is created against its parent session and its scope, refused
    /// without either, converges on a retry, records its tree and voices, and
    /// never leaves a final status.
    pub async fn check_consult_run_lifecycle(store: &dyn GraphStore) {
        let project = a_project("consult");
        store.create_project(&project).await.unwrap();
        let parent = a_chat_session();
        let voice = a_chat_session();
        store.create_chat_session(&parent).await.unwrap();
        store.create_chat_session(&voice).await.unwrap();
        let tree = project_orchestrator::reasoning::ReasoningTree::new(
            "conformance consult",
            Some(project.id),
        );
        store
            .persist_reasoning_tree(&tree, None, None)
            .await
            .unwrap();

        let run = a_consult_run(ConsultScope::Project(project.id), parent.id);
        let orphan = a_consult_run(ConsultScope::Project(project.id), Uuid::new_v4());
        assert!(
            store.create_consult_run(&orphan).await.is_err(),
            "a run without its parent session is refused"
        );
        let nowhere = a_consult_run(ConsultScope::Persona(Uuid::new_v4()), parent.id);
        assert!(
            store.create_consult_run(&nowhere).await.is_err(),
            "a run on an absent scope is refused"
        );
        assert!(store.get_consult_trace(orphan.id).await.unwrap().is_none());
        assert!(store.get_consult_trace(nowhere.id).await.unwrap().is_none());

        store.create_consult_run(&run).await.unwrap();
        let mut replay = run.clone();
        replay.question = "réécrite".to_string();
        store.create_consult_run(&replay).await.unwrap();

        let trace = store.get_consult_trace(run.id).await.unwrap().unwrap();
        assert_eq!(trace.run, run, "a retry writes nothing over the run");
        assert_eq!(trace.parent_session, Some(parent.id), "MOTIVATED_BY");
        assert_eq!(
            trace.consulted,
            Some(ConsultScope::Project(project.id)),
            "CONSULTED"
        );
        assert_eq!(trace.activated_tree, None);
        assert!(trace.voices.is_empty());
        assert!(trace.deductions.is_empty());

        // Nothing is linked to what is not there, and nothing is written.
        let bad_tree = ConsultRunUpdate {
            status: Some(ConsultStatus::Deliberating),
            activated_tree: Some(Uuid::new_v4()),
            ..Default::default()
        };
        assert!(store.update_consult_run(run.id, &bad_tree).await.is_err());
        let bad_voice = ConsultRunUpdate {
            status: Some(ConsultStatus::Deliberating),
            add_voices: vec![Uuid::new_v4()],
            ..Default::default()
        };
        assert!(store.update_consult_run(run.id, &bad_voice).await.is_err());
        let unchanged = store.get_consult_trace(run.id).await.unwrap().unwrap();
        assert_eq!(unchanged.run.status, ConsultStatus::Launched);
        assert!(unchanged.voices.is_empty());
        assert!(store
            .update_consult_run(Uuid::new_v4(), &ConsultRunUpdate::default())
            .await
            .is_err());

        let deliberating = store
            .update_consult_run(
                run.id,
                &ConsultRunUpdate {
                    status: Some(ConsultStatus::Deliberating),
                    activated_tree: Some(tree.id),
                    add_voices: vec![voice.id],
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(deliberating.status, ConsultStatus::Deliberating);
        assert_eq!(deliberating.completed_at, None);
        // Adding the same voice twice keeps one edge.
        store
            .update_consult_run(
                run.id,
                &ConsultRunUpdate {
                    add_voices: vec![voice.id],
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        let spent = vec![VoiceSpend {
            session_id: voice.id,
            provider: "anthropic".to_string(),
            model: "conformance-model".to_string(),
            input_tokens: 1_234,
            output_tokens: 567,
            cost_usd: 0.0125,
        }];
        let digest = serde_json::json!({"conclusion": "dans policy.rs", "claims": []});
        let completed = store
            .update_consult_run(
                run.id,
                &ConsultRunUpdate {
                    status: Some(ConsultStatus::Completed),
                    spent: Some(spent.clone()),
                    digest: Some(digest.clone()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(completed.status, ConsultStatus::Completed);
        assert!(
            completed.completed_at.is_some(),
            "a final status is stamped"
        );

        let trace = store.get_consult_trace(run.id).await.unwrap().unwrap();
        assert_eq!(trace.run, completed);
        assert_eq!(trace.run.spent, spent);
        assert_eq!(trace.run.digest, Some(digest));
        assert_eq!(trace.run.question, run.question);
        assert_eq!(trace.run.budget, run.budget);
        assert_eq!(trace.activated_tree, Some(tree.id), "ACTIVATED");
        assert_eq!(trace.voices, vec![voice.id], "VOICED_BY");

        assert!(
            store
                .update_consult_run(
                    run.id,
                    &ConsultRunUpdate {
                        status: Some(ConsultStatus::Failed),
                        ..Default::default()
                    },
                )
                .await
                .is_err(),
            "a final status is never left"
        );
        assert_eq!(
            store
                .get_consult_trace(run.id)
                .await
                .unwrap()
                .unwrap()
                .run
                .status,
            ConsultStatus::Completed
        );

        // The edges go with the nodes: a deleted parent or voice is no longer read back.
        store.delete_chat_session(parent.id).await.unwrap();
        store.delete_chat_session(voice.id).await.unwrap();
        let orphaned = store.get_consult_trace(run.id).await.unwrap().unwrap();
        assert_eq!(
            orphaned.parent_session, None,
            "MOTIVATED_BY went with the parent"
        );
        assert!(orphaned.voices.is_empty(), "VOICED_BY went with the voice");
        assert_eq!(
            orphaned.run.motivated_by, parent.id,
            "the run keeps its own record"
        );
        store.delete_project(project.id, &project.name).await.ok();
    }

    /// A spend that is not a finite number is refused before anything is
    /// written: JSON cannot hold it, and the run would no longer read back.
    pub async fn check_consult_run_refuses_non_finite_spend(store: &dyn GraphStore) {
        let project = a_project("consult-finite");
        store.create_project(&project).await.unwrap();
        let parent = a_chat_session();
        store.create_chat_session(&parent).await.unwrap();
        let spend = |cost: f64| VoiceSpend {
            session_id: parent.id,
            provider: "p".to_string(),
            model: "m".to_string(),
            input_tokens: 1,
            output_tokens: 1,
            cost_usd: cost,
        };

        let mut bad = a_consult_run(ConsultScope::Project(project.id), parent.id);
        bad.spent = vec![spend(f64::NAN)];
        assert!(store.create_consult_run(&bad).await.is_err());
        assert!(store.get_consult_trace(bad.id).await.unwrap().is_none());

        let run = a_consult_run(ConsultScope::Project(project.id), parent.id);
        store.create_consult_run(&run).await.unwrap();
        for cost in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert!(store
                .update_consult_run(
                    run.id,
                    &ConsultRunUpdate {
                        status: Some(ConsultStatus::Deliberating),
                        spent: Some(vec![spend(cost)]),
                        ..Default::default()
                    },
                )
                .await
                .is_err());
        }
        let trace = store.get_consult_trace(run.id).await.unwrap().unwrap();
        assert_eq!(
            trace.run, run,
            "nothing was written, the run still reads back"
        );

        store.delete_chat_session(parent.id).await.unwrap();
        store.delete_project(project.id, &project.name).await.ok();
    }

    /// A graph node cited by a voice becomes an observation whose source is
    /// that node and its content hash; the trace reads it back.
    pub async fn check_observation_sourced_from_a_graph_node(store: &dyn GraphStore) {
        let project = a_project("consult-node");
        store.create_project(&project).await.unwrap();
        let note = a_note(Some(project.id), "la politique vit dans policy.rs");
        store.create_note(&note).await.unwrap();
        let parent = a_chat_session();
        let voice = a_chat_session();
        store.create_chat_session(&parent).await.unwrap();
        store.create_chat_session(&voice).await.unwrap();
        let run = a_consult_run(ConsultScope::Project(project.id), parent.id);
        store.create_consult_run(&run).await.unwrap();
        store
            .update_consult_run(
                run.id,
                &ConsultRunUpdate {
                    add_voices: vec![voice.id],
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        let cited = observe_node(store, "note", &note.id.to_string(), "sha-of-the-note-v1").await;
        assert_eq!(
            store.epistemic_standing(cited.id).await.unwrap(),
            Standing::Valid
        );
        let claim = Deduction::new(
            "la politique de permissions vit dans policy.rs",
            "consult:anthropic/conformance-model",
            1,
            vec![cited.id],
        )
        .unwrap()
        .produced_by(voice.id);
        store.create_deduction(&claim).await.unwrap();

        let trace = store.get_consult_trace(run.id).await.unwrap().unwrap();
        assert_eq!(trace.deductions.len(), 1);
        assert_eq!(
            trace.deductions[0].cited,
            vec![CitedNode {
                observation_id: cited.id,
                entity_type: "note".to_string(),
                entity_id: note.id.to_string(),
                content_hash: "sha-of-the-note-v1".to_string(),
            }]
        );

        store.delete_note(note.id).await.unwrap();
        store.delete_chat_session(parent.id).await.unwrap();
        store.delete_chat_session(voice.id).await.unwrap();
        store.delete_project(project.id, &project.name).await.ok();
    }

    /// A deduction names the voice that produced it (`PRODUCED_BY`), the trace
    /// finds it through that edge, a deduction without provenance stays valid
    /// and outside the trace, and an absent producer refuses the write.
    pub async fn check_deduction_provenance_produced_by(store: &dyn GraphStore) {
        let project = a_project("consult-provenance");
        store.create_project(&project).await.unwrap();
        let parent = a_chat_session();
        let voice = a_chat_session();
        store.create_chat_session(&parent).await.unwrap();
        store.create_chat_session(&voice).await.unwrap();
        let run = a_consult_run(ConsultScope::Project(project.id), parent.id);
        store.create_consult_run(&run).await.unwrap();
        store
            .update_consult_run(
                run.id,
                &ConsultRunUpdate {
                    add_voices: vec![voice.id],
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let premise = observe_node(store, "decision", &Uuid::new_v4().to_string(), "h").await;

        let voiced = Deduction::new("A", "consult:p/m", 2, vec![premise.id])
            .unwrap()
            .produced_by(voice.id);
        store.create_deduction(&voiced).await.unwrap();
        let unvoiced = Deduction::new("B", "sum", 1, vec![premise.id]).unwrap();
        store.create_deduction(&unvoiced).await.unwrap();
        assert_eq!(
            store.epistemic_standing(unvoiced.id).await.unwrap(),
            Standing::Valid,
            "a deduction without provenance stays valid"
        );
        let nobody = Uuid::new_v4();
        let stray = Deduction::new("C", "consult:p/m", 1, vec![premise.id])
            .unwrap()
            .produced_by(nobody);
        let refused = store.create_deduction(&stray).await.unwrap_err();
        assert_eq!(
            refused.downcast::<RevisionError>().unwrap(),
            RevisionError::MissingProducer(nobody),
            "a deduction produced by an absent session is refused"
        );
        assert!(
            store.epistemic_standing(stray.id).await.is_err(),
            "the refused deduction was not written"
        );

        let trace = store.get_consult_trace(run.id).await.unwrap().unwrap();
        let found: Vec<&Deduction> = trace.deductions.iter().map(|t| &t.deduction).collect();
        assert_eq!(
            found,
            vec![&voiced],
            "the trace holds exactly the deduction PRODUCED_BY its voice"
        );
        assert_eq!(found[0].produced_by, Some(voice.id));

        // Replayed with another voice: the provenance is replaced, not doubled.
        let second = a_chat_session();
        store.create_chat_session(&second).await.unwrap();
        store
            .update_consult_run(
                run.id,
                &ConsultRunUpdate {
                    add_voices: vec![second.id],
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let revoiced = voiced.clone().produced_by(second.id);
        store.create_deduction(&revoiced).await.unwrap();
        let trace = store.get_consult_trace(run.id).await.unwrap().unwrap();
        let found: Vec<&Deduction> = trace.deductions.iter().map(|t| &t.deduction).collect();
        assert_eq!(found, vec![&revoiced], "one deduction, one producer");

        store.delete_chat_session(second.id).await.unwrap();
        store.delete_chat_session(parent.id).await.unwrap();
        store.delete_chat_session(voice.id).await.unwrap();
        store.delete_project(project.id, &project.name).await.ok();
    }

    /// Two projects in one workspace, a persona on each, files, a function,
    /// notes and decisions linked to them.
    struct ScopeFixture {
        workspace: WorkspaceNode,
        a: project_orchestrator::neo4j::models::ProjectNode,
        b: project_orchestrator::neo4j::models::ProjectNode,
        persona_a: PersonaNode,
        persona_b: PersonaNode,
        files: Vec<String>,
        /// Notes of A: linked to the file, linked to the function, unlinked.
        notes_a: [Uuid; 3],
        /// The note of B, linked to B's file.
        note_b: Uuid,
        /// Decisions of A: affecting the file, affecting nothing.
        decisions_a: [Uuid; 2],
        /// The decision of B, affecting B's file.
        decision_b: Uuid,
    }

    async fn scope_fixture(store: &dyn GraphStore) -> ScopeFixture {
        let workspace = a_workspace("consult-scope");
        store.create_workspace(&workspace).await.unwrap();
        let a = a_project("consult-scope-a");
        let b = a_project("consult-scope-b");
        for p in [&a, &b] {
            store.create_project(p).await.unwrap();
            store
                .add_project_to_workspace(workspace.id, p.id)
                .await
                .unwrap();
        }
        let root = format!("/conformance/consult/{}", Uuid::new_v4());
        let file_a = format!("{root}/a/policy.rs");
        let file_b = format!("{root}/b/store.rs");
        store
            .upsert_file(&a_file(&file_a, Some(a.id), "ha"))
            .await
            .unwrap();
        store
            .upsert_file(&a_file(&file_b, Some(b.id), "hb"))
            .await
            .unwrap();
        let function = a_function(&file_a, "decide");
        store.upsert_function(&function).await.unwrap();
        let function_id = format!(
            "{}:{}:{}",
            function.file_path, function.name, function.line_start
        );

        let persona_a = a_persona(Some(a.id), "a");
        let persona_b = a_persona(Some(b.id), "b");
        store.create_persona(&persona_a).await.unwrap();
        store.create_persona(&persona_b).await.unwrap();
        store
            .add_persona_file(persona_a.id, &file_a, 0.6)
            .await
            .unwrap();
        store
            .add_persona_function(persona_a.id, &function_id, 0.3)
            .await
            .unwrap();
        store
            .add_persona_file(persona_b.id, &file_b, 0.9)
            .await
            .unwrap();
        store
            .add_persona_file(persona_b.id, &file_a, 0.1)
            .await
            .unwrap();

        let mut notes_a = [Uuid::nil(); 3];
        for (i, slot) in notes_a.iter_mut().enumerate() {
            let note = a_note(Some(a.id), &format!("note {i} de A"));
            store.create_note(&note).await.unwrap();
            *slot = note.id;
        }
        store
            .link_note_to_entity(notes_a[0], &EntityType::File, &file_a, None, None)
            .await
            .unwrap();
        store
            .link_note_to_entity(notes_a[1], &EntityType::Function, &function_id, None, None)
            .await
            .unwrap();
        let note_b = a_note(Some(b.id), "note de B");
        store.create_note(&note_b).await.unwrap();
        store
            .link_note_to_entity(note_b.id, &EntityType::File, &file_b, None, None)
            .await
            .unwrap();

        let mut decisions_a = [Uuid::nil(); 2];
        for (i, slot) in decisions_a.iter_mut().enumerate() {
            let mut d = a_decision_with(&format!("décision {i} de A"));
            d.status = DecisionStatus::Accepted;
            store.create_decision_global(&d, Some(a.id)).await.unwrap();
            *slot = d.id;
        }
        store
            .add_decision_affects(decisions_a[0], "file", &file_a, None)
            .await
            .unwrap();
        // Accepted, not the Deprecated that two checks list database-wide:
        // these decisions come and go while those checks read.
        let mut decision_b = a_decision_with("décision de B");
        decision_b.status = DecisionStatus::Accepted;
        store
            .create_decision_global(&decision_b, Some(b.id))
            .await
            .unwrap();
        store
            .add_decision_affects(decision_b.id, "file", &file_b, None)
            .await
            .unwrap();

        ScopeFixture {
            workspace,
            a,
            b,
            persona_a,
            persona_b,
            files: vec![file_a, file_b],
            notes_a,
            note_b: note_b.id,
            decisions_a,
            decision_b: decision_b.id,
        }
    }

    async fn drop_scope_fixture(store: &dyn GraphStore, f: ScopeFixture) {
        for id in f.notes_a.iter().chain([&f.note_b]) {
            store.delete_note(*id).await.unwrap();
        }
        for id in f.decisions_a.iter().chain([&f.decision_b]) {
            store.delete_decision(*id).await.unwrap();
        }
        store.delete_persona(f.persona_a.id).await.unwrap();
        store.delete_persona(f.persona_b.id).await.unwrap();
        for path in &f.files {
            store.delete_file(path).await.unwrap();
        }
        store.delete_workspace(f.workspace.id).await.unwrap();
        store.delete_project(f.a.id, &f.a.name).await.unwrap();
        store.delete_project(f.b.id, &f.b.name).await.unwrap();
    }

    fn sorted<T: Ord>(items: impl IntoIterator<Item = T>) -> Vec<T> {
        let mut v: Vec<T> = items.into_iter().collect();
        v.sort();
        v
    }

    /// Persona: what is linked to what it knows, at distance ≤ 1. Project:
    /// its notes and decisions. An excluded project yields nothing.
    pub async fn check_scope_entities_persona_and_project(store: &dyn GraphStore) {
        let f = scope_fixture(store).await;

        let persona = store
            .scope_entities(&ConsultScope::Persona(f.persona_a.id), &[])
            .await
            .unwrap();
        assert_eq!(
            persona,
            ScopeEntities {
                notes: sorted([f.notes_a[0], f.notes_a[1]]),
                decisions: vec![f.decisions_a[0]],
            },
            "the notes LINKED_TO and the decisions AFFECTS what persona A KNOWS"
        );

        let project = store
            .scope_entities(&ConsultScope::Project(f.a.id), &[])
            .await
            .unwrap();
        assert_eq!(
            project,
            ScopeEntities {
                notes: sorted(f.notes_a),
                decisions: sorted(f.decisions_a),
            }
        );

        let excluded = store
            .scope_entities(&ConsultScope::Project(f.a.id), &[f.a.id])
            .await
            .unwrap();
        assert_eq!(excluded, ScopeEntities::default(), "consent excludes A");
        // Persona B knows A's file too: A's entities drop when A is excluded.
        let persona_b = store
            .scope_entities(&ConsultScope::Persona(f.persona_b.id), &[f.a.id])
            .await
            .unwrap();
        assert_eq!(
            persona_b,
            ScopeEntities {
                notes: vec![f.note_b],
                decisions: vec![f.decision_b],
            }
        );
        assert_eq!(
            store
                .scope_entities(&ConsultScope::Persona(Uuid::new_v4()), &[])
                .await
                .unwrap(),
            ScopeEntities::default()
        );

        drop_scope_fixture(store, f).await;
    }

    /// Workspace: the union of its projects, minus the projects the parent
    /// session's consent excludes.
    pub async fn check_scope_entities_workspace_consent_exclusion(store: &dyn GraphStore) {
        let f = scope_fixture(store).await;

        let all = store
            .scope_entities(&ConsultScope::Workspace(f.workspace.id), &[])
            .await
            .unwrap();
        assert_eq!(
            all,
            ScopeEntities {
                notes: sorted([f.notes_a[0], f.notes_a[1], f.notes_a[2], f.note_b]),
                decisions: sorted([f.decisions_a[0], f.decisions_a[1], f.decision_b]),
            },
            "a workspace is the union of its projects"
        );

        let without_b = store
            .scope_entities(&ConsultScope::Workspace(f.workspace.id), &[f.b.id])
            .await
            .unwrap();
        assert_eq!(
            without_b,
            ScopeEntities {
                notes: sorted(f.notes_a),
                decisions: sorted(f.decisions_a),
            },
            "an excluded project never enters a workspace scope"
        );

        drop_scope_fixture(store, f).await;
    }

    /// Consent holds on every project an entity is attached to: a note without
    /// project that reached the scope through a file of an excluded project
    /// stays out, so does a decision of two projects when either is excluded,
    /// and so does an entity linked to a file of an excluded project, in
    /// every scope and whether or not the persona knows that file.
    pub async fn check_scope_entities_consent_on_every_attached_project(store: &dyn GraphStore) {
        let f = scope_fixture(store).await;

        // A note of no project, linked to B's file (which persona B knows).
        let loose = a_note(None, "note sans projet sur store.rs");
        store.create_note(&loose).await.unwrap();
        store
            .link_note_to_entity(loose.id, &EntityType::File, &f.files[1], None, None)
            .await
            .unwrap();
        // A decision of a task whose plan belongs to A and to B, on A's file.
        let plan = a_plan(f.a.id, "plan partagé", 1, at(0));
        store.create_plan(&plan).await.unwrap();
        store.link_plan_to_project(plan.id, f.a.id).await.unwrap();
        store.link_plan_to_project(plan.id, f.b.id).await.unwrap();
        let task = a_task(Some("tâche partagée"));
        store.create_task(plan.id, &task).await.unwrap();
        let mut shared = a_decision_with("décision de A et de B");
        shared.status = DecisionStatus::Accepted;
        store.create_decision(task.id, &shared).await.unwrap();
        store
            .add_decision_affects(shared.id, "file", &f.files[0], None)
            .await
            .unwrap();

        let open = store
            .scope_entities(&ConsultScope::Persona(f.persona_b.id), &[])
            .await
            .unwrap();
        assert_eq!(
            open,
            ScopeEntities {
                notes: sorted([f.notes_a[0], f.note_b, loose.id]),
                decisions: sorted([f.decisions_a[0], f.decision_b, shared.id]),
            },
            "a note without project stays in scope when nothing excludes it"
        );
        let without_b = store
            .scope_entities(&ConsultScope::Persona(f.persona_b.id), &[f.b.id])
            .await
            .unwrap();
        assert_eq!(
            without_b,
            ScopeEntities {
                notes: vec![f.notes_a[0]],
                decisions: vec![f.decisions_a[0]],
            },
            "excluding B drops the loose note on B's file and the decision shared with B"
        );
        for excluded in [f.a.id, f.b.id] {
            let persona_a = store
                .scope_entities(&ConsultScope::Persona(f.persona_a.id), &[excluded])
                .await
                .unwrap();
            assert!(
                !persona_a.decisions.contains(&shared.id),
                "the shared decision leaves when {excluded} is excluded: {persona_a:?}"
            );
            let workspace = store
                .scope_entities(&ConsultScope::Workspace(f.workspace.id), &[excluded])
                .await
                .unwrap();
            assert!(
                !workspace.decisions.contains(&shared.id),
                "the shared decision leaves the workspace when {excluded} is excluded"
            );
        }
        // One entity, one verdict (decided on 22/12/2026, PR #1465): consent
        // reads every file an entity is linked to, known to the persona or
        // not, and the same way in the three scopes. A note and a decision of
        // A, each also on B's file (which persona A does not know), are in
        // every scope of A while nothing is excluded, and leave all three
        // when B is.
        let straddling = a_note(Some(f.a.id), "note de A liée aussi au fichier de B");
        store.create_note(&straddling).await.unwrap();
        let mut on_b_too = a_decision_with("décision de A, aussi sur le fichier de B");
        on_b_too.status = DecisionStatus::Accepted;
        store
            .create_decision_global(&on_b_too, Some(f.a.id))
            .await
            .unwrap();
        for path in &f.files {
            store
                .link_note_to_entity(straddling.id, &EntityType::File, path, None, None)
                .await
                .unwrap();
            store
                .add_decision_affects(on_b_too.id, "file", path, None)
                .await
                .unwrap();
        }
        for scope in [
            ConsultScope::Persona(f.persona_a.id),
            ConsultScope::Project(f.a.id),
            ConsultScope::Workspace(f.workspace.id),
        ] {
            let unrestricted = store.scope_entities(&scope, &[]).await.unwrap();
            assert!(
                unrestricted.notes.contains(&straddling.id),
                "nothing excluded, the note is in {scope:?}: {unrestricted:?}"
            );
            assert!(
                unrestricted.decisions.contains(&on_b_too.id),
                "nothing excluded, the decision is in {scope:?}: {unrestricted:?}"
            );
            let b_excluded = store.scope_entities(&scope, &[f.b.id]).await.unwrap();
            assert!(
                !b_excluded.notes.contains(&straddling.id),
                "a note linked to a file of excluded B leaves {scope:?}: {b_excluded:?}"
            );
            assert!(
                !b_excluded.decisions.contains(&on_b_too.id),
                "a decision on a file of excluded B leaves {scope:?}: {b_excluded:?}"
            );
        }
        store.delete_decision(on_b_too.id).await.unwrap();
        store.delete_note(straddling.id).await.unwrap();

        for project in [f.a.id, f.b.id] {
            let scoped = store
                .scope_entities(&ConsultScope::Project(project), &[])
                .await
                .unwrap();
            assert!(
                scoped.decisions.contains(&shared.id),
                "the shared decision belongs to {project}"
            );
        }

        store.delete_plan(plan.id).await.unwrap();
        store.delete_decision(shared.id).await.unwrap();
        store.delete_note(loose.id).await.unwrap();
        drop_scope_fixture(store, f).await;
    }

    /// From notes and decisions up to the personas that know what they touch,
    /// ranked by cumulated KNOWS weight.
    pub async fn check_personas_for_entities(store: &dyn GraphStore) {
        let f = scope_fixture(store).await;

        let ranked = store
            .personas_for_entities(&[f.notes_a[0], f.decisions_a[0], f.note_b, Uuid::new_v4()])
            .await
            .unwrap();
        let ids: Vec<Uuid> = ranked.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids, vec![f.persona_a.id, f.persona_b.id]);
        // A: note→file 0.6 + decision→file 0.6; B: 0.1 + 0.1 + note B→file B 0.9.
        assert!((ranked[0].1 - 1.2).abs() < 1e-9, "{ranked:?}");
        assert!((ranked[1].1 - 1.1).abs() < 1e-9, "{ranked:?}");
        // Through a function, too.
        let via_function = store.personas_for_entities(&[f.notes_a[1]]).await.unwrap();
        assert_eq!(via_function.len(), 1);
        assert_eq!(via_function[0].0, f.persona_a.id);
        assert!((via_function[0].1 - 0.3).abs() < 1e-9);
        assert!(store
            .personas_for_entities(&[f.notes_a[2]])
            .await
            .unwrap()
            .is_empty());

        // Two notes linked to the same file are two paths; an id given twice
        // counts once.
        let twin = a_note(Some(f.a.id), "seconde note sur policy.rs");
        store.create_note(&twin).await.unwrap();
        store
            .link_note_to_entity(twin.id, &EntityType::File, &f.files[0], None, None)
            .await
            .unwrap();
        let ranked = store
            .personas_for_entities(&[f.notes_a[0], twin.id, f.notes_a[0]])
            .await
            .unwrap();
        let ids: Vec<Uuid> = ranked.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids, vec![f.persona_a.id, f.persona_b.id], "{ranked:?}");
        assert!((ranked[0].1 - 1.2).abs() < 1e-9, "A: 0.6 + 0.6, {ranked:?}");
        assert!((ranked[1].1 - 0.2).abs() < 1e-9, "B: 0.1 + 0.1, {ranked:?}");
        store.delete_note(twin.id).await.unwrap();

        drop_scope_fixture(store, f).await;
    }

    /// The effort chosen and the effort applied are kept apart, each cleared alone; a turn
    /// is recorded on its `result` event only, and the stalls are counted by effort.
    pub async fn check_effort_of_a_session_and_its_turns(store: &dyn GraphStore) {
        use project_orchestrator::chat::effort::TurnEffort;
        use project_orchestrator::neo4j::models::ChatEventRecord;
        // The report covers the whole store: this model names this run's rows.
        let model = format!("conformance-{}", Uuid::new_v4());
        let session = project_orchestrator::neo4j::models::ChatSessionNode {
            effort: None,
            effort_applied: None,
            id: Uuid::new_v4(),
            cli_session_id: None,
            project_slug: None,
            workspace_slug: None,
            cwd: "/tmp/conformance".to_string(),
            title: None,
            model: model.clone(),
            created_at: Utc::now(),
            updated_at: Utc::now(),
            message_count: 0,
            total_cost_usd: None,
            conversation_id: None,
            preview: None,
            permission_mode: None,
            add_dirs: None,
            spawned_by: None,
            provider_id: None,
            routed_by: None,
            capabilities: None,
            engine: None,
            resume_token: None,
            execution_place: Default::default(),
            project_inferred: false,
            access: Default::default(),
            owner: None,
            file_scope_lifted: false,
            mirror_of: None,
            routing_pool: None,
            routing_mode: None,
        };
        let id = session.id;
        store.create_chat_session(&session).await.unwrap();
        let read = || async {
            let node = store.get_chat_session(id).await.unwrap().unwrap();
            (node.effort, node.effort_applied)
        };
        assert_eq!(read().await, (None, None));
        assert!(store
            .update_chat_session_effort(id, Some("auto"))
            .await
            .unwrap());
        store
            .set_chat_session_effort_applied(id, Some("medium"))
            .await
            .unwrap();
        assert_eq!(
            read().await,
            (Some("auto".to_string()), Some("medium".to_string()))
        );
        assert!(store.update_chat_session_effort(id, None).await.unwrap());
        assert_eq!(read().await, (None, Some("medium".to_string())));
        store
            .set_chat_session_effort_applied(id, None)
            .await
            .unwrap();
        assert_eq!(read().await, (None, None), "cleared reads as absent");
        assert!(
            !store
                .update_chat_session_effort(Uuid::new_v4(), Some("low"))
                .await
                .unwrap(),
            "an unknown session is said"
        );

        let events = ["result", "assistant_text", "result", "result"]
            .iter()
            .zip(1..)
            .map(|(event_type, seq)| ChatEventRecord {
                id: Uuid::new_v4(),
                session_id: id,
                seq,
                event_type: event_type.to_string(),
                data: "{}".to_string(),
                created_at: Utc::now(),
            })
            .collect();
        store.store_chat_events(id, events).await.unwrap();
        for (seq, effort, tool_calls, stalled) in [
            (1, "low", 0, true),
            (2, "low", 0, true),
            (3, "low", 2, false),
            (4, "high", 0, false),
        ] {
            let turn = TurnEffort {
                effort: effort.to_string(),
                source: "auto".to_string(),
                model: model.clone(),
                tool_calls,
                stalled,
            };
            store.record_turn_effort(id, seq, &turn).await.unwrap();
        }
        let rows: Vec<_> = store
            .turn_effort_stalls()
            .await
            .unwrap()
            .into_iter()
            .filter(|row| row.model == model)
            .map(|row| {
                assert_eq!(row.source, "auto");
                (row.effort, row.turns, row.turns_without_tools, row.stalled)
            })
            .collect();
        assert_eq!(
            rows,
            vec![("high".to_string(), 1, 1, 0), ("low".to_string(), 2, 1, 1)],
            "the event that is not a `result` records nothing"
        );
        store.delete_chat_session(id).await.unwrap();
    }

    /// An outcome moves energy and success rate, both bounded in [0, 1], and
    /// counts one activation.
    pub async fn check_record_persona_outcome(store: &dyn GraphStore) {
        let mut persona = a_persona(None, "outcome");
        persona.energy = 0.95;
        persona.success_rate = 0.5;
        persona.activation_count = 3;
        store.create_persona(&persona).await.unwrap();

        let (energy, rate) = store
            .record_persona_outcome(persona.id, ConsultOutcome::Success)
            .await
            .unwrap();
        assert_eq!(energy, 1.0, "energy is capped at 1");
        assert!((rate - 0.6).abs() < 1e-9);
        let (energy, rate) = store
            .record_persona_outcome(persona.id, ConsultOutcome::Failure)
            .await
            .unwrap();
        assert!((energy - 0.9).abs() < 1e-9);
        assert!((rate - 0.48).abs() < 1e-9);

        let stored = store.get_persona(persona.id).await.unwrap().unwrap();
        assert!((stored.energy - 0.9).abs() < 1e-9);
        assert!((stored.success_rate - 0.48).abs() < 1e-9);
        assert_eq!(stored.activation_count, 5);
        let recent = |at: Option<DateTime<Utc>>| {
            at.is_some_and(|at| (Utc::now() - at).num_seconds().abs() < 300)
        };
        assert!(
            recent(stored.last_activated),
            "last_activated reads back: {:?}",
            stored.last_activated
        );
        assert!(
            recent(stored.updated_at),
            "updated_at reads back: {:?}",
            stored.updated_at
        );

        for _ in 0..12 {
            store
                .record_persona_outcome(persona.id, ConsultOutcome::Failure)
                .await
                .unwrap();
        }
        let stored = store.get_persona(persona.id).await.unwrap().unwrap();
        assert_eq!(stored.energy, 0.0, "energy is floored at 0");
        assert!((0.0..=1.0).contains(&stored.success_rate));

        assert!(store
            .record_persona_outcome(Uuid::new_v4(), ConsultOutcome::Success)
            .await
            .is_err());
        store.delete_persona(persona.id).await.unwrap();
    }

    // ------------------------------------------------------------------
    // Progress: what a milestone and a project count.
    // ------------------------------------------------------------------

    /// The tasks of a milestone are those it includes and those of the plans that target it. A
    /// task reached both ways is ONE task: in the details, the progress, the lists and the
    /// steps, for a milestone of a project and for one of a workspace. Linking twice changes
    /// nothing, and a plan taken off the milestone leaves only what is included directly.
    pub async fn check_milestone_counts_a_task_reached_twice_once(store: &dyn GraphStore) {
        use project_orchestrator::neo4j::models::{
            MilestoneNode, MilestoneStatus, TaskWithPlan, WorkspaceMilestoneNode,
        };
        let p = a_project("milestone-once");
        store.create_project(&p).await.unwrap();
        let targeting = a_plan(p.id, "targets the milestone", 1, at(0));
        let other = a_plan(p.id, "targets nothing", 1, at(1));
        store.create_plan(&targeting).await.unwrap();
        store.create_plan(&other).await.unwrap();
        let task = |title: &str, status: TaskStatus, age: i64| TaskNode {
            status,
            created_at: at(age),
            ..a_task(Some(title))
        };
        // The first is reached twice; the last is in no milestone.
        let both = task("included, and in the plan", TaskStatus::Completed, 0);
        let waiting = task("in the plan", TaskStatus::Pending, 1);
        let stuck = task("in the plan, blocked", TaskStatus::Blocked, 2);
        let direct = task("included only", TaskStatus::InProgress, 3);
        let outside = task("elsewhere", TaskStatus::Pending, 4);
        for t in [&both, &waiting, &stuck] {
            store.create_task(targeting.id, t).await.unwrap();
        }
        for t in [&direct, &outside] {
            store.create_task(other.id, t).await.unwrap();
        }
        for order in 0..2 {
            let step = StepNode {
                id: Uuid::new_v4(),
                order,
                description: format!("conformance step {order}"),
                status: StepStatus::Pending,
                verification: None,
                created_at: Utc::now(),
                updated_at: None,
                completed_at: None,
                execution_context: None,
                persona: None,
            };
            store.create_step(both.id, &step).await.unwrap();
        }

        let own = MilestoneNode {
            id: Uuid::new_v4(),
            title: "of the project".to_string(),
            description: None,
            status: MilestoneStatus::Open,
            target_date: None,
            closed_at: None,
            created_at: at(0),
            project_id: p.id,
        };
        store.create_milestone(&own).await.unwrap();
        let w = a_workspace("milestone-once");
        store.create_workspace(&w).await.unwrap();
        let shared = WorkspaceMilestoneNode {
            id: Uuid::new_v4(),
            workspace_id: w.id,
            title: "of the workspace".to_string(),
            description: None,
            status: MilestoneStatus::Open,
            target_date: None,
            closed_at: None,
            created_at: at(0),
            tags: vec![],
        };
        store.create_workspace_milestone(&shared).await.unwrap();
        for t in [&both, &direct, &both] {
            store.add_task_to_milestone(own.id, t.id).await.unwrap();
            store
                .add_task_to_workspace_milestone(shared.id, t.id)
                .await
                .unwrap();
        }
        for _ in 0..2 {
            store
                .link_plan_to_milestone(targeting.id, own.id)
                .await
                .unwrap();
            store
                .link_plan_to_workspace_milestone(targeting.id, shared.id)
                .await
                .unwrap();
        }

        // Every task has the same priority: the lists go by age.
        let expected = [both.id, waiting.id, stuck.id, direct.id];
        let plans_of = |tasks: &[TaskWithPlan]| -> Vec<(Uuid, Uuid)> {
            tasks.iter().map(|t| (t.task.id, t.plan_id)).collect()
        };
        let with_plans = vec![
            (both.id, targeting.id),
            (waiting.id, targeting.id),
            (stuck.id, targeting.id),
            (direct.id, other.id),
        ];
        let (_, details) = store.get_milestone_details(own.id).await.unwrap().unwrap();
        assert_eq!(details.len(), 4, "the details repeat a task");
        assert_eq!(id_set(&details, |t| t.id), HashSet::from(expected));
        assert_eq!(
            store.get_milestone_progress(own.id).await.unwrap(),
            (4, 1, 1, 1),
            "project milestone: (total, completed, in progress, pending)"
        );
        let listed = store.get_milestone_tasks(own.id).await.unwrap();
        assert_eq!(ids(&listed, |t| t.id), expected);
        let listed = store.get_milestone_tasks_with_plans(own.id).await.unwrap();
        assert_eq!(plans_of(&listed), with_plans);
        let steps = store.get_milestone_steps_batch(own.id).await.unwrap();
        assert_eq!(steps.len(), 1, "a task without steps is not a key");
        let orders: Vec<u32> = steps[&both.id].iter().map(|s| s.order).collect();
        assert_eq!(orders, [0, 1]);

        assert_eq!(
            store
                .get_workspace_milestone_progress(shared.id)
                .await
                .unwrap(),
            (4, 1, 1, 1),
            "workspace milestone: (total, completed, in progress, pending)"
        );
        let listed = store
            .get_workspace_milestone_tasks(shared.id)
            .await
            .unwrap();
        assert_eq!(plans_of(&listed), with_plans);
        let steps = store
            .get_workspace_milestone_steps(shared.id)
            .await
            .unwrap();
        assert_eq!(steps.len(), 1);
        let orders: Vec<u32> = steps[&both.id].iter().map(|s| s.order).collect();
        assert_eq!(orders, [0, 1], "a step is repeated");

        // Off the milestone, the plan takes its tasks with it, but not the included one.
        store
            .unlink_plan_from_milestone(targeting.id, own.id)
            .await
            .unwrap();
        store
            .unlink_plan_from_workspace_milestone(targeting.id, shared.id)
            .await
            .unwrap();
        assert_eq!(
            store.get_milestone_progress(own.id).await.unwrap(),
            (2, 1, 1, 0)
        );
        assert_eq!(
            store
                .get_workspace_milestone_progress(shared.id)
                .await
                .unwrap(),
            (2, 1, 1, 0)
        );

        store.delete_workspace(w.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// The progress of a project counts, after the total, the tasks completed, in progress and
    /// PENDING: a blocked task is in the total only, as for a milestone.
    pub async fn check_project_progress_counts_the_pending_tasks(store: &dyn GraphStore) {
        let p = a_project("project-progress");
        store.create_project(&p).await.unwrap();
        for (k, statuses) in [
            vec![TaskStatus::Completed, TaskStatus::Pending],
            vec![TaskStatus::InProgress, TaskStatus::Pending],
            vec![TaskStatus::Blocked, TaskStatus::Pending],
        ]
        .into_iter()
        .enumerate()
        {
            let plan = a_plan(p.id, "progress plan", 1, at(k as i64));
            store.create_plan(&plan).await.unwrap();
            for status in statuses {
                let task = TaskNode {
                    status,
                    ..a_task(Some("counted"))
                };
                store.create_task(plan.id, &task).await.unwrap();
            }
        }
        assert_eq!(
            store.get_project_progress(p.id).await.unwrap(),
            (6, 1, 1, 3),
            "(total, completed, in progress, pending)"
        );
        assert_eq!(
            store.get_project_progress(Uuid::new_v4()).await.unwrap(),
            (0, 0, 0, 0)
        );
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// The dependencies of a project are those with both ends in it: inside one of its plans as
    /// well as from one plan to another. One with an end in another project is left out.
    pub async fn check_project_dependencies_have_both_ends_in_the_project(store: &dyn GraphStore) {
        let p = a_project("project-dependencies");
        let elsewhere = a_project("project-dependencies-outside");
        store.create_project(&p).await.unwrap();
        store.create_project(&elsewhere).await.unwrap();
        let one = a_plan(p.id, "one", 1, at(0));
        let two = a_plan(p.id, "two", 1, at(1));
        let outside = a_plan(elsewhere.id, "outside", 1, at(2));
        for plan in [&one, &two, &outside] {
            store.create_plan(plan).await.unwrap();
        }
        let first = a_task(Some("first of the plan"));
        let second = a_task(Some("second of the same plan"));
        let third = a_task(Some("of the other plan"));
        let foreign = a_task(Some("of the other project"));
        for (plan, task) in [(&one, &first), (&one, &second), (&two, &third)] {
            store.create_task(plan.id, task).await.unwrap();
        }
        store.create_task(outside.id, &foreign).await.unwrap();
        for (task, on) in [
            (&second, &first),
            (&third, &second),
            (&third, &foreign),
            (&foreign, &first),
        ] {
            store.add_task_dependency(task.id, on.id).await.unwrap();
        }

        let edges = store.get_project_task_dependencies(p.id).await.unwrap();
        let mut expected = vec![(second.id, first.id), (third.id, second.id)];
        expected.sort();
        assert_eq!(edges, expected, "in the order of the ids");
        assert!(store
            .get_project_task_dependencies(Uuid::new_v4())
            .await
            .unwrap()
            .is_empty());

        for x in [&p, &elsewhere] {
            store.delete_project(x.id, &x.name).await.ok();
        }
    }

    /// The counters of many entities at once give each status its own: interrupted work is not
    /// pending. An unknown id counts nothing.
    pub async fn check_progress_batch_gives_each_status_its_counter(store: &dyn GraphStore) {
        use project_orchestrator::neo4j::models::{
            MilestoneNode, MilestoneStatus, ProgressKind, TaskCounts,
        };
        let p = a_project("progress-batch");
        store.create_project(&p).await.unwrap();
        let w = a_workspace("progress-batch");
        store.create_workspace(&w).await.unwrap();
        let plan = a_plan(p.id, "one task per status", 1, at(0));
        store.create_plan(&plan).await.unwrap();
        for status in [
            TaskStatus::Completed,
            TaskStatus::InProgress,
            TaskStatus::Blocked,
            TaskStatus::Pending,
            TaskStatus::Failed,
            TaskStatus::Interrupted,
        ] {
            let task = TaskNode {
                status,
                ..a_task(Some("counted"))
            };
            store.create_task(plan.id, &task).await.unwrap();
        }
        let milestone = MilestoneNode {
            id: Uuid::new_v4(),
            title: "of the batch".to_string(),
            description: None,
            status: MilestoneStatus::Open,
            target_date: None,
            closed_at: None,
            created_at: at(0),
            project_id: p.id,
        };
        store.create_milestone(&milestone).await.unwrap();
        store
            .link_plan_to_milestone(plan.id, milestone.id)
            .await
            .unwrap();
        let shared = WorkspaceMilestoneNode {
            id: Uuid::new_v4(),
            workspace_id: w.id,
            title: "of the batch too".to_string(),
            description: None,
            status: MilestoneStatus::Open,
            target_date: None,
            closed_at: None,
            created_at: at(0),
            tags: vec![],
        };
        store.create_workspace_milestone(&shared).await.unwrap();
        store
            .link_plan_to_workspace_milestone(plan.id, shared.id)
            .await
            .unwrap();
        let one_each = TaskCounts {
            total: 6,
            completed: 1,
            in_progress: 1,
            blocked: 1,
            pending: 1,
            failed: 1,
            interrupted: 1,
        };
        let unknown = Uuid::new_v4();
        for (kind, id) in [
            (ProgressKind::Plan, plan.id),
            (ProgressKind::Project, p.id),
            (ProgressKind::Milestone, milestone.id),
            (ProgressKind::WorkspaceMilestone, shared.id),
        ] {
            let counts = store
                .get_progress_batch(kind, &[id, unknown])
                .await
                .unwrap();
            assert_eq!(counts[&id], one_each, "{kind:?}");
            assert_eq!(counts[&unknown], TaskCounts::default(), "{kind:?}");
        }
        store.delete_workspace(w.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// A plan can belong to several projects of one workspace. The lists of that workspace show
    /// the plan, and its tasks, once; and nothing of a project outside it.
    pub async fn check_a_workspace_lists_a_shared_plan_and_its_tasks_once(store: &dyn GraphStore) {
        let w = a_workspace("shared-plan");
        store.create_workspace(&w).await.unwrap();
        let (one, two) = (a_project("shared-one"), a_project("shared-two"));
        let outside = a_project("shared-outside");
        for p in [&one, &two, &outside] {
            store.create_project(p).await.unwrap();
        }
        for p in [&one, &two] {
            store.add_project_to_workspace(w.id, p.id).await.unwrap();
        }
        let shared = a_plan(one.id, "in both projects", 1, at(0));
        store.create_plan(&shared).await.unwrap();
        store.link_plan_to_project(shared.id, one.id).await.unwrap();
        store.link_plan_to_project(shared.id, two.id).await.unwrap();
        let foreign = a_plan(outside.id, "outside the workspace", 1, at(1));
        store.create_plan(&foreign).await.unwrap();
        let task = a_task(Some("of the shared plan"));
        store.create_task(shared.id, &task).await.unwrap();
        let elsewhere = a_task(Some("of the plan outside"));
        store.create_task(foreign.id, &elsewhere).await.unwrap();

        let slug = Some(w.slug.as_str());
        let (plans, total) = store
            .list_plans_filtered(None, slug, None, None, None, None, 10, 0, None, "desc")
            .await
            .unwrap();
        assert_eq!((ids(&plans, |p| p.id), total), (vec![shared.id], 1));
        let (tasks, total) = store
            .list_all_tasks_filtered(
                None, None, slug, None, None, None, None, None, 10, 0, None, "desc",
            )
            .await
            .unwrap();
        assert_eq!((ids(&tasks, |t| t.task.id), total), (vec![task.id], 1));

        store.delete_workspace(w.id).await.unwrap();
        for p in [&one, &two, &outside] {
            store.delete_project(p.id, &p.name).await.ok();
        }
    }

    // ------------------------------------------------------------------
    // What releases and milestones link, and the lists over many plans.
    // ------------------------------------------------------------------

    /// A release includes tasks and commits, each one once. An unknown end links nothing and
    /// fails nothing. A commit taken off, a task or a commit deleted, leave it the rest; a
    /// release deleted leaves what it included.
    pub async fn check_release_links(store: &dyn GraphStore) {
        /// The tasks and the commits of its details, sorted: one that is repeated shows.
        async fn held(store: &dyn GraphStore, release: Uuid) -> (Vec<Uuid>, Vec<String>) {
            let details = store.get_release_details(release).await.unwrap();
            let (found, tasks, commits) = details.expect("the release is there");
            assert_eq!(found.id, release);
            let tasks = tasks.iter().map(|t| t.id);
            (
                sorted(tasks),
                sorted(commits.iter().map(|c| c.hash.clone())),
            )
        }

        let p = a_project("release-links");
        store.create_project(&p).await.unwrap();
        let plan = a_plan(p.id, "of the release", 1, at(0));
        store.create_plan(&plan).await.unwrap();
        let task = |title: &str, priority: i32, age: i64| TaskNode {
            priority: Some(priority),
            created_at: at(age),
            ..a_task(Some(title))
        };
        let low = task("low", 1, 0);
        let high = task("high", 9, 1);
        let later = task("low, later", 1, 2);
        let outside = task("in no release", 9, 3);
        for t in [&low, &high, &later, &outside] {
            store.create_task(plan.id, t).await.unwrap();
        }
        let (first, second) = (a_commit("release first"), a_commit("release second"));
        for c in [&first, &second] {
            store.create_commit(c).await.unwrap();
        }
        let r = a_release(p.id, "1.0.0", 0);
        let next = a_release(p.id, "2.0.0", 1);
        for release in [&r, &next] {
            store.create_release(release).await.unwrap();
        }
        for t in [&later, &low, &high, &low] {
            store.add_task_to_release(r.id, t.id).await.unwrap();
        }
        for c in [&first, &second, &first] {
            store.add_commit_to_release(r.id, &c.hash).await.unwrap();
        }
        store.add_task_to_release(next.id, low.id).await.unwrap();
        store
            .add_commit_to_release(next.id, &second.hash)
            .await
            .unwrap();
        // Unknown ends.
        let unknown = Uuid::new_v4();
        let no_commit = a_commit("never created").hash;
        store.add_task_to_release(r.id, unknown).await.unwrap();
        store.add_task_to_release(unknown, low.id).await.unwrap();
        store.add_commit_to_release(r.id, &no_commit).await.unwrap();
        store
            .add_commit_to_release(unknown, &first.hash)
            .await
            .unwrap();

        let commits = sorted([first.hash.clone(), second.hash.clone()]);
        assert_eq!(
            held(store, r.id).await,
            (sorted([low.id, high.id, later.id]), commits)
        );
        let listed = store.get_release_tasks(r.id).await.unwrap();
        assert_eq!(
            ids(&listed, |t| t.id),
            [high.id, low.id, later.id],
            "by priority, then age"
        );
        assert!(store.get_release_details(unknown).await.unwrap().is_none());
        assert!(store.get_release_tasks(unknown).await.unwrap().is_empty());

        // Taken off, then off again; one that was never there.
        for hash in [&first.hash, &first.hash, &no_commit] {
            store.remove_commit_from_release(r.id, hash).await.unwrap();
        }
        assert_eq!(held(store, r.id).await.1, [second.hash.as_str()]);

        // Deleted: gone from both releases.
        store.delete_task(low.id).await.unwrap();
        store.delete_commit(&second.hash).await.unwrap();
        assert_eq!(
            held(store, r.id).await,
            (sorted([high.id, later.id]), vec![])
        );
        assert_eq!(held(store, next.id).await, (vec![], vec![]));

        store.delete_release(r.id).await.unwrap();
        assert!(store.get_release_details(r.id).await.unwrap().is_none());
        assert!(store.get_release_tasks(r.id).await.unwrap().is_empty());
        for t in [&high, &later] {
            assert!(store.get_task(t.id).await.unwrap().is_some());
        }

        store.delete_release(next.id).await.unwrap();
        store.delete_commit(&first.hash).await.unwrap();
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// A milestone holds what is still there and still linked: a task or a plan deleted, or
    /// taken off, takes nothing else away; an unknown end links nothing. A milestone deleted
    /// leaves its tasks and its plans. The same for a project's and for a workspace's.
    pub async fn check_milestone_links_follow_what_they_link(store: &dyn GraphStore) {
        /// The tasks of both milestones, in their order.
        async fn held(store: &dyn GraphStore, own: Uuid, shared: Uuid) -> [Vec<Uuid>; 2] {
            let own = store.get_milestone_tasks(own).await.unwrap();
            let shared = store.get_workspace_milestone_tasks(shared).await.unwrap();
            [ids(&own, |t| t.id), ids(&shared, |t| t.task.id)]
        }

        let p = a_project("milestone-links");
        store.create_project(&p).await.unwrap();
        let w = a_workspace("milestone-links");
        store.create_workspace(&w).await.unwrap();
        let plan = a_plan(p.id, "targets both", 1, at(0));
        let empty = a_plan(p.id, "targets both, holds nothing", 1, at(1));
        let other = a_plan(p.id, "targets nothing", 1, at(2));
        for x in [&plan, &empty, &other] {
            store.create_plan(x).await.unwrap();
        }
        let task = |title: &str, age: i64| TaskNode {
            created_at: at(age),
            ..a_task(Some(title))
        };
        let of_plan = task("of the plan", 0);
        let kept = task("included", 1);
        let gone = task("included, then deleted", 2);
        store.create_task(plan.id, &of_plan).await.unwrap();
        for t in [&kept, &gone] {
            store.create_task(other.id, t).await.unwrap();
        }
        let own = MilestoneNode {
            id: Uuid::new_v4(),
            title: "of the project".to_string(),
            description: None,
            status: MilestoneStatus::Open,
            target_date: None,
            closed_at: None,
            created_at: at(0),
            project_id: p.id,
        };
        store.create_milestone(&own).await.unwrap();
        let shared = WorkspaceMilestoneNode {
            id: Uuid::new_v4(),
            workspace_id: w.id,
            title: "of the workspace".to_string(),
            description: None,
            status: MilestoneStatus::Open,
            target_date: None,
            closed_at: None,
            created_at: at(0),
            tags: vec![],
        };
        store.create_workspace_milestone(&shared).await.unwrap();

        let unknown = Uuid::new_v4();
        for (milestone, linked) in [
            (own.id, plan.id),
            (own.id, empty.id),
            (own.id, unknown),
            (unknown, plan.id),
        ] {
            store
                .link_plan_to_milestone(linked, milestone)
                .await
                .unwrap();
        }
        for (milestone, linked) in [
            (shared.id, plan.id),
            (shared.id, empty.id),
            (shared.id, unknown),
            (unknown, plan.id),
        ] {
            store
                .link_plan_to_workspace_milestone(linked, milestone)
                .await
                .unwrap();
        }
        for linked in [kept.id, gone.id, unknown] {
            store.add_task_to_milestone(own.id, linked).await.unwrap();
            store
                .add_task_to_workspace_milestone(shared.id, linked)
                .await
                .unwrap();
        }
        store.add_task_to_milestone(unknown, kept.id).await.unwrap();
        let release = a_release(p.id, "1.0.0", 0);
        store.create_release(&release).await.unwrap();
        store
            .add_task_to_release(release.id, kept.id)
            .await
            .unwrap();
        store
            .add_task_to_workspace_milestone(unknown, kept.id)
            .await
            .unwrap();
        let included = |task: Uuid| {
            let milestone = shared.id;
            project_orchestrator::graph::links::HandLink::WorkspaceMilestoneTask { milestone, task }
        };
        // Nothing to take off: a plan that targets nothing, a task that is there by its plan.
        store
            .unlink_plan_from_milestone(other.id, own.id)
            .await
            .unwrap();
        store.unlink(&included(of_plan.id)).await.unwrap();
        let all = vec![of_plan.id, kept.id, gone.id];
        assert_eq!(held(store, own.id, shared.id).await, [all.clone(), all]);
        // The plans themselves, the latest first: one without a task is linked too. And what each is linked to.
        let both = [
            MilestoneRef::OfProject(own.id),
            MilestoneRef::OfWorkspace(shared.id),
        ];
        let plans = |of: MilestoneRef| async move {
            let plans = store.list_plans_of_milestone(of).await.unwrap();
            ids(&plans, |p| p.id)
        };
        let goals = |of: Uuid| async move {
            let of = WorksToward::Plan(of);
            store.list_milestones_of(of).await.unwrap()
        };
        // Those where a task was put by itself; one that is there by its plan, or in a release, is not.
        let put_in = |task: Uuid| async move {
            let of = WorksToward::Task(task);
            store.list_milestones_of(of).await.unwrap()
        };
        for of in both {
            assert_eq!(plans(of).await, [empty.id, plan.id], "{of:?}");
        }
        assert_eq!(goals(plan.id).await, both);
        assert_eq!(goals(empty.id).await, both);
        assert_eq!(put_in(kept.id).await, both);
        assert!(put_in(of_plan.id).await.is_empty());
        for nothing in [other.id, unknown] {
            assert!(goals(nothing).await.is_empty(), "{nothing}");
            assert!(put_in(nothing).await.is_empty(), "{nothing}");
            let nowhere = MilestoneRef::OfProject(nothing);
            assert!(plans(nowhere).await.is_empty(), "{nothing}");
        }

        store.delete_task(gone.id).await.unwrap();
        store.delete_plan(empty.id).await.unwrap();
        for of in both {
            assert_eq!(plans(of).await, [plan.id], "{of:?}");
        }
        let rest = vec![of_plan.id, kept.id];
        assert_eq!(
            held(store, own.id, shared.id).await,
            [rest.clone(), rest.clone()]
        );
        store.unlink(&included(kept.id)).await.unwrap();
        assert_eq!(put_in(kept.id).await, both[..1]);
        assert_eq!(
            held(store, own.id, shared.id).await,
            [rest, vec![of_plan.id]]
        );

        store.delete_milestone(own.id).await.unwrap();
        assert_eq!(goals(plan.id).await, both[1..]);
        assert!(plans(both[0]).await.is_empty());
        assert!(store.get_milestone_details(own.id).await.unwrap().is_none());
        assert_eq!(
            store.get_milestone_progress(own.id).await.unwrap(),
            (0, 0, 0, 0)
        );
        assert_eq!(
            held(store, own.id, shared.id).await,
            [vec![], vec![of_plan.id]]
        );
        store.delete_workspace_milestone(shared.id).await.unwrap();
        assert_eq!(
            store
                .get_workspace_milestone_progress(shared.id)
                .await
                .unwrap(),
            (0, 0, 0, 0)
        );
        let nothing: [Vec<Uuid>; 2] = Default::default();
        assert_eq!(held(store, own.id, shared.id).await, nothing);
        for id in [plan.id, other.id] {
            assert!(store.get_plan(id).await.unwrap().is_some());
        }
        for id in [of_plan.id, kept.id] {
            assert!(store.get_task(id).await.unwrap().is_some());
        }

        store.delete_workspace(w.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// The list of plans. A status in either spelling, no status meaning all of them; both
    /// bounds of the priority included; a text looked for in the title and the description
    /// whatever the case, a blank one filtering nothing. The total counts what passes the
    /// filters, whatever the page. The project named is the scope, whatever the workspace.
    pub async fn check_plan_list_filters(store: &dyn GraphStore) {
        let p = a_project("plan-filters");
        let elsewhere = a_project("plan-filters-elsewhere");
        for x in [&p, &elsewhere] {
            store.create_project(x).await.unwrap();
        }
        let w = a_workspace("plan-filters");
        store.create_workspace(&w).await.unwrap();
        store
            .add_project_to_workspace(w.id, elsewhere.id)
            .await
            .unwrap();
        let plan = |title: &str, description: &str, status: PlanStatus, priority: i32| PlanNode {
            description: description.to_string(),
            status,
            ..a_plan(p.id, title, priority, at(i64::from(priority)))
        };
        let draft = plan("Alpha", "the first", PlanStatus::Draft, 1);
        let running = plan("beta", "after ALPHA", PlanStatus::InProgress, 5);
        let done = plan("gamma", "the last", PlanStatus::Completed, 9);
        let foreign = a_plan(elsewhere.id, "alpha elsewhere", 5, at(0));
        for x in [&draft, &running, &done, &foreign] {
            store.create_plan(x).await.unwrap();
        }

        let list = |statuses: Option<&'static [&'static str]>,
                    (min, max): (Option<i32>, Option<i32>),
                    search: Option<&'static str>| async move {
            let statuses = statuses.map(|s| s.iter().map(|x| x.to_string()).collect());
            let (plans, total) = store
                .list_plans_filtered(
                    Some(p.id),
                    None,
                    statuses,
                    min,
                    max,
                    search,
                    10,
                    0,
                    Some("priority"),
                    "asc",
                )
                .await
                .unwrap();
            assert_eq!(total, plans.len());
            ids(&plans, |x| x.id)
        };
        const ANY: (Option<i32>, Option<i32>) = (None, None);
        let all = vec![draft.id, running.id, done.id];
        assert_eq!(list(None, ANY, None).await, all);
        assert_eq!(list(Some(&[]), ANY, None).await, all, "no status named");
        assert_eq!(
            list(Some(&["draft", "in_progress"]), ANY, None).await,
            [draft.id, running.id]
        );
        assert_eq!(list(Some(&["InProgress"]), ANY, None).await, [running.id]);
        assert!(list(Some(&["no_such_status"]), ANY, None).await.is_empty());
        assert_eq!(
            list(None, (Some(5), None), None).await,
            [running.id, done.id]
        );
        assert_eq!(
            list(None, (None, Some(5)), None).await,
            [draft.id, running.id]
        );
        assert_eq!(list(None, (Some(5), Some(5)), None).await, [running.id]);
        assert_eq!(
            list(None, ANY, Some("aLPHa")).await,
            [draft.id, running.id],
            "in the title of one, in the description of the other"
        );
        assert_eq!(list(None, ANY, Some("  ")).await, all, "a blank search");
        assert_eq!(
            list(Some(&["draft", "completed"]), (Some(1), Some(5)), Some("a")).await,
            [draft.id],
            "every filter at once"
        );

        let page = |project: Option<Uuid>,
                    workspace: Option<String>,
                    limit: usize,
                    offset: usize| async move {
            let (plans, total) = store
                .list_plans_filtered(
                    project,
                    workspace.as_deref(),
                    None,
                    None,
                    None,
                    None,
                    limit,
                    offset,
                    Some("status"),
                    "desc",
                )
                .await
                .unwrap();
            (ids(&plans, |x| x.id), total)
        };
        let own = Some(p.id);
        let slug = Some(w.slug.clone());
        assert_eq!(
            page(own, slug.clone(), 10, 0).await,
            (vec![running.id, draft.id, done.id], 3),
            "by status, as it is stored: InProgress, Draft, Completed"
        );
        assert_eq!(page(own, None, 1, 1).await, (vec![draft.id], 3));
        assert_eq!(page(own, None, 10, 3).await, (vec![], 3), "past the end");
        assert_eq!(page(None, slug, 10, 0).await, (vec![foreign.id], 1));
        let nowhere = Some(format!("no-such-workspace-{}", w.id));
        assert_eq!(page(None, nowhere, 10, 0).await, (vec![], 0));
        assert_eq!(
            page(Some(Uuid::new_v4()), None, 10, 0).await,
            (vec![], 0),
            "an unknown project"
        );

        store.delete_workspace(w.id).await.unwrap();
        for x in [&p, &elsewhere] {
            store.delete_project(x.id, &x.name).await.ok();
        }
    }

    /// The list of tasks: the filters of the list of plans, the tags (a task carries ALL of
    /// those named) and the assignee; the order of each key, in both directions, and the one
    /// without a key, which is that of a project's tasks; and with each task, its plan. The
    /// plan named is the scope, whatever the project.
    pub async fn check_task_list_filters(store: &dyn GraphStore) {
        let p = a_project("task-filters");
        store.create_project(&p).await.unwrap();
        let one = a_plan(p.id, "one", 1, at(0));
        let two = PlanNode {
            status: PlanStatus::InProgress,
            ..a_plan(p.id, "two", 1, at(1))
        };
        for x in [&one, &two] {
            store.create_plan(x).await.unwrap();
        }
        let task =
            |title: &str, status: TaskStatus, priority: Option<i32>, tags: &[&str], age| TaskNode {
                status,
                priority,
                tags: tags.iter().map(|t| t.to_string()).collect(),
                created_at: at(age),
                ..a_task(Some(title))
            };
        let a = task("c", TaskStatus::Pending, Some(5), &["x", "y"], 0);
        let b = task("a", TaskStatus::InProgress, None, &["x"], 1);
        let c = task("b", TaskStatus::Blocked, Some(5), &["y"], 2);
        let d = task("d", TaskStatus::Completed, Some(1), &[], 3);
        for (plan, t) in [(&one, &a), (&one, &b), (&two, &c), (&two, &d)] {
            store.create_task(plan.id, t).await.unwrap();
        }
        // The last update of each, in this order.
        for (t, agent) in [(&d, "one"), (&b, "two"), (&a, "one"), (&c, "three")] {
            let assigned = UpdateTaskRequest {
                assigned_to: Some(agent.to_string()),
                ..Default::default()
            };
            store.update_task(t.id, &assigned).await.unwrap();
            // The clock of a Mac counts microseconds, and the store in memory makes two updates in one.
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }

        #[derive(Clone, Copy, Default)]
        struct Asked {
            statuses: Option<&'static [&'static str]>,
            min: Option<i32>,
            max: Option<i32>,
            tags: Option<&'static [&'static str]>,
            assigned_to: Option<&'static str>,
        }
        let owned = |v: Option<&'static [&'static str]>| -> Option<Vec<String>> {
            v.map(|s| s.iter().map(|x| x.to_string()).collect())
        };
        let list = |q: Asked, sort_by: Option<&'static str>, order: &'static str| async move {
            let (tasks, total) = store
                .list_all_tasks_filtered(
                    None,
                    Some(p.id),
                    None,
                    owned(q.statuses),
                    q.min,
                    q.max,
                    owned(q.tags),
                    q.assigned_to,
                    10,
                    0,
                    sort_by,
                    order,
                )
                .await
                .unwrap();
            assert_eq!(total, tasks.len());
            ids(&tasks, |t| t.task.id)
        };
        let kept = |q: Asked| list(q, Some("created_at"), "asc");
        let any = Asked::default();
        assert_eq!(kept(any).await, [a.id, b.id, c.id, d.id]);
        let q = Asked {
            statuses: Some(&["pending", "InProgress"]),
            ..any
        };
        assert_eq!(kept(q).await, [a.id, b.id], "a status in either spelling");
        let q = Asked {
            statuses: Some(&[]),
            tags: Some(&[]),
            ..any
        };
        assert_eq!(kept(q).await.len(), 4, "no status and no tag named");
        let q = Asked {
            min: Some(1),
            max: Some(4),
            ..any
        };
        assert_eq!(kept(q).await, [d.id], "a task without a priority has 0");
        let q = Asked {
            max: Some(0),
            ..any
        };
        assert_eq!(kept(q).await, [b.id]);
        let q = Asked {
            tags: Some(&["x"]),
            ..any
        };
        assert_eq!(kept(q).await, [a.id, b.id]);
        let q = Asked {
            tags: Some(&["y", "x"]),
            ..any
        };
        assert_eq!(kept(q).await, [a.id], "all of the tags");
        let q = Asked {
            assigned_to: Some("one"),
            ..any
        };
        assert_eq!(kept(q).await, [a.id, d.id]);
        let q = Asked {
            statuses: Some(&["pending", "completed"]),
            min: Some(2),
            tags: Some(&["y"]),
            assigned_to: Some("one"),
            ..any
        };
        assert_eq!(kept(q).await, [a.id], "every filter at once");

        // Each key, in both directions. The priority has a tie, which goes by id in both.
        let default = [a.id, c.id, d.id, b.id];
        assert_eq!(
            list(any, None, "asc").await,
            default,
            "the direction is moot"
        );
        assert_eq!(list(any, None, "desc").await, default);
        let tie = sorted([a.id, c.id]);
        for (key, ascending) in [
            ("title", [b.id, c.id, a.id, d.id]),
            ("status", [c.id, d.id, b.id, a.id]),
            ("created_at", [a.id, b.id, c.id, d.id]),
            ("updated_at", [d.id, b.id, a.id, c.id]),
        ] {
            assert_eq!(list(any, Some(key), "asc").await, ascending, "{key} asc");
            let mut descending = ascending;
            descending.reverse();
            assert_eq!(list(any, Some(key), "desc").await, descending, "{key} desc");
        }
        assert_eq!(
            list(any, Some("priority"), "asc").await,
            [b.id, d.id, tie[0], tie[1]]
        );
        assert_eq!(
            list(any, Some("priority"), "desc").await,
            [tie[0], tie[1], d.id, b.id]
        );
        assert_eq!(
            list(any, Some("no_such_field"), "asc").await,
            default,
            "an unknown key: the default, its age in the direction asked for"
        );
        assert_eq!(
            list(any, Some("no_such_field"), "desc").await,
            [c.id, a.id, d.id, b.id]
        );
        let of_project = store.get_project_tasks(p.id).await.unwrap();
        assert_eq!(ids(&of_project, |t| t.id), default);
        assert!(store
            .get_project_tasks(Uuid::new_v4())
            .await
            .unwrap()
            .is_empty());

        // One page, the scope, and the plan of each task.
        let page = |plan: Option<Uuid>, limit: usize, offset: usize| async move {
            let (tasks, total) = store
                .list_all_tasks_filtered(
                    plan,
                    Some(p.id),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    limit,
                    offset,
                    None,
                    "desc",
                )
                .await
                .unwrap();
            let of = |t: &project_orchestrator::neo4j::models::TaskWithPlan| {
                let status = t.plan_status.clone().unwrap_or_default();
                (t.task.id, t.plan_id, t.plan_title.clone(), status)
            };
            (tasks.iter().map(of).collect::<Vec<_>>(), total)
        };
        let row = |t: &TaskNode, plan: &PlanNode, status: &str| {
            (t.id, plan.id, plan.title.clone(), status.to_string())
        };
        assert_eq!(
            page(None, 2, 1).await,
            (
                vec![row(&c, &two, "in_progress"), row(&d, &two, "in_progress")],
                4
            )
        );
        assert_eq!(
            page(Some(one.id), 10, 0).await,
            (vec![row(&a, &one, "draft"), row(&b, &one, "draft")], 2)
        );
        assert_eq!(page(Some(Uuid::new_v4()), 10, 0).await, (vec![], 0));

        store.delete_project(p.id, &p.name).await.ok();
    }

    /// The milestones of every workspace, or of one, with the workspace of each: by target
    /// date (an absent one first), then title. A status in either spelling.
    pub async fn check_workspace_milestones_across_workspaces(store: &dyn GraphStore) {
        let (one, two) = (a_workspace("across-one"), a_workspace("across-two"));
        for w in [&one, &two] {
            store.create_workspace(w).await.unwrap();
        }
        let milestone =
            |w: &WorkspaceNode, title: &str, day: Option<i64>, status| WorkspaceMilestoneNode {
                id: Uuid::new_v4(),
                workspace_id: w.id,
                title: title.to_string(),
                description: None,
                status,
                target_date: day.map(at),
                closed_at: None,
                created_at: at(0),
                tags: vec![],
            };
        let undated = milestone(&two, "z", None, MilestoneStatus::Open);
        let soon = milestone(&two, "a", Some(100), MilestoneStatus::InProgress);
        let soon_too = milestone(&one, "b", Some(100), MilestoneStatus::Completed);
        let late = milestone(&one, "a", Some(900), MilestoneStatus::Open);
        for m in [&late, &soon_too, &soon, &undated] {
            store.create_workspace_milestone(m).await.unwrap();
        }
        let row = |m: &WorkspaceMilestoneNode, w: &WorkspaceNode| {
            (m.id, w.id.to_string(), w.name.clone(), w.slug.clone())
        };
        // The instance may hold the milestones of other suites: they are left out.
        let mine = HashSet::from([undated.id, soon.id, soon_too.id, late.id]);
        let list = |of: Option<Uuid>, status: Option<&'static str>, limit: usize, offset: usize| {
            let mine = &mine;
            async move {
                let found = store
                    .list_all_workspace_milestones_filtered(of, status, limit, offset)
                    .await
                    .unwrap();
                let found = found.into_iter().filter(|(m, ..)| mine.contains(&m.id));
                found
                    .map(|(m, id, name, slug)| (m.id, id, name, slug))
                    .collect::<Vec<_>>()
            }
        };
        assert_eq!(
            list(None, None, 100_000, 0).await,
            [
                row(&undated, &two),
                row(&soon, &two),
                row(&soon_too, &one),
                row(&late, &one)
            ]
        );
        assert_eq!(
            list(Some(one.id), None, 10, 0).await,
            [row(&soon_too, &one), row(&late, &one)]
        );
        assert_eq!(list(Some(one.id), None, 1, 1).await, [row(&late, &one)]);
        for spelling in ["in_progress", "InProgress"] {
            assert_eq!(
                list(None, Some(spelling), 100_000, 0).await,
                [row(&soon, &two)]
            );
            let count = store.count_all_workspace_milestones(Some(two.id), Some(spelling));
            assert_eq!(count.await.unwrap(), 1, "{spelling}");
        }
        assert!(list(Some(Uuid::new_v4()), None, 10, 0).await.is_empty());
        for (of, status, expected) in [
            (one.id, None, 2),
            (two.id, None, 2),
            (one.id, Some("open"), 1),
            (one.id, Some("in_progress"), 0),
            (Uuid::new_v4(), None, 0),
        ] {
            let count = store.count_all_workspace_milestones(Some(of), status);
            assert_eq!(count.await.unwrap(), expected, "{status:?}");
        }
        assert!(
            store
                .count_all_workspace_milestones(None, None)
                .await
                .unwrap()
                >= 4
        );

        for w in [&one, &two] {
            store.delete_workspace(w.id).await.unwrap();
        }
    }

    // ------------------------------------------------------------------
    // What the work on a task leaves: decisions, commits, executions of agents, what a
    // protocol run produced, the mark of a third party (obrain: `decision.rs`, `commit.rs`,
    // `planrun.rs`, `protocolrun.rs`).
    // ------------------------------------------------------------------

    /// The decisions of a task: where each one is listed, with its task and its project. A
    /// decision of an unknown task is refused, and nothing is written.
    pub async fn check_task_decisions_and_their_lists(store: &dyn GraphStore) {
        let (p, plan) = task_fixture(store, "task-decisions").await;
        let other = a_project("task-decisions-other");
        store.create_project(&other).await.unwrap();
        let w = a_workspace("task-decisions");
        store.create_workspace(&w).await.unwrap();
        store.add_project_to_workspace(w.id, p.id).await.unwrap();
        let (one, two) = (a_task(Some("one")), a_task(Some("two")));
        for t in [&one, &two] {
            store.create_task(plan.id, t).await.unwrap();
        }
        let decided = |text: &str, seconds: i64, status: DecisionStatus| DecisionNode {
            decided_at: at(seconds),
            status,
            ..a_decision_with(text)
        };

        let orphan = decided("of an unknown task", 0, DecisionStatus::Accepted);
        let error = store
            .create_decision(Uuid::new_v4(), &orphan)
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("not found"),
            "the route turns these words into a 404: {error}"
        );
        assert!(store.get_decision(orphan.id).await.unwrap().is_none());

        let asked = decided("asked", 10, DecisionStatus::Accepted);
        let pending = decided("pending", 20, DecisionStatus::Proposed);
        // The same instant: the larger id comes first.
        let later = decided("later", 30, DecisionStatus::Accepted);
        let direct = decided("of the project", 30, DecisionStatus::Accepted);
        let elsewhere = decided("of the other project", 40, DecisionStatus::Accepted);
        let nowhere = decided("of no project", 50, DecisionStatus::Accepted);
        for (task, d) in [(&one, &asked), (&one, &pending), (&two, &later)] {
            store.create_decision(task.id, d).await.unwrap();
        }
        for (project, d) in [
            (Some(p.id), &direct),
            (Some(other.id), &elsewhere),
            (None, &nowhere),
        ] {
            store.create_decision_global(d, project).await.unwrap();
        }
        let mine = [&asked, &pending, &later, &direct, &elsewhere, &nowhere].map(|d| d.id);

        let row = |d: &DecisionNode, task: Option<&TaskNode>, project: Option<&ProjectNode>| {
            (d.id, task.map(|t| t.id), project.map(|p| p.id))
        };
        let list = |status: DecisionStatus,
                    project: Option<Uuid>,
                    workspace: Option<String>,
                    limit: usize,
                    offset: usize| async move {
            let (items, total) = store
                .list_decisions_by_status(status, project, workspace.as_deref(), limit, offset)
                .await
                .unwrap();
            let rows = items
                .iter()
                .map(|i| (i.decision.id, i.task_id, i.project_id));
            (rows.collect::<Vec<_>>(), total)
        };
        let mut of_p = vec![
            row(&later, Some(&two), Some(&p)),
            row(&direct, None, Some(&p)),
        ];
        of_p.sort_by_key(|(id, ..)| std::cmp::Reverse(*id));
        of_p.push(row(&asked, Some(&one), Some(&p)));
        let accepted = DecisionStatus::Accepted;
        assert_eq!(
            list(accepted.clone(), Some(p.id), None, 10, 0).await,
            (of_p.clone(), 3)
        );
        assert_eq!(
            list(accepted.clone(), None, Some(w.slug.clone()), 10, 0).await,
            (of_p.clone(), 3)
        );
        assert_eq!(
            list(accepted.clone(), Some(p.id), None, 1, 1).await,
            (vec![of_p[1]], 3)
        );
        let (all, total) = list(accepted.clone(), None, None, 100_000, 0).await;
        assert!(total >= 5, "{total}");
        let all: Vec<_> = all.into_iter().filter(|r| mine.contains(&r.0)).collect();
        assert_eq!(all[0], row(&nowhere, None, None));
        assert_eq!(all[1], row(&elsewhere, None, Some(&other)));
        assert_eq!(all[2..], of_p);

        let details = store.get_task_with_full_details(one.id).await.unwrap();
        let details = details.expect("the task is there").decisions;
        assert_eq!(
            id_set(&details, |d| d.id),
            HashSet::from([asked.id, pending.id])
        );
        assert_eq!(details.len(), 2);
        let every = store.list_every_decision().await.unwrap().into_iter();
        let every = every.map(|d| d.id).filter(|id| mine.contains(id));
        let mut twins = [later.id, direct.id];
        twins.sort_by_key(|id| std::cmp::Reverse(*id));
        let expected = [[nowhere.id, elsewhere.id], twins, [pending.id, asked.id]];
        assert_eq!(every.collect::<Vec<_>>(), expected.concat());
        assert_eq!(
            store
                .get_decision_project_ids(&[asked.id, direct.id, nowhere.id, Uuid::new_v4()])
                .await
                .unwrap(),
            HashMap::from([(asked.id, p.id), (direct.id, p.id)])
        );
        for (d, project) in [(&later, Some(p.id.to_string())), (&nowhere, None)] {
            assert_eq!(
                store.get_decision_project_id(d.id).await.unwrap(),
                project,
                "{}",
                d.description
            );
        }

        // Another status: another list, the same place in it as its date says.
        store
            .update_decision(pending.id, None, None, None, Some(accepted.clone()))
            .await
            .unwrap();
        of_p.insert(2, row(&pending, Some(&one), Some(&p)));
        assert_eq!(list(accepted, Some(p.id), None, 10, 0).await, (of_p, 4));
        let proposed = list(DecisionStatus::Proposed, Some(p.id), None, 10, 0).await;
        assert_eq!(proposed, (vec![], 0));

        for id in mine {
            store.delete_decision(id).await.unwrap();
        }
        store.delete_workspace(w.id).await.unwrap();
        for p in [&p, &other] {
            store.delete_project(p.id, &p.name).await.ok();
        }
    }

    /// The commits that resolve a task: each one once, the latest first. A link to something
    /// unknown is none. A deleted commit takes its links with it, a deleted task leaves the
    /// commits there.
    pub async fn check_task_commits_are_linked_once(store: &dyn GraphStore) {
        let (p, plan) = task_fixture(store, "task-commits").await;
        let (task, other) = (a_task(Some("resolved")), a_task(Some("other")));
        for t in [&task, &other] {
            store.create_task(plan.id, t).await.unwrap();
        }
        let dated = |label: &str, seconds: i64| CommitNode {
            timestamp: at(seconds),
            ..a_commit(label)
        };
        // Two of the same instant: the larger hash comes first.
        let old = dated("old", 0);
        let mut twins = [dated("twin", 10), dated("twin", 10)];
        twins.sort_by(|a, b| b.hash.cmp(&a.hash));
        let [first, second] = twins;
        for c in [&old, &first, &second] {
            store.create_commit(c).await.unwrap();
        }
        for c in [&old, &second, &first, &second] {
            store.link_commit_to_task(&c.hash, task.id).await.unwrap();
        }
        store
            .link_commit_to_task_from(&first.hash, task.id, "git_window")
            .await
            .unwrap();
        store
            .link_commit_to_task(&first.hash, other.id)
            .await
            .unwrap();
        store
            .link_commit_to_task(&a_commit("never written").hash, task.id)
            .await
            .unwrap();
        store
            .link_commit_to_task(&old.hash, Uuid::new_v4())
            .await
            .unwrap();
        let of = |task: Uuid| async move {
            let commits = store.get_task_commits(task).await.unwrap();
            commits.into_iter().map(|c| c.hash).collect::<Vec<_>>()
        };
        assert_eq!(
            of(task.id).await,
            [&first.hash, &second.hash, &old.hash].map(String::as_str)
        );
        assert_eq!(of(other.id).await, [first.hash.as_str()]);
        assert!(of(Uuid::new_v4()).await.is_empty());

        store.delete_commit(&second.hash).await.unwrap();
        let left = [first.hash.as_str(), old.hash.as_str()];
        assert_eq!(of(task.id).await, left);
        // Written again, it is linked to nothing.
        store.create_commit(&second).await.unwrap();
        assert_eq!(of(task.id).await, left);
        store.delete_task(task.id).await.unwrap();
        assert!(of(task.id).await.is_empty());
        assert_eq!(of(other.id).await, [first.hash.as_str()]);
        for c in [&old, &first, &second] {
            assert!(store.get_commit(&c.hash).await.unwrap().is_some());
            store.delete_commit(&c.hash).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// The executions of agents in a run of a plan: what is known at launch, what closing one
    /// writes (an outcome nobody gives erases nothing), its verification, those still running,
    /// and the figures of the breakdown over a window of time.
    pub async fn check_agent_executions_of_a_run(store: &dyn GraphStore) {
        let (p, plan) = task_fixture(store, "agent-executions").await;
        let task = a_task(Some("executed"));
        store.create_task(plan.id, &task).await.unwrap();
        let run = RunnerState::new(Uuid::new_v4(), plan.id, 1, TriggerSource::Manual);
        store.create_plan_run(&run).await.unwrap();
        // An hour of its own: the breakdown counts every execution of the base.
        let start = at(-i64::from(Uuid::new_v4().as_fields().0));
        let end = start + Duration::hours(1);
        let launched = |minutes: i64| AgentExecutionNode {
            started_at: start + Duration::minutes(minutes),
            ..AgentExecutionNode::new(run.run_id, task.id)
        };
        let read = |id: Uuid| async move {
            let all = store.get_agent_executions_for_run(run.run_id).await;
            let one = all.unwrap().into_iter().find(|ae| ae.id == id);
            serde_json::to_value(one.expect("it is one of the run")).unwrap()
        };
        let json = |ae: &AgentExecutionNode| serde_json::to_value(ae).unwrap();

        let mut verified = AgentExecutionNode {
            session_id: Some(Uuid::new_v4()),
            persona_profile: "reviewer".to_string(),
            execution_type: ExecutionType::GateRetry,
            provider_id: "codex".to_string(),
            model_requested: Some("requested".to_string()),
            routed_by: "persona".to_string(),
            route_rule: Some("runner.simple".to_string()),
            task_class: Some("simple".to_string()),
            base_sha: Some("abc".to_string()),
            routing_decision_id: Some(Uuid::new_v4()),
            ..launched(0)
        };
        store.create_agent_execution(&verified).await.unwrap();
        assert_eq!(read(verified.id).await, json(&verified), "as launched");

        verified = AgentExecutionNode {
            status: AgentExecutionStatus::Completed,
            completed_at: Some(start + Duration::minutes(3)),
            cost_usd: 1.5,
            duration_secs: 30.0,
            tools_used: r#"{"Bash":2}"#.to_string(),
            files_modified: vec!["src/é.rs".to_string()],
            commits: vec!["c1".to_string(), "c2".to_string()],
            vector_json: Some("{}".to_string()),
            report_json: Some(r#"{"ok":true}"#.to_string()),
            model: Some("ran".to_string()),
            tokens_in: Some(100),
            tokens_out: Some(10),
            num_turns: Some(4),
            cost_basis: Some("reported".to_string()),
            ..verified
        };
        store.update_agent_execution(&verified).await.unwrap();
        assert_eq!(read(verified.id).await, json(&verified), "as closed");
        // Sent again by a caller that knows less: the figures are its own, the rest stays.
        store
            .update_agent_execution(&AgentExecutionNode {
                id: verified.id,
                status: AgentExecutionStatus::Failed,
                cost_usd: 2.0,
                duration_secs: 31.0,
                ..launched(9)
            })
            .await
            .unwrap();
        verified = AgentExecutionNode {
            status: AgentExecutionStatus::Failed,
            cost_usd: 2.0,
            duration_secs: 31.0,
            tools_used: "{}".to_string(),
            files_modified: vec![],
            commits: vec![],
            ..verified
        };
        assert_eq!(
            read(verified.id).await,
            json(&verified),
            "nothing is erased"
        );
        for (checks, passed) in [
            (r#"{"passed":true}"#, true),
            // A shape that gives no verdict leaves the last one.
            (r#"{"note":"é"}"#, true),
        ] {
            store
                .record_agent_execution_verification(verified.id, checks)
                .await
                .unwrap();
            verified.verification_json = Some(checks.to_string());
            verified.verification_passed = Some(passed);
            assert_eq!(read(verified.id).await, json(&verified), "{checks}");
        }

        // Two of the same instant, listed by id; one that runs, one at the end of the window.
        let mut twins = [launched(5), launched(5)];
        twins.sort_by_key(|ae| ae.id);
        let [mut retried, mut unpriced] = twins;
        let (running, outside) = (launched(7), launched(60));
        for ae in [&outside, &running, &unpriced, &retried] {
            store.create_agent_execution(ae).await.unwrap();
        }
        let mine = [&verified, &retried, &unpriced, &running, &outside].map(|ae| ae.id);
        let listed = store.get_agent_executions_for_run(run.run_id).await;
        assert_eq!(ids(&listed.unwrap(), |ae| ae.id), mine);
        let still = store.list_running_agent_executions().await.unwrap();
        let still: Vec<Uuid> = ids(&still, |ae| ae.id)
            .into_iter()
            .filter(|id| mine.contains(id))
            .collect();
        assert_eq!(still, mine[1..]);

        for (ae, basis, attempt, seconds) in [
            (&mut retried, "subscription", 2, 10.0),
            (&mut unpriced, "unknown", 1, 20.0),
        ] {
            ae.status = AgentExecutionStatus::Completed;
            ae.cost_usd = 3.0;
            ae.duration_secs = seconds;
            ae.cost_basis = Some(basis.to_string());
            // Set at launch: an update does not change it.
            ae.attempt = attempt;
            store.update_agent_execution(ae).await.unwrap();
        }
        let retried_attempt = read(retried.id).await["attempt"].clone();
        assert_eq!(retried_attempt, 1, "the attempt is that of the launch");
        // (key, executions, marginal, notional, unknown, tokens, verified at first, median)
        type Row = (
            String,
            u64,
            f64,
            f64,
            u64,
            (Option<u64>, Option<u64>),
            Option<f64>,
            Option<f64>,
        );
        let breakdown = |by: CostGroupBy| async move {
            let rows = store.agent_execution_cost_breakdown(by, start, end).await;
            rows.unwrap()
                .into_iter()
                .map(|r| {
                    let tokens = (r.tokens.input, r.tokens.output);
                    let (marginal, notional) = (r.cost.marginal_usd, r.cost.notional_usd);
                    let rate = r.verified_first_attempt_rate;
                    let (unknown, median) = (r.cost.unknown_count, r.median_duration_secs);
                    (
                        r.key,
                        r.executions,
                        marginal,
                        notional,
                        unknown,
                        tokens,
                        rate,
                        median,
                    )
                })
                .collect::<Vec<Row>>()
        };
        let row = |key: &str, of_verified: bool| -> Row {
            let key = key.to_string();
            if of_verified {
                let tokens = (Some(100), Some(10));
                (key, 1, 2.0, 0.0, 0, tokens, Some(1.0), Some(31.0))
            } else {
                // The lower of the two durations: `percentileDisc(0.5)`.
                (key, 2, 0.0, 3.0, 1, (None, None), Some(0.0), Some(10.0))
            }
        };
        for (by, of_verified, of_the_others) in [
            (CostGroupBy::Model, "ran", "unknown"),
            (CostGroupBy::Provider, "codex", "claude-code"),
            (CostGroupBy::TaskClass, "simple", "unclassified"),
            (CostGroupBy::RoutedBy, "persona", "default"),
        ] {
            let mut expected = vec![row(of_verified, true), row(of_the_others, false)];
            expected.sort_by(|a, b| a.0.cmp(&b.0));
            assert_eq!(breakdown(by).await, expected, "{by:?}");
        }

        // An execution that does not exist is not created by an update.
        let absent = launched(1);
        store.update_agent_execution(&absent).await.unwrap();
        store
            .record_agent_execution_verification(absent.id, "{}")
            .await
            .unwrap();
        // They outlive the task.
        store.delete_task(task.id).await.unwrap();
        let listed = store.get_agent_executions_for_run(run.run_id).await;
        assert_eq!(ids(&listed.unwrap(), |ae| ae.id), mine);
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// What a protocol run produced: notes and decisions, each one once, dated by its first
    /// link, with the start of its text, cut between two characters.
    pub async fn check_what_a_protocol_run_produced(store: &dyn GraphStore) {
        let p = a_project("run-outcomes");
        store.create_project(&p).await.unwrap();
        let protocol = Protocol::new(Some(p.id), "produces", Uuid::new_v4());
        store.upsert_protocol(&protocol).await.unwrap();
        let run = a_run(&protocol, None, at(0));
        store.create_protocol_run(&run).await.unwrap();
        // The two bytes of « é » are on each side of the 200th.
        let note = a_note(Some(p.id), &format!("{}é, and more", "a".repeat(199)));
        store.create_note(&note).await.unwrap();
        let exactly_200_bytes = "é".repeat(100);
        let decision = a_decision_with(&exactly_200_bytes);
        store
            .create_decision_global(&decision, Some(p.id))
            .await
            .unwrap();
        assert!(store.get_run_outcomes(run.id).await.unwrap().is_empty());

        for (kind, id) in [("Note", note.id), ("decision", decision.id)] {
            let linked = store.create_produced_during(kind, id, run.id).await;
            assert!(linked.unwrap(), "{kind}");
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        let outcomes = store.get_run_outcomes(run.id).await.unwrap();
        let seen: Vec<_> = outcomes
            .iter()
            .map(|a| (a.entity_type.as_str(), a.entity_id, a.summary.clone()))
            .collect();
        assert_eq!(
            seen,
            [
                ("note", note.id, format!("{}...", "a".repeat(199))),
                ("decision", decision.id, exactly_200_bytes)
            ]
        );
        assert!(outcomes[0].produced_at < outcomes[1].produced_at);

        let again = store.create_produced_during("note", note.id, run.id).await;
        assert!(again.unwrap(), "it is linked");
        for (id, run_id) in [(Uuid::new_v4(), run.id), (note.id, Uuid::new_v4())] {
            let linked = store.create_produced_during("Note", id, run_id).await;
            assert!(!linked.unwrap(), "one of the two does not exist");
        }
        assert!(store
            .create_produced_during("task", note.id, run.id)
            .await
            .is_err());
        let after = store.get_run_outcomes(run.id).await.unwrap();
        assert_eq!(after.len(), outcomes.len());
        for (after, before) in after.iter().zip(&outcomes) {
            assert_eq!(after.entity_id, before.entity_id);
            assert_eq!(after.produced_at, before.produced_at, "the first date");
        }

        assert!(store.delete_note(note.id).await.unwrap());
        let after = store.get_run_outcomes(run.id).await.unwrap();
        assert_eq!(ids(&after, |a| a.entity_id), [decision.id]);
        assert!(store
            .get_run_outcomes(Uuid::new_v4())
            .await
            .unwrap()
            .is_empty());
        store.delete_decision(decision.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.ok();
    }

    fn a_dated_session(age: i64) -> ChatSessionNode {
        ChatSessionNode {
            created_at: at(age),
            ..a_chat_session()
        }
    }

    /// The tasks and the plans that a session is linked to, each with where the link comes from:
    /// sorted, for the reference states no order.
    fn sourced(links: &LinkedSessionInfo) -> [Vec<(Uuid, &str)>; 2] {
        let tasks = links.linked_tasks.iter();
        let plans = links.linked_plans.iter();
        let mut both = [
            tasks.map(|t| (t.id, t.source.as_str())).collect::<Vec<_>>(),
            plans.map(|p| (p.id, p.source.as_str())).collect(),
        ];
        both.iter_mut().for_each(|v| v.sort_unstable());
        both
    }

    /// The links between a session and the work, read from both ends. The runner links a session
    /// to the tasks it executed there; an association, to a task or to a plan. Each link counts
    /// once per source: a task that is linked in both ways comes twice.
    pub async fn check_session_links(store: &dyn GraphStore) {
        let (p, plan) = task_fixture(store, "session-links").await;
        let direct = a_plan(p.id, "linked directly", 0, at(1));
        store.create_plan(&direct).await.unwrap();
        let (executed, chosen) = (a_task(Some("executed")), a_task(None));
        for task in [&executed, &chosen] {
            store.create_task(plan.id, task).await.unwrap();
        }
        let [older, session, alone] = [1, 2, 3].map(a_dated_session);
        for s in [&older, &session, &alone] {
            store.create_chat_session(s).await.unwrap();
        }
        let run = RunnerState::new(Uuid::new_v4(), plan.id, 1, TriggerSource::Manual);
        store.create_plan_run(&run).await.unwrap();
        // The second attempt of the session is the same link; an execution with no session is none.
        for s in [Some(older.id), Some(session.id), Some(session.id), None] {
            let execution = AgentExecutionNode {
                session_id: s,
                ..AgentExecutionNode::new(run.run_id, executed.id)
            };
            store.create_agent_execution(&execution).await.unwrap();
        }
        let associate = |kind: &'static str, id: Uuid, source: &'static str| {
            store.create_associated_with(session.id, kind, id, source)
        };
        for source in ["auto", "said later"] {
            assert!(associate("Task", executed.id, source).await.unwrap());
        }
        assert!(associate("Task", chosen.id, "chat").await.unwrap());
        assert!(associate("Plan", direct.id, "manual").await.unwrap());
        for (kind, id) in [("Plan", Uuid::new_v4()), ("Task", direct.id)] {
            assert!(!associate(kind, id, "manual").await.unwrap(), "no {kind}");
        }
        assert!(associate("Milestone", direct.id, "manual").await.is_err());
        let unknown = Uuid::new_v4();
        let of_nobody = store.create_associated_with(unknown, "Plan", direct.id, "manual");
        assert!(!of_nobody.await.unwrap(), "no such session");

        // From the session. The plan of an associated task is said to come from the runner.
        let links = store.get_session_links(session.id).await.unwrap();
        let sort = |mut v: Vec<(Uuid, &'static str)>| {
            v.sort_unstable();
            v
        };
        let expected = [
            sort(vec![
                (executed.id, "runner"),
                (executed.id, "auto"),
                (chosen.id, "chat"),
            ]),
            sort(vec![
                (plan.id, "runner"),
                (plan.id, "runner"),
                (direct.id, "manual"),
            ]),
        ];
        assert_eq!(sourced(&links), expected);
        assert!(links.linked_rfcs.is_empty());
        let title = |id: Uuid| {
            let mut of = links.linked_tasks.iter().filter(move |t| t.id == id);
            of.next().map(|t| t.title.as_str())
        };
        assert_eq!(title(executed.id), Some("executed"));
        assert_eq!(title(chosen.id), Some(""), "kept without a title");
        assert!(links
            .linked_plans
            .iter()
            .any(|l| l.id == direct.id && l.title == direct.title));

        // Many sessions: the same answer, an entry for one with no link, none for an unknown one.
        let ids = [session.id, alone.id, unknown];
        let many = store.get_session_links_batch(&ids).await.unwrap();
        assert_eq!(many.len(), 2);
        assert_eq!(sourced(&many[&session.id]), expected);
        assert_eq!(sourced(&many[&alone.id]), [vec![], vec![]]);
        assert!(store.get_session_links_batch(&[]).await.unwrap().is_empty());
        let none = store.get_session_links(unknown).await.unwrap();
        assert_eq!(sourced(&none), [vec![], vec![]]);

        // From the task, from the plan: the last created session first.
        let read = |found: Vec<SessionWithLinks>| {
            let ids: Vec<Uuid> = found.iter().map(|s| s.session.id).collect();
            let mut sources: Vec<String> = found.into_iter().map(|s| s.source).collect();
            sources.sort();
            (ids, sources)
        };
        let of_task = |id: Uuid| async move { store.get_sessions_for_task(id).await.unwrap() };
        let of_plan = |id: Uuid| async move { store.get_sessions_for_plan(id).await.unwrap() };
        let words = |w: &[&str]| w.iter().map(|w| w.to_string()).collect::<Vec<_>>();
        let (s, o) = (session.id, older.id);
        assert_eq!(
            read(of_task(executed.id).await),
            (vec![s, s, o], words(&["auto", "runner", "runner"]))
        );
        assert_eq!(read(of_task(chosen.id).await), (vec![s], words(&["chat"])));
        assert_eq!(
            read(of_plan(plan.id).await),
            (
                vec![s, s, s, o],
                words(&["auto", "chat", "runner", "runner"])
            )
        );
        let found = of_plan(direct.id).await;
        assert_eq!(found[0].session.title, session.title, "the session itself");
        assert_eq!(read(found), (vec![s], words(&["manual"])));
        assert!(of_task(unknown).await.is_empty());
        assert!(of_plan(unknown).await.is_empty());
        let plan_of = store.get_plan_id_for_task(chosen.id).await.unwrap();
        assert_eq!(plan_of, Some(plan.id));
        assert_eq!(store.get_plan_id_for_task(unknown).await.unwrap(), None);

        // What goes takes its links with it.
        store.delete_task(chosen.id).await.unwrap();
        store.delete_plan(direct.id).await.unwrap();
        let links = store.get_session_links(session.id).await.unwrap();
        let expected = [
            sort(vec![(executed.id, "runner"), (executed.id, "auto")]),
            vec![(plan.id, "runner"), (plan.id, "runner")],
        ];
        assert_eq!(sourced(&links), expected);
        store.delete_chat_session(session.id).await.unwrap();
        assert_eq!(
            read(of_task(executed.id).await),
            (vec![o], words(&["runner"]))
        );

        for id in [older.id, alone.id] {
            store.delete_chat_session(id).await.unwrap();
        }
        task_cleanup(store, &p, &plan).await;
    }

    /// One row per stored link, with the plan it resolves to. A run link says the plan it was
    /// given, else that of the run; a session started by another one, the plan of the run it was
    /// started for, else those of the runs of its parent, else those its parent is associated
    /// with.
    pub async fn check_session_link_rows(store: &dyn GraphStore) {
        let (p, plan) = task_fixture(store, "session-rows").await;
        let other = a_plan(p.id, "the other plan", 0, at(1));
        store.create_plan(&other).await.unwrap();
        let task = a_task(Some("linked"));
        store.create_task(plan.id, &task).await.unwrap();
        let [run, other_run] = [plan.id, other.id]
            .map(|plan| RunnerState::new(Uuid::new_v4(), plan, 1, TriggerSource::Manual));
        for run in [&run, &other_run] {
            store.create_plan_run(run).await.unwrap();
        }
        let sessions = [0, 1, 2, 3, 4, 5].map(a_dated_session);
        for s in &sessions {
            store.create_chat_session(s).await.unwrap();
        }
        let [ran, linked, named, heir, pupil, orphan] = sessions.each_ref().map(|s| s.id);

        let link = |session: Uuid, run: Uuid, plan: Option<Uuid>, task: Option<Uuid>| async move {
            let session = session.to_string();
            let linked = store.link_session_to_run(&session, run, plan, task);
            linked.await.unwrap()
        };
        assert!(link(ran, run.run_id, None, None).await);
        // The last call wins.
        assert!(link(ran, other_run.run_id, None, Some(task.id)).await);
        assert!(link(ran, other_run.run_id, Some(plan.id), None).await);
        assert!(!link(ran, Uuid::new_v4(), None, None).await, "no such run");
        let nobody = Uuid::new_v4();
        assert!(
            !link(nobody, run.run_id, None, None).await,
            "no such session"
        );
        let unread = store.link_session_to_run("not an id", run.run_id, None, None);
        assert!(!unread.await.unwrap());
        for (kind, id) in [("Task", task.id), ("Plan", other.id)] {
            let linked = store.create_associated_with(linked, kind, id, "auto");
            assert!(linked.await.unwrap(), "{kind}");
        }
        for (child, parent, run) in [
            (named, linked, Some(run.run_id)),
            (heir, ran, None),
            (pupil, linked, None),
            (orphan, heir, None),
        ] {
            let task = run.map(|_| task.id);
            let (child, parent) = (child.to_string(), parent.to_string());
            store
                .create_spawned_by_relation(&child, &parent, "delegate", run, task)
                .await
                .unwrap();
        }

        let row = |session_id, kind, run_id, task_id, plans: [Option<Uuid>; 2]| SessionLinkRow {
            session_id,
            kind,
            run_id,
            task_id,
            plan_id: plans[0],
            thread_plan_id: plans[1],
        };
        use SessionLinkKind::*;
        let (mine, others) = (Some(plan.id), Some(other.id));
        let expected = [
            row(ran, RunRelation, Some(run.run_id), None, [mine, mine]),
            row(ran, RunRelation, Some(other_run.run_id), None, [mine, mine]),
            row(linked, TaskAssociation, None, Some(task.id), [None, mine]),
            row(linked, PlanAssociation, None, None, [others, others]),
            row(
                named,
                SpawnedByRelation,
                Some(run.run_id),
                Some(task.id),
                [mine, mine],
            ),
            // Those of its parent's runs, not what the links of its parent say.
            row(heir, SpawnedByRelation, None, None, [mine, mine]),
            row(heir, SpawnedByRelation, None, None, [others, others]),
            row(pupil, SpawnedByRelation, None, None, [others, others]),
            row(orphan, SpawnedByRelation, None, None, [None, None]),
        ];
        let sorted = |rows: &[SessionLinkRow]| {
            let mut rows: Vec<String> = rows.iter().map(|r| format!("{r:?}")).collect();
            rows.sort();
            rows
        };
        let mut asked: Vec<Uuid> = sessions.iter().map(|s| s.id).collect();
        asked.push(nobody);
        let rows = store.get_session_link_rows(&asked).await.unwrap();
        assert_eq!(sorted(&rows), sorted(&expected));
        let one = store.get_session_link_rows(&[linked]).await.unwrap();
        assert_eq!(sorted(&one), sorted(&expected[2..4]));
        assert!(store.get_session_link_rows(&[]).await.unwrap().is_empty());

        // Without its parent, a session was started by nobody.
        store.delete_chat_session(ran).await.unwrap();
        let rows = store.get_session_link_rows(&[ran, heir]).await.unwrap();
        assert!(rows.is_empty(), "{rows:?}");
        for s in &sessions[1..] {
            store.delete_chat_session(s.id).await.unwrap();
        }
        store.delete_plan(other.id).await.unwrap();
        task_cleanup(store, &p, &plan).await;
    }

    /// The tasks of several plans come in one order, that of a plan's tasks; of their
    /// dependencies, those that stay inside a plan.
    pub async fn check_plans_task_graph(store: &dyn GraphStore) {
        let (p, plan) = task_fixture(store, "plans-graph").await;
        let [other, unasked] = [1, 2].map(|age| a_plan(p.id, "other", 0, at(age)));
        for plan in [&other, &unasked] {
            store.create_plan(plan).await.unwrap();
        }
        let of_priority = |priority: Option<i32>| TaskNode {
            priority,
            ..a_task(Some("t"))
        };
        let [last, first, middle, elsewhere] = [None, Some(9), Some(5), Some(7)].map(of_priority);
        for (plan, task) in [
            (&plan, &last),
            (&plan, &first),
            (&other, &middle),
            (&unasked, &elsewhere),
        ] {
            store.create_task(plan.id, task).await.unwrap();
        }
        for (from, to) in [(&first, &last), (&middle, &last), (&middle, &elsewhere)] {
            store.add_task_dependency(from.id, to.id).await.unwrap();
        }
        let asked = [plan.id, other.id, Uuid::new_v4()];
        let graph = store.get_plans_task_graph(&asked).await.unwrap();
        let tasks: Vec<(Uuid, Uuid)> = graph.tasks.iter().map(|(p, t)| (*p, t.id)).collect();
        assert_eq!(
            tasks,
            [
                (plan.id, first.id),
                (other.id, middle.id),
                (plan.id, last.id)
            ]
        );
        assert_eq!(graph.edges, [(first.id, last.id)]);
        let none = store.get_plans_task_graph(&[]).await.unwrap();
        assert!(none.tasks.is_empty() && none.edges.is_empty());
        for plan in [&other, &unasked] {
            store.delete_plan(plan.id).await.unwrap();
        }
        task_cleanup(store, &p, &plan).await;
    }

    /// Whatever a third party writes in a plan marks that plan; what is in no plan marks none.
    pub async fn check_third_party_mark_of_each_content(store: &dyn GraphStore) {
        for content in ["plan", "task", "step", "decision", "constraint"] {
            let (p, plan) = task_fixture(store, "third-party").await;
            let task = a_task(Some("written by another"));
            store.create_task(plan.id, &task).await.unwrap();
            let step = a_step(0, "s", None);
            store.create_step(task.id, &step).await.unwrap();
            let decision = a_decision_with("of the task");
            store.create_decision(task.id, &decision).await.unwrap();
            let constraint = ConstraintNode {
                id: Uuid::new_v4(),
                constraint_type: ConstraintType::Style,
                description: "c".to_string(),
                enforced_by: None,
            };
            store.create_constraint(plan.id, &constraint).await.unwrap();
            let direct = a_decision_with("of the project");
            store
                .create_decision_global(&direct, Some(p.id))
                .await
                .unwrap();
            let named = |id: Option<Uuid>| match content {
                "plan" => PlanContent::Plan(id.unwrap_or(plan.id)),
                "task" => PlanContent::Task(id.unwrap_or(task.id)),
                "step" => PlanContent::Step(id.unwrap_or(step.id)),
                "decision" => PlanContent::Decision(id.unwrap_or(decision.id)),
                _ => PlanContent::Constraint(id.unwrap_or(constraint.id)),
            };

            for unknown in [
                named(Some(Uuid::new_v4())),
                PlanContent::Decision(direct.id),
            ] {
                let marked = store.mark_third_party_write(unknown).await.unwrap();
                assert_eq!(marked, None, "{unknown:?}");
            }
            let mark = || store.plan_third_party_written_at(plan.id);
            assert_eq!(mark().await.unwrap(), None, "{content}: nobody wrote it");
            let marked = store.mark_third_party_write(named(None)).await.unwrap();
            assert_eq!(marked, Some(plan.id), "{content}");
            assert!(mark().await.unwrap().is_some(), "{content}");

            for d in [decision.id, direct.id] {
                store.delete_decision(d).await.unwrap();
            }
            store.delete_project(p.id, &p.name).await.ok();
        }
    }

    // ------------------------------------------------------------------
    // What a note is linked to, and what comes back from it.
    // ------------------------------------------------------------------

    /// The kinds of the entities this note is linked to, sorted.
    async fn linked_kinds(store: &dyn GraphStore, note: Uuid) -> Vec<String> {
        let anchors = store.get_note_anchors(note).await.unwrap();
        sorted(anchors.iter().map(|a| a.entity_type.to_string()))
    }

    /// A note links to an entity of every kind, once however many times it is asked, with the
    /// hashes of the last call. An entity that does not exist links nothing, and the store says so;
    /// nor does a note that does not. The link goes with the entity, and the same identifier
    /// created again does not bring it back.
    pub async fn check_a_note_links_to_every_kind_of_entity(store: &dyn GraphStore) {
        let e = LinkedEntities::new("note-links-all");
        e.create(store).await;
        let note = a_note(Some(e.project.id), "linked to everything");
        store.create_note(&note).await.unwrap();
        let mut linked = vec![];
        for kind in &KINDS {
            let id = e.id(kind);
            let absent = match kind {
                EntityType::Commit => "0".repeat(40),
                _ => Uuid::new_v4().to_string(),
            };
            let link = |note: Uuid, id: &str, hash: Option<&'static str>| {
                let (kind, id) = (kind.clone(), id.to_string());
                async move {
                    let body = hash.map(|_| "body");
                    let linked = store.link_note_to_entity(note, &kind, &id, hash, body);
                    linked.await.unwrap()
                }
            };
            assert!(!link(note.id, &absent, None).await, "{kind}: not there");
            assert!(!link(Uuid::new_v4(), &id, None).await, "{kind}: no note");
            for signature in ["first", "last"] {
                assert!(link(note.id, &id, Some(signature)).await, "{kind}");
            }
            let notes = store.get_notes_for_entity(kind, &id).await.unwrap();
            assert_eq!(ids(&notes, |n| n.id), vec![note.id], "{kind}");
            let of_absent = store.get_notes_for_entity(kind, &absent).await.unwrap();
            assert!(of_absent.is_empty(), "{kind}");
            linked.push((kind.to_string(), id));
        }
        let anchors = store.get_note_anchors(note.id).await.unwrap();
        for a in &anchors {
            let hashes = (a.signature_hash.as_deref(), a.body_hash.as_deref());
            assert_eq!(hashes, (Some("last"), Some("body")), "{}", a.entity_type);
        }
        let seen = anchors.into_iter();
        let seen = sorted(seen.map(|a| (a.entity_type.to_string(), a.entity_id)));
        assert_eq!(seen, sorted(linked));

        // Unlinking leaves the entity, and the other links.
        let of_skill = e.id(&EntityType::Skill);
        for _ in 0..2 {
            store
                .unlink_note_from_entity(note.id, &EntityType::Skill, &of_skill)
                .await
                .unwrap();
        }
        assert!(store.get_skill(e.skill.id).await.unwrap().is_some());
        let mut left = sorted(KINDS.iter().map(|k| k.to_string()));
        left.retain(|k| k != "skill");
        assert_eq!(linked_kinds(store, note.id).await, left);

        for kind in &KINDS {
            e.delete_one(store, kind).await.unwrap();
            left.retain(|k| *k != kind.to_string());
            assert_eq!(linked_kinds(store, note.id).await, left, "without {kind}");
            let links = store.get_project_note_entity_links(e.project.id).await;
            assert_eq!(links.unwrap().len(), left.len(), "without {kind}");
        }
        for kind in KINDS.iter().rev() {
            e.create_one(store, kind).await;
            let again = store.get_notes_for_entity(kind, &e.id(kind)).await.unwrap();
            assert!(again.is_empty(), "{kind} is another one");
        }
        assert!(linked_kinds(store, note.id).await.is_empty());
        for kind in &KINDS {
            e.delete_one(store, kind).await.unwrap();
        }
        store.delete_note(note.id).await.unwrap();
        store
            .delete_project(e.project.id, &e.project.name)
            .await
            .ok();
    }

    /// The notes that reach a task through the graph are the active ones linked to it, of the
    /// project asked for or of none, scored by importance, energy and scars, the best first. Those
    /// under the score asked for are left out.
    pub async fn check_notes_propagated_to_a_task(store: &dyn GraphStore) {
        let (p, plan) = task_fixture(store, "propagated").await;
        let other = a_project("propagated-other");
        store.create_project(&other).await.unwrap();
        let task = a_task(Some("with notes"));
        store.create_task(plan.id, &task).await.unwrap();
        let target = (EntityType::Task, task.id.to_string());

        // importance x 1.25 x (1 - scars / 2) x (0.4 + 0.6 x energy)
        let rows = [
            (
                "critical",
                Some(p.id),
                NoteImportance::Critical,
                1.0,
                0.0,
                Some(1.25),
            ),
            ("global", None, NoteImportance::High, 1.0, 0.0, Some(1.0)),
            (
                "scarred",
                Some(p.id),
                NoteImportance::High,
                1.0,
                0.5,
                Some(0.75),
            ),
            (
                "low",
                Some(p.id),
                NoteImportance::Low,
                1.0,
                0.0,
                Some(0.375),
            ),
            (
                "tired",
                Some(p.id),
                NoteImportance::Medium,
                0.0,
                0.0,
                Some(0.25),
            ),
            (
                "foreign",
                Some(other.id),
                NoteImportance::Critical,
                0.9,
                0.0,
                None,
            ),
        ];
        let mut notes = vec![];
        for (content, project, importance, energy, scar_intensity, score) in rows {
            let mut note = a_note(project, content);
            note.importance = importance;
            note.energy = energy;
            note.scar_intensity = scar_intensity;
            store.create_note(&note).await.unwrap();
            notes.push((note, score));
        }
        let mut review = a_note(Some(p.id), "to be reviewed");
        review.status = NoteStatus::NeedsReview;
        store.create_note(&review).await.unwrap();
        for id in notes.iter().map(|(n, _)| n.id).chain([review.id]) {
            store
                .link_note_to_entity(id, &target.0, &target.1, None, None)
                .await
                .unwrap();
        }

        let reach = |min: f64, project: Option<Uuid>| {
            store.get_propagated_notes(&target.0, &target.1, 2, min, None, project, false)
        };
        // The score of the last one is the least asked for: it is there.
        let of_project = reach(0.25, Some(p.id)).await.unwrap();
        let expected: Vec<(Uuid, f64)> = notes
            .iter()
            .filter_map(|(n, score)| score.map(|s| (n.id, s)))
            .collect();
        let seen: Vec<Uuid> = of_project.iter().map(|x| x.note.id).collect();
        assert_eq!(seen, expected.iter().map(|(id, _)| *id).collect::<Vec<_>>());
        for (x, (id, score)) in of_project.iter().zip(&expected) {
            assert!(
                (x.relevance_score - score).abs() < 1e-9,
                "{}",
                x.note.content
            );
            assert_eq!(x.source_entity, target.1);
            assert_eq!(x.propagation_path, [id.to_string(), target.1.clone()]);
            assert_eq!(x.distance, 0);
            assert!(x.relation_path.is_empty());
            assert_eq!(x.path_rel_weight, Some(1.0));
            assert_eq!(x.path_pagerank, Some(0.05));
            assert_eq!(x.scar_intensity, x.note.scar_intensity);
        }
        let better = reach(0.5, Some(p.id)).await.unwrap();
        assert_eq!(better.len(), 3, "critical, global, scarred");
        let unscoped = reach(0.2, None).await.unwrap();
        assert_eq!(unscoped.len(), 6, "the one of the other project too");
        // The name of what has one.
        let project = (EntityType::Project, p.id.to_string());
        store
            .link_note_to_entity(notes[0].0.id, &project.0, &project.1, None, None)
            .await
            .unwrap();
        let of_named = store
            .get_propagated_notes(&project.0, &project.1, 2, 0.2, None, None, false)
            .await
            .unwrap();
        assert_eq!(of_named[0].source_entity, p.name);
        let nowhere = Uuid::new_v4().to_string();
        let of_absent = store.get_propagated_notes(&target.0, &nowhere, 2, 0.0, None, None, false);
        assert!(of_absent.await.unwrap().is_empty());
        // Twenty of them, no more; those of one score by identifier, the greatest first.
        let mut same = vec![];
        for _ in 0..18 {
            let note = a_note(Some(p.id), "as good as the others");
            store.create_note(&note).await.unwrap();
            store
                .link_note_to_entity(note.id, &target.0, &target.1, None, None)
                .await
                .unwrap();
            same.push(note.id);
        }
        same.sort_by(|a, b| b.cmp(a));
        let cut = reach(0.5, Some(p.id)).await.unwrap();
        let seen: Vec<Uuid> = cut.iter().map(|x| x.note.id).collect();
        assert_eq!(
            seen[..3],
            expected[..3].iter().map(|(id, _)| *id).collect::<Vec<_>>()
        );
        assert_eq!(seen[3..], same[..17]);

        let all = notes.iter().map(|(n, _)| n.id).chain([review.id]);
        for id in all.chain(same) {
            store.delete_note(id).await.unwrap();
        }
        for x in [&p, &other] {
            store.delete_project(x.id, &x.name).await.ok();
        }
    }

    /// The notes of a workspace come to each of its projects, the most important first, then the
    /// last written; a note put away does not, and a project outside has none. A project of two
    /// workspaces has the notes of both, in that same order. Asked for by its own name, the
    /// workspace answers the same.
    pub async fn check_notes_of_a_workspace_reach_its_projects(store: &dyn GraphStore) {
        let w = a_workspace("notes-of-workspace");
        // Before the other by its name, and after it by what its note is worth.
        let mut second = a_workspace("second-workspace");
        second.name = format!("0 {}", second.name);
        let (inside, outside) = (a_project("inside"), a_project("outside"));
        for p in [&inside, &outside] {
            store.create_project(p).await.unwrap();
        }
        for workspace in [&w, &second] {
            store.create_workspace(workspace).await.unwrap();
            store
                .add_project_to_workspace(workspace.id, inside.id)
                .await
                .unwrap();
        }
        let mut notes = vec![];
        for (workspace, importance, status, age) in [
            (&w, NoteImportance::Low, NoteStatus::Active, 2),
            (&w, NoteImportance::Medium, NoteStatus::NeedsReview, 3),
            (&w, NoteImportance::Critical, NoteStatus::Archived, 1),
            (&w, NoteImportance::Low, NoteStatus::Active, 0),
            (&second, NoteImportance::Low, NoteStatus::Active, 4),
            (&w, NoteImportance::High, NoteStatus::Active, 6),
            (&w, NoteImportance::Critical, NoteStatus::Active, 5),
        ] {
            let mut note = a_note(None, "of the workspace");
            (note.importance, note.status) = (importance, status);
            note.created_at -= chrono::Duration::minutes(age);
            store.create_note(&note).await.unwrap();
            let id = workspace.id.to_string();
            store
                .link_note_to_entity(note.id, &EntityType::Workspace, &id, None, None)
                .await
                .unwrap();
            notes.push(note.id);
        }
        let seen = store
            .get_workspace_notes_for_project(inside.id, 0.8)
            .await
            .unwrap();
        let in_order: Vec<Uuid> = seen.iter().map(|x| x.note.id).collect();
        assert_eq!(in_order, [6, 5, 1, 3, 0, 4].map(|rank| notes[rank]));
        let own = store
            .get_notes_for_entity(&EntityType::Workspace, &w.id.to_string())
            .await
            .unwrap();
        let own: Vec<Uuid> = own.iter().map(|n| n.id).collect();
        assert_eq!(own, in_order[..5]);
        for (x, workspace) in seen.iter().zip([&w, &w, &w, &w, &w, &second]) {
            let name = format!("workspace:{}", workspace.name);
            assert_eq!((x.relevance_score, x.distance), (0.8, 1));
            assert_eq!(x.source_entity, name);
            assert_eq!(x.propagation_path, [name]);
            assert_eq!(x.relation_path.len(), 1);
            assert_eq!(x.relation_path[0].rel_type, "BELONGS_TO");
            assert_eq!(x.path_rel_weight, Some(1.0));
        }
        for p in [outside.id, Uuid::new_v4()] {
            let none = store.get_workspace_notes_for_project(p, 0.8).await.unwrap();
            assert!(none.is_empty());
        }
        for id in notes {
            store.delete_note(id).await.unwrap();
        }
        for workspace in [&w, &second] {
            store.delete_workspace(workspace.id).await.unwrap();
        }
        for p in [&inside, &outside] {
            store.delete_project(p.id, &p.name).await.ok();
        }
    }

    /// The notes of a project that are linked to nothing are linked to the project, once. The note of
    /// what is deleted is one of them.
    pub async fn check_orphan_notes_are_anchored_to_their_project(store: &dyn GraphStore) {
        let (p, plan) = task_fixture(store, "orphan-notes").await;
        let (one, two) = (a_note(Some(p.id), "one"), a_note(Some(p.id), "two"));
        let (held, global) = (a_note(Some(p.id), "held"), a_note(None, "global"));
        for note in [&one, &two, &held, &global] {
            store.create_note(note).await.unwrap();
        }
        store
            .link_note_to_entity(held.id, &EntityType::Plan, &plan.id.to_string(), None, None)
            .await
            .unwrap();
        for expected in [2, 0] {
            let anchored = store.anchor_orphan_notes_to_project(p.id).await.unwrap();
            assert_eq!(anchored, expected);
        }
        assert_eq!(linked_kinds(store, one.id).await, ["project"]);
        assert_eq!(linked_kinds(store, two.id).await, ["project"]);
        assert_eq!(linked_kinds(store, held.id).await, ["plan"]);
        assert!(linked_kinds(store, global.id).await.is_empty());
        let nowhere = store.anchor_orphan_notes_to_project(Uuid::new_v4()).await;
        assert_eq!(nowhere.unwrap(), 0);
        store.delete_plan(plan.id).await.unwrap();
        let left_alone = store.anchor_orphan_notes_to_project(p.id).await.unwrap();
        assert_eq!(left_alone, 1);
        assert_eq!(linked_kinds(store, held.id).await, ["project"]);
        for note in [&one, &two, &held, &global] {
            store.delete_note(note.id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.ok();
    }

    /// The notes of a workspace are those of its projects, in a list as among those to review;
    /// the project asked for wins over the workspace, and an unknown workspace has none.
    pub async fn check_notes_are_listed_by_workspace(store: &dyn GraphStore) {
        let w = a_workspace("notes-by-workspace");
        store.create_workspace(&w).await.unwrap();
        let (inside, outside) = (a_project("listed"), a_project("not-listed"));
        for p in [&inside, &outside] {
            store.create_project(p).await.unwrap();
        }
        store
            .add_project_to_workspace(w.id, inside.id)
            .await
            .unwrap();
        let mut notes = vec![];
        for project in [Some(inside.id), Some(outside.id), None] {
            let mut note = a_note(project, "to be listed");
            note.status = NoteStatus::NeedsReview;
            store.create_note(&note).await.unwrap();
            notes.push(note.id);
        }
        let all = NoteFilters::default();
        for (project, slug, expected) in [
            (None, w.slug.as_str(), vec![notes[0]]),
            (Some(outside.id), w.slug.as_str(), vec![notes[1]]),
            (None, "no-such-workspace", vec![]),
        ] {
            let (listed, total) = store.list_notes(project, Some(slug), &all).await.unwrap();
            assert_eq!(ids(&listed, |n| n.id), expected, "{slug}");
            assert_eq!(total, expected.len(), "{slug}");
            let reviewed = store
                .get_notes_needing_review(project, Some(slug))
                .await
                .unwrap();
            assert_eq!(ids(&reviewed, |n| n.id), expected, "{slug}");
        }
        for id in notes {
            store.delete_note(id).await.unwrap();
        }
        store.delete_workspace(w.id).await.unwrap();
        for p in [&inside, &outside] {
            store.delete_project(p.id, &p.name).await.ok();
        }
    }

    /// What the graph of a plan shows of a task: its steps in order with their status, the
    /// sessions started for it and how many each started in turn. An unknown identifier has an
    /// empty entry.
    pub async fn check_task_enrichment_details(store: &dyn GraphStore) {
        let (p, plan) = task_fixture(store, "enriched").await;
        let task = a_task(Some("shown"));
        store.create_task(plan.id, &task).await.unwrap();
        for (order, status, verification) in [
            (1, StepStatus::InProgress, None),
            (0, StepStatus::Completed, Some("by a test")),
        ] {
            let step = StepNode {
                status,
                ..a_step(order, &format!("step {order}"), verification)
            };
            store.create_step(task.id, &step).await.unwrap();
        }
        let sessions = [0, 1, 2].map(a_dated_session);
        for session in &sessions {
            store.create_chat_session(session).await.unwrap();
        }
        let [parent, started, child] = sessions.each_ref().map(|s| s.id.to_string());
        for (from, to, task) in [(&started, &parent, Some(task.id)), (&child, &started, None)] {
            store
                .create_spawned_by_relation(from, to, "delegate", None, task)
                .await
                .unwrap();
        }

        let asked = [task.id.to_string(), Uuid::new_v4().to_string()];
        let data = store.get_task_enrichment_data(&asked).await.unwrap();
        for session in sessions.iter().rev() {
            store.delete_chat_session(session.id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.ok();

        let shown = &data[&asked[0]];
        assert_eq!(
            (shown.counts.step_count, shown.counts.completed_step_count),
            (2, 1)
        );
        let steps: Vec<_> = shown
            .steps
            .iter()
            .map(|s| {
                let verification = s.verification.as_deref();
                (s.order, &*s.description, &*s.status, verification)
            })
            .collect();
        assert_eq!(
            steps,
            [
                (0, "step 0", "Completed", Some("by a test")),
                (1, "step 1", "InProgress", None),
            ]
        );
        let seen: Vec<_> = shown
            .sessions
            .iter()
            .map(|s| (&s.session_id, s.child_count))
            .collect();
        assert_eq!(seen, [(&started, 1)]);
        assert!(shown.discussed_files.is_empty());
        let unknown = &data[&asked[1]];
        assert!(unknown.steps.is_empty() && unknown.sessions.is_empty());
        assert_eq!(unknown.counts.step_count, 0);
    }
}

// ======================================================================
// Factories: one per backend.
// ======================================================================

/// Opens a store for one check. `None` means the backend is unavailable here:
/// the check is skipped (the factory decides whether that is allowed).
#[async_trait]
pub trait StoreFactory: Send + Sync {
    fn backend(&self) -> &'static str;
    async fn open(&self) -> Option<Arc<dyn GraphStore>>;
}

/// A fresh in-memory store per check.
pub struct MockFactory;

#[async_trait]
impl StoreFactory for MockFactory {
    fn backend(&self) -> &'static str {
        "mock"
    }
    async fn open(&self) -> Option<Arc<dyn GraphStore>> {
        Some(Arc::new(MockGraphStore::new()))
    }
}

/// The Neo4j named by the environment (see the module doc). A connection per
/// check, schema initialised by `Neo4jClient::new`.
pub struct Neo4jFactory;

#[async_trait]
impl StoreFactory for Neo4jFactory {
    fn backend(&self) -> &'static str {
        "neo4j"
    }
    async fn open(&self) -> Option<Arc<dyn GraphStore>> {
        let common::harness::Neo4jTarget {
            uri,
            user,
            password,
        } = common::harness::neo4j_target();
        match Neo4jClient::new(&uri, &user, &password).await {
            Ok(client) => Some(Arc::new(client)),
            Err(err) => {
                assert!(
                    std::env::var("HARNESS_NEO4J_REQUIRED").is_err(),
                    "HARNESS_NEO4J_REQUIRED is set but no Neo4j answers at {uri}: {err}"
                );
                eprintln!("skipping the Neo4j conformance check: no Neo4j at {uri} ({err})");
                None
            }
        }
    }
}

/// One obrain base for all the checks, as the Neo4j above is: they run together, each on
/// its own entities, and the base ends up holding something of every domain. It is in the
/// target directory (never a configured path), and each run starts by emptying it.
#[cfg(feature = "obrain-backend")]
pub struct ObrainFactory;

#[cfg(feature = "obrain-backend")]
#[async_trait]
impl StoreFactory for ObrainFactory {
    fn backend(&self) -> &'static str {
        "obrain"
    }
    async fn open(&self) -> Option<Arc<dyn GraphStore>> {
        use project_orchestrator::obrain::{Creation, ObrainGraphStore};
        static BASE: tokio::sync::OnceCell<Arc<ObrainGraphStore>> =
            tokio::sync::OnceCell::const_new();
        let open = || {
            let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("conformance-obrain");
            let _ = std::fs::remove_dir_all(&path);
            Arc::new(ObrainGraphStore::open(path, Creation::Permise).expect("a new base opens"))
        };
        let base = BASE.get_or_init(|| async move {
            let opened = tokio::task::spawn_blocking(open);
            opened.await.expect("the blocking open ran")
        });
        Some(base.await.clone())
    }
}

// ======================================================================
// Expected divergences (P0.2 fixes them; the mock converges towards Neo4j).
// ======================================================================

/// A known gap between a backend and the contract the checks state.
pub struct Divergence {
    pub backend: &'static str,
    pub check: &'static str,
    /// What differs, precisely enough to fix it.
    pub why: &'static str,
    /// `true`: the check fails every time on this backend, so a pass means the
    /// gap is closed and this entry must go (the ratchet). `false`: the gap is
    /// a race the check only sometimes catches; a pass proves nothing.
    pub deterministic: bool,
}

const fn mock(check: &'static str, why: &'static str) -> Divergence {
    Divergence {
        backend: "mock",
        check,
        why,
        deterministic: true,
    }
}

const fn neo4j(check: &'static str, why: &'static str, deterministic: bool) -> Divergence {
    Divergence {
        backend: "neo4j",
        check,
        why,
        deterministic,
    }
}

/// The check still runs on that backend; its failure is printed as expected and
/// does not fail the suite. The `mock` entries are what P0.2 fixes (the mock
/// converges towards Neo4j). The `neo4j` entries are races of the Neo4j layer
/// itself, found by this suite, where the mock is right and Neo4j is not; they
/// are not for P0.2 and are not hidden either.
const EXPECTED_DIVERGENCES: &[Divergence] = &[
    neo4j(
        "check_day_plan",
        "set_day_plan's `OPTIONAL MATCH (dp)-[inc:INCLUDES]->(:Task) DELETE inc WITH dp UNWIND $items` keeps ONE ROW PER OLD EDGE, \
         so replacing a day plan of two entries by [c] creates the INCLUDES edge to c twice (get_day_plan: [(c, 0), (c, 0)], \
         seen on 2026-11-13); the obrain adapter writes the list once",
        true,
    ),
    mock(
        "check_task_roundtrip_and_lifecycle",
        "get_plan_tasks returns the tasks in insertion order, not ORDER BY priority DESC (none = 0), created_at, id (Neo4j)",
    ),
    mock(
        "check_day_plan",
        "set_day_plan numbers the KNOWN tasks 0, 1, 2… where Neo4j's UNWIND gives each id its position in the list, an unknown id's position included (order 0, 2)",
    ),
    Divergence {
        backend: "mock",
        check: "check_task_dependencies_and_waves",
        why: "compute_waves does not sort a wave by priority DESC then title (it keeps the HashMap order of its queue); Neo4j sorts every wave",
        deterministic: false,
    },
    Divergence {
        backend: "mock",
        check: "check_workspace_list_order",
        why: "list_workspaces returns the mock's map order (it changes from one run to the next); Neo4j: name then id",
        deterministic: false,
    },
    mock(
        "check_workspace_slug_rules",
        "the mock stores a slug without validating its shape and without the CONFLICT check on update (Neo4j: refuses both)",
    ),
    mock(
        "check_workspace_membership",
        "add_project_to_workspace has no MERGE: adding the same project twice lists it twice (Neo4j: once)",
    ),
    mock(
        "check_workspace_milestones",
        "list_workspace_milestones does not order by target_date, title, id (Neo4j: that order, absent dates first)",
    ),
    mock(
        "check_workspace_resources",
        "list_workspace_resources returns the mock's map order, not name then id (Neo4j: name then id)",
    ),
    mock(
        "check_workspace_components",
        "get_workspace_topology names the mapped project by its slug, not its name (Neo4j: p.name)",
    ),
    mock(
        "check_uniqueness",
        "upsert_file does not link the file to its project (list_project_files/count_project_files see nothing); \
         create_alert inserts by id without the dedup_key MERGE (two alerts, occurrence_count 1 each, both ids readable)",
    ),
    mock(
        "check_creation_needs_its_parent",
        "create_task and create_step do not look for the plan or the task they hang on: many unit tests seed one alone \
         (Neo4j: refused, nothing written; the API answers 404 on every backend)",
    ),
    mock(
        "check_merge_idempotence",
        "upsert_file/batch_upsert_files do not link the file to its project (count_project_files 0 after an upsert); \
         add_task_dependency pushes a duplicate edge on repeat",
    ),
    mock(
        "check_cascade_delete_project",
        "files upserted with a project_id are not counted under it (count_project_files 0 before the delete); \
         delete_project neither removes the File nodes by path nor archives the project's notes (status archived, project_id None)",
    ),
    mock(
        "check_session_links",
        "create_associated_with writes nothing and always answers true, get_session_links returns what a test has seeded, and \
         get_sessions_for_plan / get_sessions_for_task answer nothing (Neo4j: the associations and the executions of the runner)",
    ),
    mock(
        "check_session_link_rows",
        "link_session_to_run links a run that does not exist, keeps the first plan and task it was given and never reads those of \
         the run (Neo4j: an unknown run links nothing, the last call wins, the plan of the run is the default)",
    ),
    mock(
        "check_a_note_links_to_every_kind_of_entity",
        "link_note_to_entity links to an entity that does not exist, adds an anchor at every call, and the anchor outlives the \
         entity (Neo4j: MATCH then MERGE, and DETACH DELETE)",
    ),
    mock(
        "check_notes_propagated_to_a_task",
        "get_propagated_notes scores without the page rank nor the scars, and names no path (Neo4j: importance x 1.25 x (1 - scars / 2) \
         x (0.4 + 0.6 x energy), the note then the entity)",
    ),
    mock(
        "check_notes_of_a_workspace_reach_its_projects",
        "get_workspace_notes_for_project gives the archived notes too, in the order of a map, and names the workspace by its slug \
         (Neo4j: active or to be reviewed, the most important first, by its name)",
    ),
    mock(
        "check_orphan_notes_are_anchored_to_their_project",
        "anchor_orphan_notes_to_project links nothing and answers 0 (Neo4j: every note of the project that is linked to nothing)",
    ),
    mock(
        "check_task_enrichment_details",
        "get_task_enrichment_data gives the steps in the order they were created, and the sessions a test has seeded (Neo4j: by \
         order then id, and the sessions whose SPAWNED_BY edge names the task)",
    ),
    mock(
        "check_plan_project_lists",
        "list_project_plans returns the plans in insertion order and list_active_plans in map order (Neo4j: priority DESC, \
         created_at DESC, id DESC); list_plans_for_project sorts by created_at alone and compares the filter with the \
         snake_case spelling, so `Draft` matches nothing (Neo4j: plan_status_values, then the stored PascalCase)",
    ),
    mock(
        "check_note_filters",
        "a blank search (\"   \") filters on the literal whitespace where Neo4j ignores a search that is empty once trimmed",
    ),
    mock(
        "check_null_vs_empty_and_timestamp_roundtrip",
        "the mock stores what it is given: Project.description None reads None (Neo4j: Some(\"\")), and the same for Task.title \"\" (Neo4j: None), \
         Note.last_confirmed_at None (Neo4j: created_at) and Note.last_confirmed_by None (Neo4j: Some(\"\"))",
    ),
    mock(
        "check_project_absent_description_reads_empty",
        "the mock stores the description it is given: None at creation reads None, and update_project(description: Some(None)) \
         reads None, where Neo4j stores and reads \"\" in both cases",
    ),
    mock(
        "check_project_creation_keeps_only_creation_fields",
        "create_project keeps the whole ProjectNode (last_synced, analytics_computed_at, last_co_change_computed_at, \
         default_note_energy, scaffolding_override) where Neo4j stores only the creation fields",
    ),
    mock(
        "check_project_concurrent_same_slug",
        "create_project has no uniqueness check, so all eight concurrent creations of one slug succeed (same gap as check_project_unique_id_and_slug)",
    ),
    mock(
        "check_project_unique_id_and_slug",
        "create_project inserts by id with no uniqueness check: a taken id overwrites the first project and a taken slug is \
         accepted, where Neo4j refuses both (constraints project_id and project_slug)",
    ),
    mock(
        "check_vector_ranking_with_project_filter",
        "vector_search_notes returns the raw cosine (orthogonal = 0.0) where Neo4j's index scores (1 + cosine) / 2 (orthogonal = 0.5); \
         the same min_similarity keeps different notes on the two backends",
    ),
    neo4j(
        "check_concurrent_create_protocol_run",
        "create_protocol_run checks `NOT EXISTS { running root run }` and CREATEs without a lock on the Protocol node first, \
         so concurrent transactions all pass the check (6 of 8, then 8 of 8 won on 2026-10-20); the mock takes the write lock across check and insert",
        false,
    ),
    neo4j(
        "check_vector_project_filter_recall",
        "vector_search_notes fetches 3 × limit index candidates and filters by project_id afterwards, so a project's notes are \
         lost whenever another project holds 3 × limit closer notes (A gets nothing for limit 2 behind ten notes of B); the mock filters first",
        true,
    ),
    neo4j(
        "check_project_list_order",
        "list_projects decodes EVERY Project node of the instance and fails as a whole (« The property does not exist ») \
         as soon as one of them lacks name, slug or created_at: a bare node left by another suite on the same Neo4j \
         (tests/neo4j_store_tests.rs left two until 2026-11-11; seen red in CI and on the shared harness that day) \
         breaks the listing for everyone. Not a property of the order: on a clean instance the check passes. \
         While this entry stands, Neo4j is not a strict witness of the order of list_projects",
        false,
    ),
];

/// Runs one check against one backend, applying [`EXPECTED_DIVERGENCES`].
async fn run(
    factory: &dyn StoreFactory,
    check: &str,
    body: for<'a> fn(&'a dyn GraphStore) -> BoxFuture<'a, ()>,
) {
    let Some(store) = factory.open().await else {
        return;
    };
    let backend = factory.backend();
    let expected = EXPECTED_DIVERGENCES
        .iter()
        .find(|d| d.backend == backend && d.check == check);
    let outcome = std::panic::AssertUnwindSafe(body(&*store))
        .catch_unwind()
        .await;
    match (outcome, expected) {
        (Ok(()), None) => {}
        (Err(panic), None) => std::panic::resume_unwind(panic),
        (Err(_), Some(d)) => {
            eprintln!("EXPECTED DIVERGENCE on {backend}::{check}: {}", d.why);
        }
        (Ok(()), Some(d)) if d.deterministic => panic!(
            "{backend}::{check} now conforms (listed divergence: {}); \
             remove it from EXPECTED_DIVERGENCES",
            d.why
        ),
        (Ok(()), Some(_)) => {
            eprintln!(
                "listed race on {backend}::{check} did not show this time (a pass proves nothing)"
            );
        }
    }
}

/// One `#[tokio::test]` per check for the given backend, in a module named
/// after it: `mock::check_sorting`, `neo4j::check_sorting`, ...
macro_rules! conformance_suite {
    ($backend:ident, $factory:ident, [ $( $check:ident ),* $(,)? ]) => {
        mod $backend {
            $(
                #[tokio::test]
                async fn $check() {
                    fn body<'a>(s: &'a dyn $crate::GraphStore) -> $crate::BoxFuture<'a, ()> {
                        Box::pin($crate::conformance::$check(s))
                    }
                    $crate::run(&$crate::$factory, stringify!($check), body).await;
                }
            )*
        }
    };
}

macro_rules! all_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_uniqueness,
                check_creation_needs_its_parent,
                check_merge_idempotence,
                check_protocol_scope_rule,
                check_cas_protocol_run,
                check_concurrent_create_protocol_run,
                check_external_event_journal,
                check_external_delivery_claim,
                check_concurrent_external_delivery_claim,
                check_external_delivery_release,
                check_external_event_purge,
                check_atomic_increments,
                check_absent_entity_matrix,
                check_cascade_delete_project,
                check_task_delete_reports_its_cascade,
                check_task_delete_detaches_its_decisions,
                check_task_delete_keeps_what_its_decisions_affect,
                check_plan_delete_detaches_its_decisions,
                check_plan_delete_takes_what_it_holds,
                check_decision_timeline_has_one_entry_per_decision,
                check_empty_prompt_cache_reads_as_none,
                check_project_scoped_suffix_lookup_filters_before_limit,
                check_membership_is_the_contains_edge_and_the_suffix_order_is_by_path,
                check_sorting,
                check_sorting_tie_break_paging,
                check_pagination,
                check_note_filters,
                check_null_vs_empty_and_timestamp_roundtrip,
                check_traversal_run_tree,
                check_vector_ranking_with_project_filter,
                check_vector_project_filter_recall,
                check_numeric_typing_preserved,
                check_datetime_roundtrip_and_arithmetic,
                check_ordering_is_deterministic_across_pages,
                check_consult_run_lifecycle,
                check_consult_run_refuses_non_finite_spend,
                check_scope_entities_consent_on_every_attached_project,
                check_observation_sourced_from_a_graph_node,
                check_deduction_provenance_produced_by,
                check_scope_entities_persona_and_project,
                check_scope_entities_workspace_consent_exclusion,
                check_personas_for_entities,
                check_record_persona_outcome,
                check_effort_of_a_session_and_its_turns,
                check_milestone_counts_a_task_reached_twice_once,
                check_project_progress_counts_the_pending_tasks,
                check_project_dependencies_have_both_ends_in_the_project,
                check_progress_batch_gives_each_status_its_counter,
                check_a_workspace_lists_a_shared_plan_and_its_tasks_once,
            ]
        );
    };
}

all_checks!(mock, MockFactory);
all_checks!(neo4j, Neo4jFactory);

// Cross-domain checks whose dependencies are served by obrain. The protocol and
// ingress checks from `all_checks!` already run in their own modules below.
#[cfg(feature = "obrain-backend")]
conformance_suite!(
    obrain_transverse,
    ObrainFactory,
    [
        check_pagination,
        check_note_filters,
        check_vector_ranking_with_project_filter,
        check_vector_project_filter_recall,
        check_datetime_roundtrip_and_arithmetic,
        check_ordering_is_deterministic_across_pages,
        check_traversal_run_tree,
        check_external_event_journal,
        check_external_delivery_claim,
        check_external_delivery_release,
        check_external_event_purge,
        check_concurrent_external_delivery_claim,
        check_sorting,
        check_sorting_tie_break_paging,
        check_milestone_counts_a_task_reached_twice_once,
        check_project_progress_counts_the_pending_tasks,
        check_project_dependencies_have_both_ends_in_the_project,
        check_progress_batch_gives_each_status_its_counter,
        check_a_workspace_lists_a_shared_plan_and_its_tasks_once,
        check_cascade_delete_project,
        check_task_delete_reports_its_cascade,
        check_task_delete_detaches_its_decisions,
        check_task_delete_keeps_what_its_decisions_affect,
        check_plan_delete_detaches_its_decisions,
        check_plan_delete_takes_what_it_holds,
        check_decision_timeline_has_one_entry_per_decision,
        check_empty_prompt_cache_reads_as_none,
        check_atomic_increments,
        check_null_vs_empty_and_timestamp_roundtrip,
        check_effort_of_a_session_and_its_turns,
        check_project_scoped_suffix_lookup_filters_before_limit,
        check_membership_is_the_contains_edge_and_the_suffix_order_is_by_path,
        check_uniqueness,
        check_merge_idempotence,
        check_absent_entity_matrix,
        check_numeric_typing_preserved,
    ]
);

/// The project domain on its own: the checks that call nothing but
/// `ProjectStore`. Instantiated per backend like the suite above, in modules
/// of their own — and it is the suite a backend ported one domain at a time
/// runs first: `obrain_project::*` (feature `obrain-backend`) runs the SAME
/// checks, on the same fixtures, as `mock_project::*` and `neo4j_project::*`.
/// The next ported domain adds its checks here, not a second suite.
macro_rules! project_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_project_roundtrip,
                check_project_list_order,
                check_project_update,
                check_the_settings_of_a_project,
                check_project_absent_description_reads_empty,
                check_project_creation_keeps_only_creation_fields,
                check_project_timestamps,
                check_project_delete,
                check_project_unique_id_and_slug,
                check_project_concurrent_same_slug,
                check_project_path_policy,
            ]
        );
    };
}

macro_rules! workspace_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_workspace_roundtrip,
                check_workspace_list_order,
                check_workspace_slug_rules,
                check_workspace_membership,
                check_workspace_milestones,
                check_workspace_resources,
                check_workspace_components,
            ]
        );
    };
}

workspace_checks!(mock_workspace, MockFactory);
workspace_checks!(neo4j_workspace, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
workspace_checks!(obrain_workspace, ObrainFactory);

project_checks!(mock_project, MockFactory);
project_checks!(neo4j_project, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
project_checks!(obrain_project, ObrainFactory);

/// The federation domain: the checks that call only `FederationStore`, on the
/// same fixtures for every backend ported to it.
macro_rules! federation_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_mcp_roundtrip,
                check_mcp_list_order,
                check_mcp_status_and_deletion,
            ]
        );
    };
}

federation_checks!(mock_federation, MockFactory);
federation_checks!(neo4j_federation, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
federation_checks!(obrain_federation, ObrainFactory);

/// The protocol domain: protocols and the runs that execute them — the checks that
/// call only `ProtocolStore`, `ProtocolRunStore` and the project they hang from, on
/// the same fixtures for every backend ported to it.
macro_rules! protocol_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_protocol_scope_rule,
                check_cas_protocol_run,
                check_concurrent_create_protocol_run,
                check_traversal_run_tree,
            ]
        );
    };
}

protocol_checks!(mock_protocol, MockFactory);
protocol_checks!(neo4j_protocol, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
protocol_checks!(obrain_protocol, ObrainFactory);

/// The release domain: releases, environments, deployments, milestones and the
/// project list of the release store. Same checks, same fixtures, on each backend
/// that has ported them (see `release_checks!`).
macro_rules! release_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_release_roundtrip,
                check_release_list_order,
                check_environment_lifecycle,
                check_deployment_matrix,
                check_milestone_lifecycle,
                check_project_list_filtered,
            ]
        );
    };
}

release_checks!(mock_release, MockFactory);
release_checks!(neo4j_release, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
release_checks!(obrain_release, ObrainFactory);

/// The plan domain: the core the obrain backend ports (plans and the lists of a
/// project's plans), on the same fixtures for every backend.
macro_rules! plan_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [check_plan_project_lists, check_plan_update_and_delete,]
        );
    };
}

plan_checks!(mock_plan, MockFactory);
plan_checks!(neo4j_plan, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
plan_checks!(obrain_plan, ObrainFactory);

/// The links of the planning domain: what releases and milestones include, and the lists
/// over many plans and workspaces (obrain: `src/obrain/liens.rs`).
macro_rules! link_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_what_is_linked_by_hand_is_taken_away,
                check_a_component_is_in_one_project,
                check_release_links,
                check_milestone_links_follow_what_they_link,
                check_plan_list_filters,
                check_task_list_filters,
                check_workspace_milestones_across_workspaces,
            ]
        );
    };
}

link_checks!(mock_links, MockFactory);
link_checks!(neo4j_links, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
link_checks!(obrain_links, ObrainFactory);

/// What the work on a task leaves: its decisions, its commits, the executions of its agents,
/// what a protocol run produced, the mark of a third party (obrain: `src/obrain/decision.rs`,
/// `commit.rs`, `planrun.rs`, `protocolrun.rs`).
macro_rules! production_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_task_decisions_and_their_lists,
                check_task_commits_are_linked_once,
                check_agent_executions_of_a_run,
                check_what_a_protocol_run_produced,
                check_third_party_mark_of_each_content,
            ]
        );
    };
}

production_checks!(mock_production, MockFactory);
production_checks!(neo4j_production, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
production_checks!(obrain_production, ObrainFactory);

/// What links a chat session to the tasks, the plans and the runs (obrain:
/// `src/obrain/conversations.rs`).
macro_rules! session_link_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_session_links,
                check_session_link_rows,
                check_plans_task_graph,
            ]
        );
    };
}

session_link_checks!(mock_session_links, MockFactory);
session_link_checks!(neo4j_session_links, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
session_link_checks!(obrain_session_links, ObrainFactory);

/// What a note is linked to and what comes back from it, and what the graph of a plan shows of its
/// tasks (obrain: `src/obrain/note/ancres.rs`, `src/obrain/enrichissement.rs`).
macro_rules! note_link_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_a_note_links_to_every_kind_of_entity,
                check_notes_propagated_to_a_task,
                check_notes_of_a_workspace_reach_its_projects,
                check_orphan_notes_are_anchored_to_their_project,
                check_notes_are_listed_by_workspace,
                check_task_enrichment_counts_notes_and_decisions,
                check_task_enrichment_details,
            ]
        );
    };
}

note_link_checks!(mock_note_links, MockFactory);
note_link_checks!(neo4j_note_links, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
note_link_checks!(obrain_note_links, ObrainFactory);

/// The code graph (`CodeStore`): the symbols, what links them, what is read of it. Not on the mock: it
/// holds a call by the name of the callee and no `impl` link, for the tests of the callers of the store.
macro_rules! code_graph_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_a_file_says_what_it_holds,
                check_the_languages_and_the_most_linked_files,
                check_a_call_stays_in_its_file_then_in_its_project,
                check_a_name_is_looked_for_in_its_project,
                check_a_link_between_two_projects_is_of_neither,
                check_what_is_written_in_any_order_is_told_in_one,
                check_the_files_that_a_change_reaches,
                check_the_types_and_their_traits,
                check_the_classes_and_what_they_inherit,
                check_the_references_to_a_symbol,
                check_a_file_goes_with_its_symbols,
                check_the_commits_say_what_they_touched,
                check_the_files_that_change_together,
                check_the_files_that_co_changes_lead_to,
                check_the_files_that_a_task_modifies,
            ]
        );
    };
}

code_graph_checks!(neo4j_code_graph, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
code_graph_checks!(obrain_code_graph, ObrainFactory);

/// What the knowledge says of the code (`tests/common/knowledge.rs`; obrain: `src/obrain/note/`,
/// `src/obrain/decision/effets.rs`, `src/obrain/discussions.rs`). On the mock, what nothing is linked to only: it
/// has no graph.
macro_rules! knowledge_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_a_note_links_to_the_code,
                check_the_notes_that_reach_the_code,
                check_the_relations_that_a_walk_follows,
                check_a_propagation_links_the_notes_to_what_goes_with,
                check_a_protocol_is_of_one_skill,
                check_the_notes_of_a_skill_come_with_their_code,
                check_the_notes_of_a_file_are_told_it_changed,
                check_what_a_decision_affects,
                check_the_decisions_of_an_entity,
                check_what_a_conversation_discussed,
                check_what_changes_with_what_was_discussed,
                check_the_graph_of_the_conversations,
                check_the_notes_that_assert_are_checked_in_turn,
                check_what_nothing_is_linked_to,
                check_the_relationships_are_counted,
            ]
        );
    };
}

conformance_suite!(
    mock_knowledge,
    MockFactory,
    [check_what_nothing_is_linked_to]
);
knowledge_checks!(neo4j_knowledge, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
knowledge_checks!(obrain_knowledge, ObrainFactory);

/// The auth domain: users, refresh tokens and MCP tokens (`AuthStore`), on the
/// same fixtures for every backend that has ported it (obrain: `src/obrain/auth.rs`).
macro_rules! auth_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_auth_user_merge,
                check_auth_list_users_order,
                check_auth_refresh_rotation,
                check_auth_mcp_tokens,
            ]
        );
    };
}

auth_checks!(mock_auth, MockFactory);
auth_checks!(neo4j_auth, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
auth_checks!(obrain_auth, ObrainFactory);

/// The persona and feature-graph domains: the node part, which every backend serves.
macro_rules! persona_featuregraph_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [check_persona_roundtrip, check_feature_graph_roundtrip]
        );
    };
}

persona_featuregraph_checks!(mock_persona_featuregraph, MockFactory);
persona_featuregraph_checks!(neo4j_persona_featuregraph, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
persona_featuregraph_checks!(obrain_persona_featuregraph, ObrainFactory);

/// The feature graphs and the code (`tests/common/feature_graphs.rs`; obrain: `src/obrain/featuregraph/`).
/// Not on the mock: it has no graph.
macro_rules! feature_graph_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_a_feature_graph_includes_the_code,
                check_a_feature_graph_is_built_from_a_function,
                check_a_feature_graph_is_built_again_as_it_was,
                check_feature_graphs_are_measured,
                check_a_list_of_feature_graphs_is_the_one_asked,
            ]
        );
    };
}

feature_graph_checks!(neo4j_feature_graph, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
feature_graph_checks!(obrain_feature_graph, ObrainFactory);

/// The personas and what they know (`tests/common/personas.rs`; obrain: `src/obrain/persona/`). Not on the
/// mock: it has no graph.
macro_rules! persona_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_a_persona_is_linked_to_what_it_knows,
                check_a_list_of_personas_is_the_one_asked,
                check_the_personas_that_a_file_concerns,
                check_the_personas_next_to_a_file,
                check_the_personas_that_a_text_concerns,
                check_a_persona_grows,
                check_personas_are_compared_and_merged,
                check_personas_are_kept_up,
                check_an_upkeep_merges_the_same_personas,
                check_a_project_stagnates,
            ]
        );
    };
}

persona_checks!(neo4j_persona, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
persona_checks!(obrain_persona, ObrainFactory);

/// The analysis of the code (`tests/common/analysis.rs`; obrain: `src/obrain/code/`, `src/obrain/bilans.rs`).
/// On the mock, the processes only: it has no graph.
macro_rules! analysis_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_the_analysis_takes_the_code,
                check_the_analysis_is_written_on_the_code,
                check_the_files_have_a_shape,
                check_the_files_are_scored,
                check_the_files_have_a_card,
                check_what_is_near_a_file,
                check_the_processes_of_the_code,
                check_synapses_link_the_files,
                check_a_project_is_measured,
                check_the_health_of_the_code,
                check_what_the_personas_learned,
                check_the_projects_are_coupled,
            ]
        );
    };
}

conformance_suite!(
    mock_analysis,
    MockFactory,
    [check_the_processes_of_the_code]
);
analysis_checks!(neo4j_analysis, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
analysis_checks!(obrain_analysis, ObrainFactory);

/// The documents, and what the skills hold besides notes (`tests/common/documents.rs`; obrain:
/// `src/obrain/document.rs`, `src/obrain/skill.rs`).
macro_rules! document_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_a_document_is_kept,
                check_a_document_is_linked,
                check_the_pieces_are_searched,
                check_a_skill_holds_decisions,
                check_published_skills_are_found_by_their_tags,
            ]
        );
    };
}

document_checks!(neo4j_document, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
document_checks!(obrain_document, ObrainFactory);

/// What the vectors tell, and what the end of a task tells of its notes (`tests/common/code_vectors.rs`;
/// obrain: `src/obrain/code/vecteurs.rs`, `note/propagation.rs`, `chat.rs`, `shadow.rs`).
macro_rules! vector_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_the_code_is_found_by_its_vectors,
                check_a_note_goes_to_the_files_near_it,
                check_the_conversations_are_found_by_their_vectors,
                check_the_decisions_are_found_by_their_vectors,
                check_what_waits_for_a_synapse,
                check_the_end_of_a_task_judges_its_notes,
            ]
        );
    };
}

vector_checks!(neo4j_vectors, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
vector_checks!(obrain_vectors, ObrainFactory);

/// What a store tells by following the links (`tests/common/paths.rs`; obrain: `src/obrain/voisinage.rs`,
/// `causes.rs`, `code/topologie.rs`, `code/affirmations.rs`, `agent.rs`).
macro_rules! path_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_what_is_around_an_entity,
                check_the_strongest_links_are_followed,
                check_what_belongs_to_an_entity_is_around_it,
                check_a_walk_keeps_to_its_projects,
                check_what_lies_between_two_files,
                check_the_rules_of_the_topology,
                check_why_things_are,
                check_what_a_note_asserts_of_the_code,
                check_the_notes_that_every_agent_starts_from,
                check_the_shape_of_the_graph,
            ]
        );
    };
}

conformance_suite!(mock_paths, MockFactory, [check_the_rules_of_the_topology]);
path_checks!(neo4j_paths, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
path_checks!(obrain_paths, ObrainFactory);

/// What a store keeps of a conversation (`tests/common/conversations.rs`; obrain: `src/obrain/chat.rs`).
/// Not on the mock: it has no link between two conversations.
macro_rules! conversation_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_the_conversations_of_a_project,
                check_a_conversation_keeps_what_it_is_told,
                check_the_lineage_of_a_conversation,
                check_a_lineage_is_followed_ten_links_away,
                check_the_conversations_of_a_run,
                check_the_events_of_a_conversation,
                check_the_anchors_of_a_conversation,
                check_where_a_task_ran,
                check_the_settings_of_the_models,
                check_the_segments_of_a_conversation,
            ]
        );
    };
}

conversation_checks!(neo4j_conversations, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
conversation_checks!(obrain_conversations, ObrainFactory);

/// What starts by itself, and what was run (`tests/common/triggers.rs`, `runs.rs`; obrain:
/// `src/obrain/planrun.rs`, `trigger.rs`, `protocol.rs`, `protocolrun.rs`). On the mock, the alerts, the runs of the
/// protocols and what a project plans only: it keeps half of the rest.
macro_rules! run_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_the_triggers_of_a_plan,
                check_the_triggers_that_an_event_fires,
                check_the_hooks_on_a_status,
                check_the_alerts_that_wait,
                check_the_runs_of_a_plan,
                check_what_makes_a_protocol,
                check_a_list_of_protocols_is_the_one_asked,
                check_the_runs_of_every_protocol,
                check_the_states_made_for_a_run,
                check_when_a_project_was_maintained,
                check_what_a_project_plans,
                check_a_project_is_counted,
            ]
        );
    };
}

conformance_suite!(
    mock_runs,
    MockFactory,
    [
        check_the_alerts_that_wait,
        check_a_list_of_protocols_is_the_one_asked,
        check_the_runs_of_every_protocol,
        check_what_a_project_plans,
        check_a_project_is_counted,
    ]
);
run_checks!(neo4j_runs, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
run_checks!(obrain_runs, ObrainFactory);

/// The skills of a project (`tests/common/skills.rs`; obrain: `src/obrain/skill.rs`). Not on the mock: it
/// purges nothing.
macro_rules! skill_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_a_skill_is_kept_as_written,
                check_the_skills_of_a_project,
                check_the_skills_are_ranked,
                check_the_skills_that_nothing_holds_go,
                check_a_skill_brings_its_protocol,
                check_a_published_skill_counts_who_takes_it,
            ]
        );
    };
}

skill_checks!(neo4j_skills, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
skill_checks!(obrain_skills, ObrainFactory);

/// What was shared, on every store.
macro_rules! sharing_checks {
    ($module:ident, $factory:ident) => {
        conformance_suite!(
            $module,
            $factory,
            [
                check_a_history_is_that_of_its_project,
                check_what_was_agreed_to_share,
            ]
        );
    };
}

sharing_checks!(mock_sharing, MockFactory);
sharing_checks!(neo4j_sharing, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
sharing_checks!(obrain_sharing, ObrainFactory);

/// What deleting a project takes and leaves, for the stores that keep all of it.
macro_rules! project_deletion_checks {
    ($module:ident, $factory:ident) => {
        conformance_suite!(
            $module,
            $factory,
            [
                check_a_project_goes_with_its_work,
                check_a_shared_plan_stays_with_the_other_projects,
                check_a_shared_decision_stays_with_the_other_project,
                check_the_code_goes_with_its_project,
            ]
        );
    };
}

project_deletion_checks!(neo4j_project_deletion, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
project_deletion_checks!(obrain_project_deletion, ObrainFactory);

/// What only the obrain adapter does: what it writes is read back, identical, after a close and an open of
/// the same base (the index is rebuilt from the base at open).
#[cfg(feature = "obrain-backend")]
mod obrain_workspace_specifique {
    use chrono::Utc;
    use project_orchestrator::neo4j::models::{
        ComponentNode, ComponentType, DerivedComponentWrite, MilestoneStatus, ProjectNode,
        ProjectProfile, ResourceNode, ResourceType, WorkspaceMilestoneNode, WorkspaceNode,
    };
    use project_orchestrator::neo4j::traits::{ProjectStore, WorkspaceStore};
    use project_orchestrator::obrain::{Creation, Interruption, ObrainGraphStore, ValeurBrute};
    use uuid::Uuid;

    #[tokio::test]
    async fn workspace_graph_survives_close_and_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let now = Utc::now();
        let p = ProjectNode {
            id: Uuid::new_v4(),
            name: "reopen project".into(),
            slug: format!("reopen-{}", Uuid::new_v4().simple()),
            root_path: String::new(),
            description: None,
            created_at: now,
            last_synced: None,
            analytics_computed_at: None,
            last_co_change_computed_at: None,
            default_note_energy: None,
            scaffolding_override: None,
            sharing_policy: None,
            watch_enabled: true,
            profile: ProjectProfile::default(),
        };
        let ws = WorkspaceNode {
            id: Uuid::new_v4(),
            name: "reopen workspace".into(),
            slug: format!("reopen-ws-{}", Uuid::new_v4().simple()),
            description: Some("kept".into()),
            created_at: now,
            updated_at: None,
            metadata: serde_json::json!({"k": 1}),
        };
        let jalon = WorkspaceMilestoneNode {
            id: Uuid::new_v4(),
            workspace_id: ws.id,
            title: "jalon".into(),
            description: Some("décrit".into()),
            status: MilestoneStatus::InProgress,
            target_date: Some(now),
            closed_at: None,
            created_at: now,
            tags: vec!["a".into()],
        };
        let res = ResourceNode {
            id: Uuid::new_v4(),
            workspace_id: Some(ws.id),
            project_id: None,
            name: "contrat".into(),
            resource_type: ResourceType::ApiContract,
            file_path: "api.yaml".into(),
            url: Some("https://example.invalid/api".into()),
            format: Some("openapi".into()),
            version: Some("3".into()),
            description: Some("le contrat".into()),
            created_at: now,
            updated_at: None,
            metadata: serde_json::json!({}),
        };

        let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
        store.create_project(&p).await.unwrap();
        store.create_workspace(&ws).await.unwrap();
        store.add_project_to_workspace(ws.id, p.id).await.unwrap();
        store.create_workspace_milestone(&jalon).await.unwrap();
        store.create_resource(&res).await.unwrap();
        store
            .link_project_implements_resource(p.id, res.id)
            .await
            .unwrap();
        let mut comps = Vec::new();
        for name in ["api", "db"] {
            let id = store
                .upsert_derived_component(DerivedComponentWrite {
                    workspace_id: ws.id,
                    name: name.into(),
                    component_type: ComponentType::Service,
                    description: None,
                    runtime: None,
                    tags: vec![],
                    config: serde_json::json!({}),
                })
                .await
                .unwrap();
            comps.push((name, id));
        }
        let c_api = comps[0].1;
        let c_db = comps[1].1;
        store
            .add_component_dependency(c_api, c_db, Some("sql".into()), false)
            .await
            .unwrap();
        store.map_component_to_project(c_api, p.id).await.unwrap();
        let api = store.get_component(c_api).await.unwrap().unwrap();
        let second = ComponentNode {
            id: Uuid::new_v4(),
            ..api.clone()
        };
        store.create_component(&second).await.unwrap();
        store.close().await.unwrap();

        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert_eq!(store.rapport_d_ouverture().brouillons_supprimes, 0);
        assert!(store.rapport_d_ouverture().en_quarantaine.is_empty());
        let mut named_api = store.list_components(ws.id).await.unwrap();
        named_api.retain(|c| c.name == "api");
        assert_eq!(
            named_api.len(),
            2,
            "two components of the same name are two"
        );
        assert_eq!(
            serde_json::to_value(store.get_workspace(ws.id).await.unwrap().unwrap()).unwrap(),
            serde_json::to_value(&ws).unwrap(),
            "the workspace reads back identical"
        );
        assert_eq!(
            store
                .list_workspace_projects(ws.id)
                .await
                .unwrap()
                .iter()
                .map(|x| x.id)
                .collect::<Vec<_>>(),
            vec![p.id],
            "membership comes back from the edges"
        );
        // Every field, the list of tags and the dates included: a count would not
        // see a status, a date or a type lost by the round-trip.
        assert_eq!(
            store
                .list_workspace_milestones(ws.id)
                .await
                .unwrap()
                .iter()
                .map(|m| serde_json::to_value(m).unwrap())
                .collect::<Vec<_>>(),
            vec![serde_json::to_value(&jalon).unwrap()],
            "the milestone reads back identical"
        );
        assert_eq!(
            store
                .list_workspace_resources(ws.id)
                .await
                .unwrap()
                .iter()
                .map(|r| serde_json::to_value(r).unwrap())
                .collect::<Vec<_>>(),
            vec![serde_json::to_value(&res).unwrap()],
            "the resource reads back identical"
        );
        assert_eq!(
            store.get_resource_implementers(res.id).await.unwrap().len(),
            1
        );
        let topo = store.get_workspace_topology(ws.id).await.unwrap();
        let (_, nom, deps) = topo.iter().find(|(c, _, _)| c.id == c_api).unwrap();
        assert_eq!(nom.as_deref(), Some("reopen project"));
        assert_eq!(deps.len(), 1);
        // `false`, not the default `true` a missing edge property reads as: the
        // property is written and replayed.
        assert_eq!(
            (deps[0].to_id, deps[0].protocol.as_deref(), deps[0].required),
            (c_db, Some("sql"), false)
        );
        store.close().await.unwrap();
    }

    fn espace() -> WorkspaceNode {
        WorkspaceNode {
            id: Uuid::new_v4(),
            name: "ws".into(),
            slug: format!("ws-{}", Uuid::new_v4().simple()),
            description: None,
            created_at: Utc::now(),
            updated_at: None,
            metadata: serde_json::json!({}),
        }
    }

    fn jalon_de(ws: Uuid) -> WorkspaceMilestoneNode {
        WorkspaceMilestoneNode {
            id: Uuid::new_v4(),
            workspace_id: ws,
            title: "jalon".into(),
            description: None,
            status: MilestoneStatus::Open,
            target_date: None,
            closed_at: None,
            created_at: Utc::now(),
            tags: vec![],
        }
    }

    /// The workspace node is gone from the engine while the index holds it (an
    /// index and a base that disagree): `delete_workspace` refuses and deletes
    /// NOTHING. Its children are still there, before and after a reopen.
    #[tokio::test]
    async fn delete_workspace_writes_nothing_when_it_refuses() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let ws = espace();
        let j = jalon_de(ws.id);
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_workspace(&ws).await.unwrap();
            store.create_workspace_milestone(&j).await.unwrap();
            assert!(store.supprimer_noeud_brut_pour_test("Workspace", ws.id));
            let e = store.delete_workspace(ws.id).await.unwrap_err();
            assert!(format!("{e:#}").contains("rien n'a été supprimé"), "{e:#}");
            assert!(store.get_workspace_milestone(j.id).await.unwrap().is_some());
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert!(
            store.get_workspace_milestone(j.id).await.unwrap().is_some(),
            "the refused deletion deleted the child"
        );
    }

    /// `delete_workspace` cut after its marker and one child: the next open
    /// finishes it rather than serving the workspace with part of its children.
    #[tokio::test]
    async fn a_workspace_deletion_cut_half_way_is_finished_at_open() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let ws = espace();
        let jalons: Vec<WorkspaceMilestoneNode> = (0..3).map(|_| jalon_de(ws.id)).collect();
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_workspace(&ws).await.unwrap();
            for j in &jalons {
                store.create_workspace_milestone(j).await.unwrap();
            }
            // Step 1 is the marker, step 2 the first child deleted.
            store.interrompre_au_prochain(Interruption::AvantEtape(2));
            assert!(store.delete_workspace(ws.id).await.is_err());
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert_eq!(store.rapport_d_ouverture().suppressions_achevees, 1);
        assert!(store.get_workspace(ws.id).await.unwrap().is_none());
        for j in &jalons {
            assert!(store.get_workspace_milestone(j.id).await.unwrap().is_none());
        }
        assert_eq!(store.noeuds_de_label_pour_test("WorkspaceMilestone"), 0);
    }

    /// A quarantined milestone (it no longer decodes) is still reached by its
    /// workspace's `HAS_WORKSPACE_MILESTONE` edge: the online deletion takes it, as
    /// the repair at open and Neo4j's cascade do. The final base does not depend on
    /// a cut.
    #[tokio::test]
    async fn a_quarantined_child_goes_with_its_workspace() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let ws = espace();
        let j = jalon_de(ws.id);
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_workspace(&ws).await.unwrap();
            store.create_workspace_milestone(&j).await.unwrap();
            assert!(store.ecrire_propriete_brute_pour_test(
                "WorkspaceMilestone",
                j.id,
                "title",
                None
            ));
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert!(
            store.get_workspace_milestone(j.id).await.unwrap().is_none(),
            "quarantined"
        );
        store.delete_workspace(ws.id).await.unwrap();
        assert_eq!(store.noeuds_de_label_pour_test("WorkspaceMilestone"), 0);
    }

    /// A milestone status stored in PascalCase (a base migrated from Neo4j) reads
    /// as Neo4j reads it, and the filter sees it under that status.
    #[tokio::test]
    async fn a_pascal_case_milestone_status_reads_as_on_neo4j() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let ws = espace();
        let j = jalon_de(ws.id);
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_workspace(&ws).await.unwrap();
            store.create_workspace_milestone(&j).await.unwrap();
            assert!(store.ecrire_propriete_brute_pour_test(
                "WorkspaceMilestone",
                j.id,
                "status",
                Some(ValeurBrute::Texte("InProgress"))
            ));
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert_eq!(
            store
                .get_workspace_milestone(j.id)
                .await
                .unwrap()
                .unwrap()
                .status,
            MilestoneStatus::InProgress
        );
        let (_, en_cours) = store
            .list_workspace_milestones_filtered(ws.id, Some("in_progress"), 10, 0)
            .await
            .unwrap();
        let (_, ouverts) = store
            .list_workspace_milestones_filtered(ws.id, Some("open"), 10, 0)
            .await
            .unwrap();
        assert_eq!((en_cours, ouverts), (1, 0));
    }
}

/// What only the obrain adapter does for plans: the deletion of a plan does not
/// depend on the other domains' nodes, a creation stopped at any point of its
/// protocol reopens as nothing or as the whole plan, the status is read as Neo4j
/// reads it, and a migrated plan linked by `HAS_PLAN` to several projects is
/// served under each of them, as on Neo4j.
#[cfg(feature = "obrain-backend")]
mod obrain_plan_specifique {
    use chrono::{TimeZone, Utc};
    use project_orchestrator::neo4j::models::{PlanNode, PlanStatus, ProjectNode, WorkspaceNode};
    use project_orchestrator::neo4j::traits::{PlanStore, ProjectStore, WorkspaceStore};
    use project_orchestrator::obrain::{
        Creation, Interruption, NonPorte, ObrainGraphStore, ValeurBrute,
    };
    use project_orchestrator::plan::models::UpdatePlanRequest;
    use uuid::Uuid;

    fn projet(label: &str) -> ProjectNode {
        let mut p = super::conformance::a_project(label);
        p.created_at = Utc.timestamp_opt(1_700_000_000, 0).unwrap();
        p
    }

    fn plan(project_id: Option<Uuid>) -> PlanNode {
        PlanNode {
            id: Uuid::new_v4(),
            title: "plan".into(),
            description: "description".into(),
            status: PlanStatus::Draft,
            created_at: Utc.timestamp_opt(1_700_000_000, 0).unwrap(),
            created_by: "test".into(),
            priority: 3,
            project_id,
            execution_context: None,
            persona: None,
        }
    }

    /// A plan is deleted although the base holds nodes of other domains (a
    /// workspace here): only what hangs from the plan counts.
    #[tokio::test]
    async fn delete_plan_ignores_the_nodes_of_other_domains() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let ws = WorkspaceNode {
            id: Uuid::new_v4(),
            name: "ws".into(),
            slug: format!("ws-{}", Uuid::new_v4().simple()),
            description: None,
            created_at: Utc::now(),
            updated_at: None,
            metadata: serde_json::json!({}),
        };
        store.create_workspace(&ws).await.unwrap();
        let x = plan(None);
        store.create_plan(&x).await.unwrap();
        store.delete_plan(x.id).await.unwrap();
        assert!(store.get_plan(x.id).await.unwrap().is_none());
    }

    /// A plan with an edge to a task that the index does not hold is refused by name: the
    /// cascade would leave the task behind.
    #[tokio::test]
    async fn delete_plan_refuses_a_plan_with_a_task_it_does_not_serve() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let x = plan(None);
        store.create_plan(&x).await.unwrap();
        let tache = Uuid::new_v4().to_string();
        store.creer_noeud_brut_pour_test("Task", &[("id", ValeurBrute::Texte(&tache))]);
        assert!(store.creer_arete_brute_pour_test(
            ("Plan", x.id),
            ("Task", tache.parse().unwrap()),
            "HAS_TASK"
        ));
        let e = store.delete_plan(x.id).await.unwrap_err();
        assert_eq!(
            e.downcast_ref::<NonPorte>(),
            Some(&NonPorte("PlanStore::delete_plan (cascade)"))
        );
        assert!(format!("{e:#}").contains("HAS_TASK"), "{e:#}");
        assert!(store.get_plan(x.id).await.unwrap().is_some());
    }

    /// A creation stopped at each point of the draft-marker protocol: before the
    /// marker is removed, the reopened base has no plan and one draft deleted;
    /// after, the whole plan.
    #[tokio::test]
    async fn an_interrupted_creation_reopens_as_nothing_or_the_whole_plan() {
        let mut points = vec![Interruption::ApresLeNoeud, Interruption::ApresLeMarqueur];
        points.extend((1..=8).map(Interruption::ApresLaPropriete));
        points.push(Interruption::AvantLeRetraitDuMarqueur);
        points.push(Interruption::ApresLeRetraitDuMarqueur);
        for point in points {
            let dir = tempfile::tempdir().unwrap();
            let chemin = dir.path().join("base");
            let x = plan(None);
            {
                let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
                store.interrompre_au_prochain(point);
                let e = store.create_plan(&x).await.unwrap_err();
                assert!(
                    format!("{e:#}").contains("interruption injectée"),
                    "{point:?}: {e:#}"
                );
                store.close().await.unwrap();
            }
            let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
            let rapport = store.rapport_d_ouverture().clone();
            assert!(rapport.en_quarantaine.is_empty(), "{point:?}: {rapport:?}");
            let relu = store.get_plan(x.id).await.unwrap();
            if point == Interruption::ApresLeRetraitDuMarqueur {
                assert_eq!(rapport.brouillons_supprimes, 0, "{point:?}");
                assert_eq!(
                    serde_json::to_value(relu.expect("committed")).unwrap(),
                    serde_json::to_value(&x).unwrap(),
                    "{point:?}"
                );
            } else {
                assert_eq!(rapport.brouillons_supprimes, 1, "{point:?}");
                assert!(relu.is_none(), "{point:?}");
            }
            store.close().await.unwrap();
        }
    }

    /// The stored status is read as Neo4j reads it: `in_progress` decodes as
    /// `InProgress` but is not active (the filter compares the stored string), and a
    /// plan with no status is quarantined (Neo4j's read fails).
    #[tokio::test]
    async fn the_stored_status_is_read_as_neo4j_reads_it() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let p = projet("plan-statut");
        let migre = plan(Some(p.id));
        let sans_statut = plan(Some(p.id));
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_project(&p).await.unwrap();
            store.create_plan(&migre).await.unwrap();
            store.create_plan(&sans_statut).await.unwrap();
            assert!(store.ecrire_propriete_brute_pour_test(
                "Plan",
                migre.id,
                "status",
                Some(ValeurBrute::Texte("in_progress"))
            ));
            assert!(store.ecrire_propriete_brute_pour_test("Plan", sans_statut.id, "status", None));
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert_eq!(
            store.get_plan(migre.id).await.unwrap().unwrap().status,
            PlanStatus::InProgress
        );
        assert!(store.list_active_plans().await.unwrap().is_empty());
        assert_eq!(store.count_project_plans(p.id).await.unwrap(), 0);
        let (page, total) = store
            .list_plans_for_project(p.id, Some(vec!["in_progress".into()]), 10, 0)
            .await
            .unwrap();
        assert!(
            page.is_empty() && total == 0,
            "the filter compares the stored string: in_progress becomes InProgress, which is not stored"
        );
        assert!(store.get_plan(sans_statut.id).await.unwrap().is_none());
        assert!(store
            .rapport_d_ouverture()
            .en_quarantaine
            .iter()
            .any(|q| q.contains("status")));
    }

    /// The project lists need the project (Neo4j's `MATCH (project:Project {id})`):
    /// a plan whose project is absent is listed under no project.
    #[tokio::test]
    async fn a_plan_of_an_absent_project_is_listed_under_none() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let p = projet("plan-absent");
        let x = plan(Some(p.id));
        let ailleurs = Uuid::new_v4();
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_project(&p).await.unwrap();
            store.create_plan(&x).await.unwrap();
            let ailleurs_s = ailleurs.to_string();
            assert!(store.ecrire_propriete_brute_pour_test(
                "Plan",
                x.id,
                "project_id",
                Some(ValeurBrute::Texte(&ailleurs_s))
            ));
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert!(store.get_plan(x.id).await.unwrap().is_some());
        assert!(store.list_project_plans(ailleurs).await.unwrap().is_empty());
        assert_eq!(store.count_project_plans(ailleurs).await.unwrap(), 0);
        let (page, total) = store
            .list_plans_for_project(ailleurs, None, 10, 0)
            .await
            .unwrap();
        assert!(page.is_empty() && total == 0);
    }

    /// A migrated plan linked by `HAS_PLAN` to A and to B (`project_id = B`):
    /// Neo4j lists it under both, and so does this backend now that the links are
    /// ported (`constraint.rs`). It is not quarantined.
    #[tokio::test]
    async fn a_plan_linked_to_several_projects_is_served_under_each() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let a = projet("plan-a");
        let b = projet("plan-b");
        let x = plan(Some(b.id));
        let seul = plan(Some(b.id));
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_project(&a).await.unwrap();
            store.create_project(&b).await.unwrap();
            store.create_plan(&x).await.unwrap();
            store.create_plan(&seul).await.unwrap();
            for (projet, plan) in [(a.id, x.id), (b.id, x.id), (b.id, seul.id)] {
                assert!(store.creer_arete_brute_pour_test(
                    ("Project", projet),
                    ("Plan", plan),
                    "HAS_PLAN"
                ));
            }
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert!(store.rapport_d_ouverture().en_quarantaine.is_empty());
        let ids = |v: Vec<PlanNode>| {
            let mut v: Vec<Uuid> = v.into_iter().map(|p| p.id).collect();
            v.sort();
            v
        };
        assert_eq!(
            ids(store.list_project_plans(a.id).await.unwrap()),
            vec![x.id]
        );
        let mut sous_b = vec![x.id, seul.id];
        sous_b.sort();
        assert_eq!(ids(store.list_project_plans(b.id).await.unwrap()), sous_b);
        let mut slugs = vec![a.slug.clone(), b.slug.clone()];
        slugs.sort();
        assert_eq!(store.list_plan_project_slugs(x.id).await.unwrap(), slugs);
        assert_eq!(
            store.get_plan(x.id).await.unwrap().unwrap().project_id,
            Some(b.id)
        );
    }

    /// The id of a quarantined plan is reserved: creating a plan with it is
    /// refused (Neo4j's uniqueness constraint), and writes no second node.
    #[tokio::test]
    async fn the_id_of_a_quarantined_plan_is_reserved() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let x = plan(None);
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_plan(&x).await.unwrap();
            assert!(store.ecrire_propriete_brute_pour_test("Plan", x.id, "status", None));
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert!(store.get_plan(x.id).await.unwrap().is_none(), "quarantined");
        let e = store.create_plan(&x).await.unwrap_err();
        assert!(format!("{e:#}").contains("réservé"), "{e:#}");
        assert_eq!(store.noeuds_de_label_pour_test("Plan"), 1);
    }

    /// An empty update on a closed base refuses like every other operation.
    #[tokio::test]
    async fn an_empty_update_on_a_closed_base_refuses() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        store.close().await.unwrap();
        let vide = UpdatePlanRequest {
            title: None,
            description: None,
            priority: None,
        };
        let e = store.update_plan(Uuid::new_v4(), &vide).await.unwrap_err();
        assert!(format!("{e:#}").contains("fermée"), "{e:#}");
    }
}

/// What only the obrain adapter does for the release domain: the four entities
/// read back identical after a close and an open, a creation stopped before its
/// commit point is a draft deleted at open, a status is required, and an
/// environment deletion cut half way is finished at open. Its links are in
/// `tests/obrain_liens.rs`.
#[cfg(feature = "obrain-backend")]
mod obrain_release_specifique {
    use chrono::{Duration, TimeZone, Utc};
    use project_orchestrator::neo4j::models::{
        DeploymentNode, DeploymentStatus, EnvironmentKind, EnvironmentNode, MilestoneNode,
        MilestoneStatus, ReleaseNode, ReleaseStatus,
    };
    use project_orchestrator::neo4j::traits::{ProjectStore, ReleaseStore};
    use project_orchestrator::obrain::{Creation, Interruption, ObrainGraphStore, ValeurBrute};
    use uuid::Uuid;

    fn t(s: i64) -> chrono::DateTime<Utc> {
        Utc.timestamp_opt(1_700_000_000 + s, 0).unwrap()
    }

    fn release(p: Uuid) -> ReleaseNode {
        ReleaseNode {
            id: Uuid::new_v4(),
            version: "1.2.3".into(),
            title: Some("titre".into()),
            description: Some("description".into()),
            status: ReleaseStatus::InProgress,
            target_date: Some(t(100)),
            released_at: None,
            created_at: t(1),
            project_id: p,
        }
    }

    fn environnement(p: Uuid) -> EnvironmentNode {
        EnvironmentNode {
            id: Uuid::new_v4(),
            project_id: p,
            name: format!("env-{}", Uuid::new_v4().simple()),
            kind: EnvironmentKind::Staging,
            url: Some("https://example.invalid".into()),
            description: Some("préprod".into()),
            config: Some("{\"region\":\"eu\"}".into()),
            created_at: t(2),
        }
    }

    fn deploiement(env: Uuid, k: i64) -> DeploymentNode {
        DeploymentNode {
            id: Uuid::new_v4(),
            environment_id: env,
            version: Some(format!("1.0.{k}")),
            commit_sha: Some("abc123".into()),
            status: DeploymentStatus::Succeeded,
            notes: Some("ok".into()),
            created_by: "ci".into(),
            started_at: t(10 + k),
            finished_at: Some(t(10 + k) + Duration::seconds(5)),
        }
    }

    fn jalon(p: Uuid) -> MilestoneNode {
        MilestoneNode {
            id: Uuid::new_v4(),
            title: "jalon".into(),
            description: Some("d".into()),
            status: MilestoneStatus::InProgress,
            target_date: Some(t(50)),
            closed_at: None,
            created_at: t(3),
            project_id: p,
        }
    }

    fn json<T: serde::Serialize>(v: &T) -> serde_json::Value {
        serde_json::to_value(v).unwrap()
    }

    /// The four entities read back identical after a close and an open.
    #[tokio::test]
    async fn the_four_entities_survive_close_and_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let p = super::conformance::a_project("release-reopen");
        let r = release(p.id);
        let e = environnement(p.id);
        let d = deploiement(e.id, 1);
        let j = jalon(p.id);
        {
            let s = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            s.create_project(&p).await.unwrap();
            s.create_release(&r).await.unwrap();
            s.create_environment(&e).await.unwrap();
            s.create_deployment(&d).await.unwrap();
            s.create_milestone(&j).await.unwrap();
            s.close().await.unwrap();
        }
        let s = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert_eq!(s.rapport_d_ouverture().brouillons_supprimes, 0);
        assert_eq!(json(&s.get_release(r.id).await.unwrap().unwrap()), json(&r));
        assert_eq!(
            json(&s.get_environment(e.id).await.unwrap().unwrap()),
            json(&e)
        );
        assert_eq!(
            json(&s.get_deployment(d.id).await.unwrap().unwrap()),
            json(&d)
        );
        assert_eq!(
            json(&s.get_milestone(j.id).await.unwrap().unwrap()),
            json(&j)
        );
    }

    /// A release creation stopped before its marker is removed is a draft: deleted
    /// at open, counted, and the release is absent.
    #[tokio::test]
    async fn an_interrupted_creation_is_a_draft_deleted_at_open() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let p = super::conformance::a_project("release-draft");
        let r = release(p.id);
        {
            let s = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            s.create_project(&p).await.unwrap();
            s.interrompre_au_prochain(Interruption::AvantLeRetraitDuMarqueur);
            assert!(s.create_release(&r).await.is_err());
            s.close().await.unwrap();
        }
        let s = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert_eq!(s.rapport_d_ouverture().brouillons_supprimes, 1);
        assert!(s.get_release(r.id).await.unwrap().is_none());
    }

    /// A release and a milestone with no `status` are quarantined (Neo4j's read
    /// fails on them); a legacy PascalCase status is read and filtered as snake_case.
    #[tokio::test]
    async fn a_status_is_required_and_a_legacy_spelling_is_read() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let p = super::conformance::a_project("release-status");
        let r = release(p.id);
        let j = jalon(p.id);
        let legacy = jalon(p.id);
        {
            let s = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            s.create_project(&p).await.unwrap();
            s.create_release(&r).await.unwrap();
            s.create_milestone(&j).await.unwrap();
            s.create_milestone(&legacy).await.unwrap();
            assert!(s.ecrire_propriete_brute_pour_test("Release", r.id, "status", None));
            assert!(s.ecrire_propriete_brute_pour_test("Milestone", j.id, "status", None));
            assert!(s.ecrire_propriete_brute_pour_test(
                "Milestone",
                legacy.id,
                "status",
                Some(ValeurBrute::Texte("InProgress"))
            ));
            s.close().await.unwrap();
        }
        let s = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert!(s.get_release(r.id).await.unwrap().is_none());
        assert!(s.get_milestone(j.id).await.unwrap().is_none());
        let q = &s.rapport_d_ouverture().en_quarantaine;
        assert_eq!(
            q.iter().filter(|x| x.contains("status")).count(),
            2,
            "{q:?}"
        );
        let (page, total) = s
            .list_milestones_filtered(p.id, Some(vec!["in_progress".into()]), 10, 0, None, "asc")
            .await
            .unwrap();
        assert_eq!((page.len(), total), (1, 1));
        assert_eq!(page[0].status, MilestoneStatus::InProgress);
    }

    /// `delete_environment` cut after the marker and one deployment: the next open
    /// finishes it — no environment, no deployment, one deletion finished — rather
    /// than serving the environment with part of its deployments.
    #[tokio::test]
    async fn an_environment_deletion_cut_half_way_is_finished_at_open() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let p = super::conformance::a_project("env-cut");
        let e = environnement(p.id);
        let ds: Vec<DeploymentNode> = (1..=3).map(|k| deploiement(e.id, k)).collect();
        {
            let s = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            s.create_project(&p).await.unwrap();
            s.create_environment(&e).await.unwrap();
            for d in &ds {
                s.create_deployment(d).await.unwrap();
            }
            // Step 1 is the marker, step 2 the first deployment deleted.
            s.interrompre_au_prochain(Interruption::AvantEtape(2));
            assert!(s.delete_environment(e.id).await.is_err());
            s.close().await.unwrap();
        }
        let s = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert_eq!(s.rapport_d_ouverture().suppressions_achevees, 1);
        assert!(s.get_environment(e.id).await.unwrap().is_none());
        for d in &ds {
            assert!(s.get_deployment(d.id).await.unwrap().is_none());
        }
        assert_eq!(s.noeuds_de_label_pour_test("Deployment"), 0);
        assert_eq!(s.noeuds_de_label_pour_test("Environment"), 0);
    }

    /// A quarantined deployment (it no longer decodes) still belongs to its
    /// environment: deleting the environment deletes it, online, as Neo4j's
    /// `DETACH DELETE d, e` does.
    #[tokio::test]
    async fn a_quarantined_deployment_goes_with_its_environment() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let p = super::conformance::a_project("env-quarantaine");
        let e = environnement(p.id);
        let d = deploiement(e.id, 1);
        {
            let s = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            s.create_project(&p).await.unwrap();
            s.create_environment(&e).await.unwrap();
            s.create_deployment(&d).await.unwrap();
            assert!(s.ecrire_propriete_brute_pour_test("Deployment", d.id, "started_at", None));
            s.close().await.unwrap();
        }
        let s = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert!(
            s.get_deployment(d.id).await.unwrap().is_none(),
            "quarantined"
        );
        s.delete_environment(e.id).await.unwrap();
        assert_eq!(s.noeuds_de_label_pour_test("Deployment"), 0);
    }

    /// The environment node is gone from the engine while the index holds it: the
    /// deletion refuses and deletes no deployment.
    #[tokio::test]
    async fn delete_environment_writes_nothing_when_it_refuses() {
        let s = ObrainGraphStore::open_temporary().unwrap();
        let p = super::conformance::a_project("env-refus");
        let e = environnement(p.id);
        let d = deploiement(e.id, 1);
        s.create_project(&p).await.unwrap();
        s.create_environment(&e).await.unwrap();
        s.create_deployment(&d).await.unwrap();
        assert!(s.supprimer_noeud_brut_pour_test("Environment", e.id));
        let err = s.delete_environment(e.id).await.unwrap_err();
        assert!(
            format!("{err:#}").contains("rien n'a été supprimé"),
            "{err:#}"
        );
        assert_eq!(s.noeuds_de_label_pour_test("Deployment"), 1);
    }
}

/// What only the obrain adapter does for the federation: the total order of the
/// lists, the drafts and the duplicates.
#[cfg(feature = "obrain-backend")]
mod obrain_federation_specifique {
    use chrono::{TimeZone, Utc};
    use project_orchestrator::neo4j::traits::FederationStore;
    use project_orchestrator::obrain::{Creation, Interruption, ObrainGraphStore, ValeurBrute};
    use uuid::Uuid;

    /// Servers by `(server_id, most recent created_at, id)`, tools by `(name, id)`:
    /// the exact order, ties included. The two servers `alpha` are the case of a
    /// server connected again after a failed reconnection: the newer comes first,
    /// whatever their ids, so startup restores the latest configuration.
    #[tokio::test]
    async fn the_lists_follow_the_total_order() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let project = Uuid::new_v4();
        let mk = |sid: &str, id: u128, t: i64| {
            let mut s = super::conformance::an_mcp_server(project, sid);
            s.id = Uuid::from_u128(id);
            s.created_at = Utc.timestamp_opt(1_700_000_000 + t, 0).unwrap();
            s
        };
        let ancien = mk("alpha", 1, 0);
        let recent = mk("alpha", 2, 100);
        let meme_instant_a = mk("beta", 3, 0);
        let meme_instant_b = mk("beta", 4, 0);
        let zeta = mk("zeta", 5, 0);
        for s in [&zeta, &meme_instant_b, &ancien, &recent, &meme_instant_a] {
            store.create_mcp_server(s).await.unwrap();
        }
        let attendu = vec![
            recent.id,
            ancien.id,
            meme_instant_a.id,
            meme_instant_b.id,
            zeta.id,
        ];
        let ids = |v: Vec<project_orchestrator::neo4j::models::McpServerNode>| {
            v.into_iter().map(|s| s.id).collect::<Vec<_>>()
        };
        assert_eq!(ids(store.list_all_mcp_servers().await.unwrap()), attendu);
        assert_eq!(ids(store.list_mcp_servers(project).await.unwrap()), attendu);

        // `delete_mcp_server_by_server_id` still finds every server of the id.
        store.delete_mcp_server_by_server_id("alpha").await.unwrap();
        assert_eq!(
            ids(store.list_all_mcp_servers().await.unwrap()),
            vec![meme_instant_a.id, meme_instant_b.id, zeta.id]
        );

        let mut tools = Vec::new();
        for (name, id) in [("read", 9u128), ("write", 1), ("read", 7)] {
            let mut t = super::conformance::an_mcp_tool("outils", name);
            t.id = Uuid::from_u128(id);
            store.create_mcp_tool(&t).await.unwrap();
            tools.push(t);
        }
        let listed: Vec<Uuid> = store
            .list_mcp_tools_for_server("outils")
            .await
            .unwrap()
            .into_iter()
            .map(|t| t.id)
            .collect();
        assert_eq!(
            listed,
            vec![Uuid::from_u128(7), Uuid::from_u128(9), Uuid::from_u128(1)]
        );
    }

    /// A server or tool creation stopped before its commit point is a draft: deleted
    /// at open, counted, absent.
    #[tokio::test]
    async fn an_interrupted_creation_is_a_draft_deleted_at_open() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let s = super::conformance::an_mcp_server(Uuid::nil(), "brouillon");
        let t = super::conformance::an_mcp_tool("brouillon", "read");
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.interrompre_au_prochain(Interruption::ApresLaPropriete(3));
            assert!(store.create_mcp_server(&s).await.is_err());
            store.interrompre_au_prochain(Interruption::AvantLeRetraitDuMarqueur);
            assert!(store.create_mcp_tool(&t).await.is_err());
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert_eq!(store.rapport_d_ouverture().brouillons_supprimes, 2);
        assert!(store.get_mcp_server(s.id).await.unwrap().is_none());
        assert!(store.list_all_mcp_servers().await.unwrap().is_empty());
        assert!(store
            .list_mcp_tools_for_server("brouillon")
            .await
            .unwrap()
            .is_empty());
    }

    /// A second creation with a taken id is refused and writes nothing; a duplicate
    /// found at open (a corrupted base) is quarantined and named, the first kept.
    #[tokio::test]
    async fn a_duplicate_id_is_refused_and_quarantined_at_open() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let s = super::conformance::an_mcp_server(Uuid::nil(), "double");
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_mcp_server(&s).await.unwrap();
            let mut autre = super::conformance::an_mcp_server(Uuid::nil(), "autre");
            autre.id = s.id;
            let e = store.create_mcp_server(&autre).await.unwrap_err();
            assert!(format!("{e:#}").contains("existe déjà"), "{e:#}");
            assert_eq!(store.noeuds_de_label_pour_test("McpServer"), 1);
            // The duplicate a corrupted base would hold, written behind the index.
            let id = s.id.to_string();
            let cree = s.created_at.to_rfc3339();
            store.creer_noeud_brut_pour_test(
                "McpServer",
                &[
                    ("id", ValeurBrute::Texte(&id)),
                    ("project_id", ValeurBrute::Texte(&Uuid::nil().to_string())),
                    ("server_id", ValeurBrute::Texte("intrus")),
                    ("created_at", ValeurBrute::Texte(&cree)),
                ],
            );
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert_eq!(
            store.get_mcp_server(s.id).await.unwrap().unwrap().server_id,
            "double",
            "the first created is kept"
        );
        assert!(store
            .rapport_d_ouverture()
            .en_quarantaine
            .iter()
            .any(|q| q.contains("McpServer") && q.contains("déjà pris")));
    }

    /// An unreadable optional timestamp reads as absent (Neo4j's `.ok()`): the
    /// server is still served and reconnected at startup.
    #[tokio::test]
    async fn an_unreadable_optional_timestamp_reads_as_absent() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let s = super::conformance::an_mcp_server(Uuid::nil(), "horodatage");
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_mcp_server(&s).await.unwrap();
            assert!(store.ecrire_propriete_brute_pour_test(
                "McpServer",
                s.id,
                "last_connected_at",
                Some(ValeurBrute::Texte("pas une date"))
            ));
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        let lu = store.get_mcp_server(s.id).await.unwrap().expect("served");
        assert_eq!(lu.last_connected_at, None);
    }
}

/// The note domain: the checks that call nothing but `NoteStore` (and the
/// project they attach to). On the mock, what comes first only: for the tests of the
/// callers of the store, it keeps two links from a note to one entity, and calls
/// obsolete a note that another replaces.
macro_rules! note_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_note_roundtrip,
                check_note_update_rescope_delete,
                check_note_list_order_and_paging,
                check_note_entity_links,
                check_note_supersede_and_confirm,
                check_note_needing_review,
                check_the_most_important_notes_come_first,
            ]
        );
    };
}

conformance_suite!(
    mock_note_order,
    MockFactory,
    [check_the_most_important_notes_come_first]
);
note_checks!(neo4j_note, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
note_checks!(obrain_note, ObrainFactory);

/// The commit domain's checks: the node part of `CommitStore`, on the same fixtures
/// for the three backends.
macro_rules! commit_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_commit_roundtrip,
                check_commit_upsert_on_hash,
                check_commit_long_message,
                check_commit_delete_idempotent,
            ]
        );
    };
}

commit_checks!(mock_commit, MockFactory);
commit_checks!(neo4j_commit, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
commit_checks!(obrain_commit, ObrainFactory);

/// The ingress journal and the delivery claims (`PlanRunStore`): the checks that
/// call nothing else, on the same fixtures for every backend ported to them.
/// Neo4j runs them in `all_checks!`; the mock runs them there too and here, next
/// to the obrain backend, so the three are read side by side.
macro_rules! ingress_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_external_event_journal,
                check_external_delivery_claim,
                check_concurrent_external_delivery_claim,
                check_external_delivery_release,
                check_external_event_purge,
            ]
        );
    };
}

ingress_checks!(mock_ingress, MockFactory);
#[cfg(feature = "obrain-backend")]
ingress_checks!(obrain_ingress, ObrainFactory);

/// The plan's constraints and its links to projects: same checks, same
/// fixtures, on each backend that has ported them.
macro_rules! plan_constraint_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [check_plan_constraints, check_plan_project_links]
        );
    };
}

plan_constraint_checks!(mock_plan_constraint, MockFactory);
plan_constraint_checks!(neo4j_plan_constraint, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
plan_constraint_checks!(obrain_plan_constraint, ObrainFactory);

/// The task half of the plan domain: tasks, dependencies, graphs and waves,
/// steps, the day plan, and concurrent writes on them. Same checks, same
/// fixtures, on every backend that ports them.
macro_rules! task_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_task_roundtrip_and_lifecycle,
                check_task_dependencies_and_waves,
                check_step_lifecycle,
                check_day_plan,
                check_task_concurrent_status_and_steps,
            ]
        );
    };
}

task_checks!(mock_task, MockFactory);
task_checks!(neo4j_task, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
task_checks!(obrain_task, ObrainFactory);

/// The analytics domain, sub-lot A1 (`AnalyticsStore`): profiles, rules, routing,
/// frustration. Same checks, same fixtures, on every backend that ports them.
macro_rules! analytics_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_analytics_profiles,
                check_analytics_topology_rules,
                check_analytics_user_profile,
                check_analytics_routing,
                check_analytics_frustration_and_step_parent,
                check_analytics_agent_knowledge,
            ]
        );
    };
}

/// The neural layer of the notes (`AnalyticsStore`, sub-lot A2): synapses, energy, scars.
macro_rules! neural_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_neural_synapses,
                check_neural_degree_ceiling,
                check_neural_last_free_slot,
                check_neural_dead_ends,
                check_neural_energy_and_scars
            ]
        );
    };
}

neural_checks!(mock_neural, MockFactory);
neural_checks!(neo4j_neural, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
neural_checks!(obrain_neural, ObrainFactory);

/// The memory layer and its maintenance (`AnalyticsStore`): shadow traces, auto-observed notes,
/// the scope of a protocol.
macro_rules! memoire_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_memory_shadow_traces,
                check_memory_auto_observed,
                check_memory_rescope_protocol
            ]
        );
    };
}

memoire_checks!(mock_memoire, MockFactory);
memoire_checks!(neo4j_memoire, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
memoire_checks!(obrain_memoire, ObrainFactory);

/// The epistemic layer (`NoteStore`, and the reasoning trees of `ProtocolRunStore`). What a
/// consultation adds to it is in `all_checks!`, written with the storage of #1465.
macro_rules! epistemic_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_claim_is_written_revised_and_restored,
                check_reasoning_tree_of_a_run,
            ]
        );
    };
}

epistemic_checks!(mock_epistemic, MockFactory);
epistemic_checks!(neo4j_epistemic, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
epistemic_checks!(obrain_epistemic, ObrainFactory);

// The consultations on obrain: those checks of `all_checks!`.
#[cfg(feature = "obrain-backend")]
conformance_suite!(
    obrain_consultation,
    ObrainFactory,
    [
        check_consult_run_lifecycle,
        check_consult_run_refuses_non_finite_spend,
        check_observation_sourced_from_a_graph_node,
        check_deduction_provenance_produced_by,
        check_record_persona_outcome,
        check_scope_entities_consent_on_every_attached_project,
        check_scope_entities_persona_and_project,
        check_scope_entities_workspace_consent_exclusion,
        check_personas_for_entities,
    ]
);

analytics_checks!(mock_analytics, MockFactory);
analytics_checks!(neo4j_analytics, Neo4jFactory);
#[cfg(feature = "obrain-backend")]
analytics_checks!(obrain_analytics, ObrainFactory);
