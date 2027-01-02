//! A small code base, as the parser and the sync hand it to a store: a project of four files, another
//! project that has functions of the same names, and what links all this.
//!
//! Every name ends with the same random word: a store shared by several tests holds no other of it.

use chrono::{DateTime, TimeZone, Utc};
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::GraphStore;
use project_orchestrator::parser::FunctionCall;
use uuid::Uuid;

/// What the sync writes of some files, in the order it writes it.
#[derive(Clone, Default)]
pub struct Parsed {
    pub files: Vec<FileNode>,
    pub functions: Vec<FunctionNode>,
    pub structs: Vec<StructNode>,
    pub traits: Vec<TraitNode>,
    pub enums: Vec<EnumNode>,
    pub impls: Vec<ImplNode>,
    pub imports: Vec<ImportNode>,
    /// `(file, file, path)`
    pub imported_files: Vec<(String, String, String)>,
    /// `(import, name, project)`
    pub imported_symbols: Vec<(String, String, Option<Uuid>)>,
    pub calls: Vec<FunctionCall>,
    /// `(class, file, class it inherits from, project)`
    pub extends: Vec<(String, String, String, String)>,
    /// `(class, file, interface, project)`
    pub implements: Vec<(String, String, String, String)>,
}

impl Parsed {
    /// As `stage_parsed_files_batch` of the runner: the files without their hash, everything else, then
    /// the files with it.
    pub async fn sync(&self, store: &dyn GraphStore) -> anyhow::Result<()> {
        let unread = |f: &FileNode| FileNode {
            hash: String::new(),
            ..f.clone()
        };
        let files: Vec<FileNode> = self.files.iter().map(unread).collect();
        store.batch_upsert_files(&files).await?;
        self.symbols(store).await?;
        self.links(store).await?;
        store.batch_upsert_files(&self.files).await
    }

    pub async fn symbols(&self, store: &dyn GraphStore) -> anyhow::Result<()> {
        store.batch_upsert_functions(&self.functions).await?;
        store.batch_upsert_structs(&self.structs).await?;
        store.batch_upsert_traits(&self.traits).await?;
        store.batch_upsert_enums(&self.enums).await?;
        store.batch_upsert_impls(&self.impls).await?;
        store.batch_upsert_imports(&self.imports).await
    }

    pub async fn links(&self, store: &dyn GraphStore) -> anyhow::Result<()> {
        let project = self.files.first().and_then(|f| f.project_id);
        store
            .batch_create_import_relationships(&self.imported_files)
            .await?;
        store
            .batch_create_imports_symbol_relationships(&self.imported_symbols)
            .await?;
        store
            .batch_create_call_relationships(&self.calls, project)
            .await?;
        store
            .batch_create_extends_relationships(&self.extends)
            .await?;
        store
            .batch_create_implements_relationships(&self.implements)
            .await
    }
}

/// The two projects, and the names of what they hold.
pub struct CodeBase {
    pub project: ProjectNode,
    pub other: ProjectNode,
    /// `src/engine.rs`: a struct, an enum, a trait, their `impl` blocks and four functions.
    pub engine: String,
    /// `src/usage.rs`: imports the engine, calls it.
    pub usage: String,
    /// `src/model.py`: three classes, each one from the last.
    pub model: String,
    /// `README.md`: nothing.
    pub readme: String,
    /// The one file of the other project.
    pub elsewhere: String,
    word: String,
}

fn at(seconds: i64) -> DateTime<Utc> {
    Utc.timestamp_opt(1_700_000_000 + seconds, 0).unwrap()
}

pub fn a_project(name: &str, root: &str) -> ProjectNode {
    ProjectNode {
        id: Uuid::new_v4(),
        name: name.to_string(),
        slug: name.to_string(),
        root_path: root.to_string(),
        description: None,
        created_at: at(0),
        last_synced: None,
        analytics_computed_at: None,
        last_co_change_computed_at: None,
        default_note_energy: None,
        scaffolding_override: None,
        sharing_policy: None,
        profile: Default::default(),
        watch_enabled: false,
    }
}

pub fn a_file(path: &str, language: &str, project: Uuid) -> FileNode {
    FileNode {
        path: path.to_string(),
        language: language.to_string(),
        hash: format!("hash of {path}"),
        last_parsed: at(10),
        project_id: Some(project),
    }
}

pub fn a_function(file: &str, name: &str, lines: (u32, u32)) -> FunctionNode {
    FunctionNode {
        name: name.to_string(),
        visibility: Visibility::Private,
        params: Vec::new(),
        return_type: None,
        generics: Vec::new(),
        is_async: false,
        is_unsafe: false,
        complexity: 1,
        file_path: file.to_string(),
        line_start: lines.0,
        line_end: lines.1,
        docstring: None,
        owner: None,
    }
}

pub fn a_param(name: &str, type_name: &str) -> Parameter {
    Parameter {
        name: name.to_string(),
        type_name: Some(type_name.to_string()),
    }
}

pub fn a_struct(file: &str, name: &str, lines: (u32, u32)) -> StructNode {
    StructNode {
        name: name.to_string(),
        visibility: Visibility::Public,
        generics: Vec::new(),
        file_path: file.to_string(),
        line_start: lines.0,
        line_end: lines.1,
        docstring: None,
        parent_class: None,
        interfaces: Vec::new(),
    }
}

pub fn an_impl(
    file: &str,
    for_type: &str,
    trait_name: Option<String>,
    lines: (u32, u32),
) -> ImplNode {
    ImplNode {
        for_type: for_type.to_string(),
        trait_name,
        generics: Vec::new(),
        where_clause: None,
        file_path: file.to_string(),
        line_start: lines.0,
        line_end: lines.1,
    }
}

pub fn a_call(caller: &FunctionNode, callee: &str, confidence: f64, reason: &str) -> FunctionCall {
    FunctionCall {
        caller_id: id_of(caller),
        callee_name: callee.to_string(),
        line: caller.line_start + 1,
        confidence,
        reason: reason.to_string(),
    }
}

/// What a commit says of a file.
pub fn touched(path: &str, additions: Option<i64>, deletions: Option<i64>) -> FileChangedInfo {
    FileChangedInfo {
        path: path.to_string(),
        additions,
        deletions,
    }
}

/// The identifier of a function, as the parser gives it to its calls.
pub fn id_of(f: &FunctionNode) -> String {
    format!("{}:{}:{}", f.file_path, f.name, f.line_start)
}

impl CodeBase {
    pub fn new() -> Self {
        let word = &Uuid::new_v4().simple().to_string()[..8];
        Self::named(word, [Uuid::new_v4(), Uuid::new_v4()])
    }

    /// The one of this word and of these projects: the same for each process that asks for it.
    pub fn named(word: &str, [one, two]: [Uuid; 2]) -> Self {
        let root = format!("/code-graph/{word}");
        let project = |id, name: String, root: String| ProjectNode {
            id,
            ..a_project(&name, &root)
        };
        Self {
            project: project(one, format!("code-graph-{word}"), format!("{root}/one")),
            other: project(
                two,
                format!("code-graph-other-{word}"),
                format!("{root}/two"),
            ),
            engine: format!("{root}/one/src/engine.rs"),
            usage: format!("{root}/one/src/usage.rs"),
            model: format!("{root}/one/src/model.py"),
            readme: format!("{root}/one/README.md"),
            elsewhere: format!("{root}/two/src/engine.rs"),
            word: word.to_string(),
        }
    }

    /// This name, in this code base.
    pub fn name(&self, name: &str) -> String {
        format!("{name}_{}", self.word)
    }

    /// The trait that no file declares.
    pub fn outer_trait(&self) -> String {
        format!("outer_{}::{}", self.word, self.name("Tunable"))
    }

    pub async fn create(&self, store: &dyn GraphStore) -> anyhow::Result<()> {
        store.create_project(&self.project).await?;
        store.create_project(&self.other).await
    }

    /// The two projects, their files, everything that the sync writes of them.
    pub async fn write(&self, store: &dyn GraphStore) -> anyhow::Result<()> {
        self.create(store).await?;
        self.parsed().sync(store).await?;
        self.parsed_elsewhere().sync(store).await
    }

    /// The `n`-th commit, `n` seconds after the first.
    pub fn a_commit(&self, n: i64) -> CommitNode {
        CommitNode {
            hash: format!("{}{n:032x}", self.word),
            message: format!("commit {n}"),
            author: "code graph".to_string(),
            timestamp: at(n),
        }
    }

    /// A commit for each of these lists of files, numbered from `first`.
    pub async fn commit(
        &self,
        store: &dyn GraphStore,
        first: i64,
        lists: &[&[&String]],
    ) -> anyhow::Result<()> {
        for (n, files) in (first..).zip(lists) {
            let commit = self.a_commit(n);
            store.create_commit(&commit).await?;
            let files: Vec<_> = files.iter().map(|f| touched(f, None, None)).collect();
            store.create_commit_touches(&commit.hash, &files).await?;
        }
        Ok(())
    }

    /// `start`, public and asynchronous, with two parameters: the one that is called.
    pub fn start(&self) -> FunctionNode {
        FunctionNode {
            visibility: Visibility::Public,
            params: vec![a_param("mode", &self.name("Mode")), a_param("fast", "bool")],
            return_type: Some("bool".to_string()),
            is_async: true,
            complexity: 4,
            docstring: Some("Starts the engine.".to_string()),
            ..a_function(&self.engine, &self.name("start"), (62, 70))
        }
    }

    /// `run`, that calls.
    pub fn run(&self) -> FunctionNode {
        a_function(&self.usage, &self.name("run"), (5, 12))
    }

    pub fn report(&self) -> FunctionNode {
        a_function(&self.usage, &self.name("report"), (14, 20))
    }

    pub fn parsed(&self) -> Parsed {
        let project = self.project.id;
        let (engine, usage, model) = (&self.engine, &self.usage, &self.model);
        let (the_engine, pilot) = (self.name("Engine"), self.name("Pilot"));
        let owned = |name: &str, lines, trait_name: Option<String>| FunctionNode {
            owner: Some(SymbolOwner::new(the_engine.clone(), trait_name)),
            ..a_function(engine, &self.name(name), lines)
        };
        let imported = format!("crate::engine::{{{the_engine}, {}}}", self.name("Mode"));
        let an_import = |path: &str, line| ImportNode {
            path: path.to_string(),
            alias: None,
            items: Vec::new(),
            file_path: usage.clone(),
            line,
            occurrence: 0,
        };
        let class = |name: &str, parent: Option<&str>, lines| StructNode {
            parent_class: parent.map(|p| self.name(p)),
            ..a_struct(model, &self.name(name), lines)
        };
        let id = project.to_string();
        let extends = |class: &str, parent: &str| {
            let (class, parent) = (self.name(class), self.name(parent));
            (class, model.clone(), parent, id.clone())
        };
        Parsed {
            files: vec![
                a_file(engine, "rust", project),
                a_file(usage, "rust", project),
                a_file(model, "python", project),
                a_file(&self.readme, "markdown", project),
            ],
            functions: vec![
                owned("build", (22, 25), None),
                owned("tune", (44, 47), Some(pilot.clone())),
                self.start(),
                a_function(engine, &self.name("helper"), (72, 75)),
                self.run(),
                self.report(),
                a_function(usage, &self.name("helper"), (22, 25)),
            ],
            structs: vec![
                StructNode {
                    docstring: Some("An engine.".to_string()),
                    generics: vec!["T".to_string()],
                    ..a_struct(engine, &the_engine, (3, 8))
                },
                class("Base", None, (1, 5)),
                class("Car", Some("Base"), (7, 12)),
                class("SportsCar", Some("Car"), (14, 20)),
            ],
            traits: vec![TraitNode {
                name: pilot.clone(),
                visibility: Visibility::Crate,
                generics: Vec::new(),
                file_path: engine.clone(),
                line_start: 15,
                line_end: 18,
                docstring: None,
                is_external: false,
                source: None,
            }],
            enums: vec![EnumNode {
                name: self.name("Mode"),
                visibility: Visibility::Public,
                variants: vec!["Eco".to_string(), "Sport".to_string()],
                file_path: engine.clone(),
                line_start: 10,
                line_end: 13,
                docstring: None,
            }],
            impls: vec![
                an_impl(engine, &the_engine, None, (20, 40)),
                an_impl(engine, &the_engine, Some(pilot.clone()), (42, 50)),
                an_impl(engine, &the_engine, Some(self.outer_trait()), (52, 60)),
                // In another file than the type.
                an_impl(usage, &self.name("Mode"), None, (30, 40)),
            ],
            imports: vec![an_import(&imported, 1), an_import("serde::Serialize", 2)],
            imported_files: vec![
                (usage.clone(), engine.clone(), "crate::engine".to_string()),
                (model.clone(), engine.clone(), "engine".to_string()),
            ],
            imported_symbols: vec![
                (
                    format!("{usage}:1:{imported}"),
                    the_engine.clone(),
                    Some(project),
                ),
                (
                    format!("{usage}:1:{imported}"),
                    self.name("Mode"),
                    Some(project),
                ),
                (
                    format!("{usage}:2:serde::Serialize"),
                    self.name("Nowhere"),
                    Some(project),
                ),
            ],
            calls: vec![
                a_call(&self.run(), &self.name("start"), 0.9, "import-resolved"),
                a_call(&self.run(), &self.name("helper"), 0.85, "same-file"),
                a_call(&self.run(), "println", 0.5, "fuzzy-global"),
                a_call(&self.run(), &self.name("nowhere"), 0.5, "fuzzy-global"),
                a_call(&self.report(), &self.name("run"), 0.85, "same-file"),
                a_call(&self.start(), &self.name("helper"), 0.85, "same-file"),
            ],
            extends: vec![extends("Car", "Base"), extends("SportsCar", "Car")],
            implements: vec![(self.name("Car"), model.clone(), pilot, id.clone())],
        }
    }

    /// `caller`, in the other project: it calls `start`, which its file declares as well, and `helper`,
    /// which only the first project has.
    pub fn caller(&self) -> FunctionNode {
        a_function(&self.elsewhere, &self.name("caller"), (7, 12))
    }

    pub fn parsed_elsewhere(&self) -> Parsed {
        Parsed {
            files: vec![a_file(&self.elsewhere, "rust", self.other.id)],
            functions: vec![
                a_function(&self.elsewhere, &self.name("start"), (1, 5)),
                self.caller(),
            ],
            calls: vec![
                a_call(&self.caller(), &self.name("start"), 0.85, "same-file"),
                a_call(&self.caller(), &self.name("helper"), 0.3, "fuzzy-global"),
            ],
            ..Parsed::default()
        }
    }
}
