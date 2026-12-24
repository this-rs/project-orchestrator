//! The search of a base that has none: `ObrainSearchStore::rebatir` writes, from what the base holds, the
//! documents that the application writes. A base copied from Neo4j has none, Meilisearch held them.
#![cfg(feature = "obrain-backend")]

mod common;

use std::path::Path;
use std::sync::Arc;

use common::code_graph::CodeBase;
use common::on_obrain::{again, application, hurt, node_of, open, refused};
use obrain_common::types::Value;
use project_orchestrator::meilisearch::indexes::{CodeDocument, DecisionDocument, NoteDocument};
use project_orchestrator::meilisearch::SearchStore;
use project_orchestrator::neo4j::models::ProjectNode;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::notes::{Note, NoteManager, NoteType};
use project_orchestrator::obrain::{Interruption, ObrainGraphStore, Rebatis};
use project_orchestrator::plan::PlanManager;
use serde_json::{from_value, json};
use uuid::Uuid;

/// A file in each language, with something said of what it holds.
const SOURCES: &[(&str, &str)] = &[
    (
        "lib.rs",
        r#"use std::fmt::Debug;
use crate::usage::{stop, drive};

/// A thing that turns.
pub struct Engine;

/// Who leads it.
pub trait Pilot {
    fn tune(&self);
}

/// How it goes.
pub enum Pace {
    Slow,
}

impl Engine {
    /// Wakes it up.
    pub async fn start(&self, at: u8, quick: bool) -> Option<bool> {
        None
    }
}

impl Pilot for Engine {
    fn tune(&self) {}
}
"#,
    ),
    (
        "drive.py",
        r#"import sys, os
from engine import start, stop

class Driver:
    """Holds the wheel."""

    def turn(self, angle):
        """To the left."""
        def deeper():
            pass
        return angle
"#,
    ),
    (
        "panel.ts",
        r#"import { start } from './engine';

/** What is shown. */
export interface Panel {
  title: string;
}

export class Dial implements Panel {
  title = 'speed';
  read(unit: string): number {
    return 0;
  }
}

export enum Unit { Kmh, Mph }
export const light = (on: boolean) => on;
"#,
    ),
    (
        "horn.js",
        "import x from './x';\n\n/** Honks. */\nfunction honk(times) { return times; }\n\nclass Horn {}\n",
    ),
    (
        "pump.c",
        r#"#include <stdio.h>
#define LIMIT 3

struct pump { int flow; };
typedef struct { int x; } level_t;
enum state { ON, OFF };

int push(struct pump *p, int n) {
    return n;
}
"#,
    ),
    (
        "valve.cpp",
        r#"#include <vector>

namespace engine {
class Valve {
 public:
  void open(int angle) {}
};
enum class Side { Left, Right };
template <typename T>
T most(T a, T b) { return a; }
}
"#,
    ),
    (
        "gear.go",
        r#"package gear

import (
	"fmt"
	"os"
)

// Box holds the gears.
type Box struct{ n int }

type Shifter interface{ Shift() }

func (b *Box) Shift() { fmt.Println(b.n, os.Args) }
"#,
    ),
    (
        "Brake.java",
        r#"import java.util.List;

public class Brake {
    /** Stops. */
    public void press(int force) {}
    enum Kind { DISC, DRUM }
}

interface Pedal { void press(int force); }
"#,
    ),
    (
        "seat.rb",
        "require 'json'\n\nmodule Cabin\n  # Holds one person.\n  class Seat\n    def recline(angle)\n    end\n  end\nend\n",
    ),
    (
        "door.php",
        "<?php\nuse App\\Lock;\n\ninterface Opens {}\n\nclass Door implements Opens {\n  public function open(int $n): bool { return true; }\n}\n\nfunction slam() {}\n",
    ),
    (
        "Mirror.kt",
        "import kotlin.math.abs\n\ninterface Shows\n\nclass Mirror : Shows {\n  fun turn(angle: Int): Int = angle\n}\n\nobject Glass\n\nenum class Side { LEFT, RIGHT }\n",
    ),
    (
        "Belt.swift",
        "import Foundation\n\nprotocol Holds {}\n\nstruct Belt: Holds {\n  func pull(length: Int) -> Int { return length }\n}\n\nenum Tension { case low, high }\n",
    ),
    (
        "Trunk.cs",
        "using System;\n\nnamespace Car {\n  public interface IOpens {}\n  public class Trunk : IOpens {\n    public void Load(int weight) {}\n  }\n  public enum Size { Small, Large }\n}\n",
    ),
    (
        "Axle.scala",
        "import scala.math.abs\n\ntrait Turns\n\nclass Axle extends Turns {\n  def turn(angle: Int): Int = angle\n}\n\nobject Shaft\n",
    ),
    (
        "spark.zig",
        "const std = @import(\"std\");\n\npub const Plug = struct { gap: u8 };\n\npub fn fire(gap: u8) u8 {\n    return gap;\n}\n",
    ),
    (
        "lamp.dart",
        "import 'dart:io';\n\nclass Lamp {\n  void shine(int power) {}\n}\n\nenum Beam { low, high }\n",
    ),
    (
        "Dash.svelte",
        "<script lang=\"ts\">\n  import { start } from './engine';\n  function refresh(rate: number): void {}\n</script>\n\n<button on:click={() => refresh(1)}>go</button>\n",
    ),
    ("start.sh", "#!/bin/bash\nsource ./env.sh\n\nstart_all() {\n  echo go\n}\n"),
];

/// Everything that is searched, by identifier.
#[derive(Debug, PartialEq)]
struct Searched(Vec<serde_json::Value>);

impl Searched {
    async fn of(search: &dyn SearchStore) -> Self {
        let code: Vec<CodeDocument> = search.search_code("*", 100, None).await.unwrap();
        let decisions: Vec<DecisionDocument> = search.search_decisions("*", 100).await.unwrap();
        let mut notes: Vec<NoteDocument> = search.search_notes("*", 100).await.unwrap();
        let archived =
            search.search_notes_with_filters("*", 100, None, None, Some("archived"), None);
        notes.extend(archived.await.unwrap());
        let code = code.iter().map(|d| json!(d));
        let decisions = decisions.iter().map(|d| json!(d));
        Self(
            code.chain(decisions)
                .chain(notes.iter().map(|d| json!(d)))
                .collect(),
        )
    }
}

/// One document at a time: the first that differs is the one that is shown.
fn assert_same(found: &Searched, expected: &Searched, when: &str) {
    for (found, expected) in found.0.iter().zip(&expected.0) {
        assert_eq!(found, expected, "{when}");
    }
    assert_eq!(found.0.len(), expected.0.len(), "{when}");
}

/// A base where the application has written: a directory synced, notes, decisions.
struct Written {
    store: Arc<ObrainGraphStore>,
    project: ProjectNode,
    note: Uuid,
    _sources: tempfile::TempDir,
}

async fn written(path: &Path) -> Written {
    let sources = tempfile::tempdir().unwrap();
    let root = std::fs::canonicalize(sources.path()).unwrap();
    for (name, text) in SOURCES {
        std::fs::write(root.join(name), text).unwrap();
    }
    let store = Arc::new(open(path).await);
    let mut project = CodeBase::new().project;
    project.root_path = root.to_string_lossy().into_owned();
    store.create_project(&project).await.unwrap();
    let here = Some(project.id);
    let app = application(store.clone(), Arc::new(store.recherche())).await;
    let synced = app.sync_directory_for_project_with_options(
        &root,
        here,
        Some(project.slug.as_str()),
        false,
    );
    assert_eq!(synced.await.unwrap().files_synced, SOURCES.len());

    let search = Arc::new(store.recherche());
    let notes = NoteManager::new(store.clone(), search.clone());
    let of_file = json!([{"entity_type": "file", "entity_id": root.join("lib.rs")}]);
    let mut ids = Vec::new();
    for note in [
        json!({"project_id": here, "note_type": "gotcha", "content": "the engine floods", "importance":
               "high", "tags": ["engine"], "anchors": of_file, "scope": {"type": "file", "path": "lib.rs"}}),
        json!({"note_type": "tip", "content": "of no project"}),
        json!({"project_id": here, "note_type": "context", "content": "of another time"}),
    ] {
        let note = notes
            .create_note(from_value(note).unwrap(), "someone")
            .await;
        ids.push(note.unwrap().id);
    }
    // The first is written again once it is anchored; the last is put away.
    for (id, change) in [
        (ids[0], json!({"tags": ["engine", "cold"]})),
        (ids[2], json!({"status": "archived"})),
    ] {
        notes
            .update_note(id, from_value(change).unwrap())
            .await
            .unwrap();
    }

    let plans = PlanManager::new(store.clone(), search);
    let plan = json!({"title": "a plan", "description": "", "project_id": here});
    let (plan, _) = plans
        .create_plan(from_value(plan).unwrap(), "someone")
        .await
        .unwrap();
    let task = json!({"title": "a task", "description": ""});
    let (task, _) = plans
        .add_task(plan.id, from_value(task).unwrap())
        .await
        .unwrap();
    let decision = |what: &str, project: Option<Uuid>| json!({"description": what, "rationale": "because", "project_id": project});
    let of_task = from_value(decision("of the task", None)).unwrap();
    let _ = plans
        .add_decision(task.id, of_task, "someone")
        .await
        .unwrap();
    for free in [
        decision("of the project", here),
        decision("of nobody", None),
    ] {
        let free = from_value(free).unwrap();
        let _ = plans.add_decision_global(free, "someone").await.unwrap();
    }
    Written {
        store,
        project,
        note: ids[0],
        _sources: sources,
    }
}

async fn forget(w: &Written) {
    let search = w.store.recherche();
    search.delete_all_code().await.unwrap();
    for d in search.search_decisions("*", 100).await.unwrap() {
        search.delete_decision(&d.id).await.unwrap();
    }
    for status in ["active", "needs_review", "archived"] {
        let notes = search.search_notes_with_filters("*", 100, None, None, Some(status), None);
        for n in notes.await.unwrap() {
            search.delete_note(&n.id).await.unwrap();
        }
    }
    assert_eq!(Searched::of(&search).await, Searched(vec![]));
}

const ALL: Rebatis = Rebatis {
    notes: 3,
    decisions: 3,
    fichiers: SOURCES.len(),
};

/// The documents are those of the application, whatever the language of the file; they stay, and what is
/// already there is not written again.
#[tokio::test]
async fn what_is_searched_is_built_again_from_the_base() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let mut w = written(&path).await;
    let before = Searched::of(&w.store.recherche()).await;
    assert_eq!(before.0.len(), SOURCES.len() + 6);
    assert_eq!(
        w.store.recherche().rebatir().await.unwrap(),
        Rebatis::default(),
        "nothing is missing"
    );

    forget(&w).await;
    assert_eq!(w.store.recherche().rebatir().await.unwrap(), ALL);
    assert_same(
        &Searched::of(&w.store.recherche()).await,
        &before,
        "rebuilt",
    );
    w.store = Arc::new(again(&w.store, &path).await);
    let search = w.store.recherche();
    assert_same(&Searched::of(&search).await, &before, "after a restart");
    assert_eq!(search.rebatir().await.unwrap(), Rebatis::default());

    // Found by what they say, in their project.
    let slug = Some(w.project.slug.as_str());
    let found = search
        .search_code_in_project("wakes", 5, None, slug)
        .await
        .unwrap();
    assert!(
        found.len() == 1 && found[0].path.ends_with("lib.rs"),
        "{found:?}"
    );
    let found = search.search_notes_with_filters("floods", 5, slug, None, None, None);
    assert_eq!(found.await.unwrap()[0].id, w.note.to_string());

    // A note that changed since: its document alone is written.
    let changed = w.store.update_note(
        w.note,
        Some("the engine is dry".into()),
        None,
        None,
        None,
        None,
    );
    changed.await.unwrap();
    let rebuilt = search.rebatir().await.unwrap();
    assert_eq!(
        rebuilt,
        Rebatis {
            notes: 1,
            ..Rebatis::default()
        }
    );
    assert!(search.search_notes("floods", 5).await.unwrap().is_empty());
}

/// Stopped before each of its writes in turn, it leaves the documents of a kind all there or not at all,
/// and the next one writes the rest.
#[tokio::test]
async fn a_rebuild_that_stops_is_taken_up_by_the_next_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let mut w = written(&path).await;
    let before = Searched::of(&w.store.recherche()).await;
    let mut left = Vec::new();
    for write in 1.. {
        forget(&w).await;
        w.store
            .interrompre_au_prochain(Interruption::AvantEcriture(write));
        if w.store.recherche().rebatir().await.is_ok() {
            break;
        }
        w.store = Arc::new(again(&w.store, &path).await);
        left.push(Searched::of(&w.store.recherche()).await.0.len());
        w.store.recherche().rebatir().await.unwrap();
        assert_same(
            &Searched::of(&w.store.recherche()).await,
            &before,
            &format!("write {write}"),
        );
    }
    left.dedup();
    assert_eq!(
        left,
        [0, 3, 6],
        "the notes, then the decisions, then the files"
    );
}

/// What cannot be read is told, not left out of the search.
#[tokio::test]
async fn a_symbol_that_does_not_read_stops_the_rebuild_by_its_name() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let w = written(&path).await;
    forget(&w).await;
    let store = again(&w.store, &path).await;
    let store = hurt(store, &path, |db| {
        let start = node_of(db, "Function", "name", "start");
        db.set_node_property(start, "params", Value::from("not json"));
    })
    .await;
    refused(store.recherche().rebatir().await, "params");
}

/// The variables of Terraform are in its document alone: the rebuilt one does not name them, and the next
/// sync reads the file again though nothing changed in it.
#[tokio::test]
async fn what_the_graph_does_not_keep_comes_back_with_the_next_sync() {
    let sources = tempfile::tempdir().unwrap();
    let root = std::fs::canonicalize(sources.path()).unwrap();
    let main = "resource \"aws_instance\" \"engine\" {\n  ami = \"x\"\n}\n\nvariable \"size\" {}\n";
    for (name, text) in [("main.tf", main), SOURCES[0]] {
        std::fs::write(root.join(name), text).unwrap();
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let mut store = Arc::new(open(&path).await);
    let mut project = CodeBase::new().project;
    project.root_path = root.to_string_lossy().into_owned();
    store.create_project(&project).await.unwrap();
    let sync = async |store: &Arc<ObrainGraphStore>| {
        let app = application(store.clone(), Arc::new(store.recherche())).await;
        let slug = Some(project.slug.as_str());
        let done =
            app.sync_directory_for_project_with_options(&root, Some(project.id), slug, false);
        done.await.unwrap().files_synced
    };
    let named = async |store: &ObrainGraphStore| {
        let search = store.recherche();
        let found = search.search_code("size", 5, None).await.unwrap();
        found
            .into_iter()
            .flat_map(|d| d.symbols)
            .collect::<Vec<_>>()
    };
    const NAMES: [&str; 2] = ["aws_instance.engine", "var.size"];
    assert_eq!((sync(&store).await, sync(&store).await), (2, 0));
    assert_eq!(named(&store).await, NAMES);

    store.recherche().delete_all_code().await.unwrap();
    assert_eq!(store.recherche().rebatir().await.unwrap().fichiers, 2);
    assert!(named(&store).await.is_empty());
    assert_eq!((sync(&store).await, sync(&store).await), (1, 0), "alone");
    assert_eq!(named(&store).await, NAMES);

    // Stopped before any of its writes, then taken up.
    for write in 1.. {
        store.recherche().delete_all_code().await.unwrap();
        store.interrompre_au_prochain(Interruption::AvantEcriture(write));
        if store.recherche().rebatir().await.is_ok() {
            assert!(write > 3, "{write}");
            break;
        }
        store = Arc::new(again(&store, &path).await);
        store.recherche().rebatir().await.unwrap();
        sync(&store).await;
        assert_eq!(named(&store).await, NAMES, "write {write}");
    }
}

/// More notes than are written at a time.
#[tokio::test]
async fn every_note_of_a_large_base_is_searched() {
    let store = ObrainGraphStore::open_temporary().unwrap();
    for n in 0..501 {
        let content = format!("note {n}");
        let note = Note::new(None, NoteType::Tip, content, "someone".to_string());
        store.create_note(&note).await.unwrap();
    }
    let search = store.recherche();
    assert_eq!(search.rebatir().await.unwrap().notes, 501);
    assert_eq!(search.get_notes_stats().await.unwrap().total_documents, 501);
}
