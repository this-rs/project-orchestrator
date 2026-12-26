//! What the files of the engine refuse, on obrain (`src/obrain/refus_muets.rs`): the engine says it in its
//! log alone, and keeps the value in memory. No write that misses a value is acknowledged, whoever makes it,
//! and the next opening finds it whole or not at all.
#![cfg(feature = "obrain-backend")]
mod common;

use chrono::{DateTime, TimeZone, Utc};
use common::on_obrain::{again, open, refused};
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::notes::{Note, NoteStatus, NoteType};
use project_orchestrator::obrain::{Durabilite, Interruption, ObrainGraphStore};
use serde::Serialize;
use serde_json::{from_value, json, to_value, Value};
use uuid::Uuid;

#[derive(Clone, Copy, Debug)]
enum Act {
    Project,
    Rename,
    Plan,
    Task,
    Step,
    Note,
    Commit,
    Release,
    Workspace,
    User,
    /// Words and a yes or no, on a link.
    Dependency,
    /// Numbers, on a link.
    Synapses,
    /// Links made with all that they say.
    Archive,
    Day,
    WorksOn,
}

const ACTS: [Act; 15] = [
    Act::Project,
    Act::Rename,
    Act::Plan,
    Act::Task,
    Act::Step,
    Act::Note,
    Act::Commit,
    Act::Release,
    Act::Workspace,
    Act::User,
    Act::Dependency,
    Act::Synapses,
    Act::Archive,
    Act::Day,
    Act::WorksOn,
];

const SOMEONE: &str = "someone";
const DAY: &str = "2026-12-23";

struct World {
    /// There before each act.
    home: ProjectNode,
    parent: PlanNode,
    whole: TaskNode,
    atelier: WorkspaceNode,
    parts: [ComponentNode; 2],
    notes: [Note; 2],
    /// Linked, the second one obsolete.
    past: [Note; 2],
    project: ProjectNode,
    plan: PlanNode,
    task: TaskNode,
    step: StepNode,
    note: Note,
    commit: CommitNode,
    release: ReleaseNode,
    workspace: WorkspaceNode,
    user: UserNode,
}

fn at(seconds: i64) -> DateTime<Utc> {
    Utc.timestamp_opt(1_700_000_000 + seconds, 0).unwrap()
}

fn a_project(name: &str) -> ProjectNode {
    let project = json!({"id": Uuid::new_v4(), "name": name, "slug": name, "root_path": "",
        "description": "what it is", "created_at": at(0)});
    from_value(project).unwrap()
}

fn a_plan(project: Uuid, title: &str) -> PlanNode {
    let plan = json!({"id": Uuid::new_v4(), "title": title, "description": "what it does", "priority": 3,
        "status": "draft", "created_at": at(1), "created_by": "someone", "project_id": project});
    from_value(plan).unwrap()
}

fn a_workspace(name: &str) -> WorkspaceNode {
    let workspace = json!({"id": Uuid::new_v4(), "name": name, "slug": name, "created_at": at(3),
        "metadata": {"of": "two"}});
    from_value(workspace).unwrap()
}

fn a_part(workspace: Uuid, name: &str) -> ComponentNode {
    let part = json!({"id": Uuid::new_v4(), "workspace_id": workspace, "name": name, "created_at": at(3),
        "component_type": "service", "description": null, "runtime": null});
    from_value(part).unwrap()
}

fn a_note(project: Uuid, says: &str) -> Note {
    Note::new(
        Some(project),
        NoteType::Tip,
        says.to_string(),
        "someone".to_string(),
    )
}

fn a_task(title: &str) -> TaskNode {
    let mut task = TaskNode::new("what is to be done".to_string());
    (task.title, task.tags) = (Some(title.to_string()), vec!["one".into(), "two".into()]);
    task
}

impl World {
    fn new() -> Self {
        let home = a_project("home");
        let id = home.id;
        let release = json!({"id": Uuid::new_v4(), "version": "1.0", "title": "the first", "status": "planned",
            "created_at": at(2), "project_id": id});
        let atelier = a_workspace("atelier");
        let user = json!({"id": Uuid::new_v4(), "email": "a@example.com", "name": "A", "auth_provider": "oidc",
            "external_id": "a", "created_at": at(4), "last_login_at": at(4)});
        Self {
            parent: a_plan(id, "parent"),
            whole: a_task("whole"),
            parts: ["server", "base"].map(|name| a_part(atelier.id, name)),
            notes: ["one", "two"].map(|says| a_note(id, says)),
            past: ["still true", "true once"].map(|says| a_note(id, says)),
            atelier,
            project: a_project("other"),
            plan: a_plan(id, "plan"),
            task: a_task("task"),
            step: StepNode::new(1, "the first".to_string(), Some("it works".to_string())),
            note: a_note(id, "what it says"),
            commit: CommitNode {
                hash: "abc".to_string(),
                message: "what changed".to_string(),
                author: "someone".to_string(),
                timestamp: at(5),
            },
            release: from_value(release).unwrap(),
            workspace: a_workspace("shared"),
            user: from_value(user).unwrap(),
            home,
        }
    }

    async fn write(&self, s: &ObrainGraphStore) {
        s.create_project(&self.home).await.unwrap();
        s.create_plan(&self.parent).await.unwrap();
        s.create_task(self.parent.id, &self.whole).await.unwrap();
        s.create_workspace(&self.atelier).await.unwrap();
        for part in &self.parts {
            s.create_component(part).await.unwrap();
        }
        for note in self.notes.iter().chain(&self.past) {
            s.create_note(note).await.unwrap();
        }
        let [still, once] = self.past.each_ref().map(|note| note.id);
        s.create_synapses(still, &[(once, 0.4)]).await.unwrap();
        let obsolete = Some(NoteStatus::Obsolete);
        let changed = s.update_note(once, None, None, obsolete, None, None).await;
        assert!(changed.unwrap().is_some());
        s.create_or_get_user_profile(SOMEONE).await.unwrap();
    }
}

impl Act {
    async fn run(self, s: &ObrainGraphStore, w: &World) -> anyhow::Result<()> {
        match self {
            Self::Project => s.create_project(&w.project).await,
            Self::Rename => {
                let (name, said) = (
                    Some("renamed".to_string()),
                    Some(Some("otherwise".to_string())),
                );
                s.update_project(w.home.id, name, said, None, None).await
            }
            Self::Plan => s.create_plan(&w.plan).await,
            Self::Task => s.create_task(w.parent.id, &w.task).await,
            Self::Step => s.create_step(w.whole.id, &w.step).await,
            Self::Note => s.create_note(&w.note).await,
            Self::Commit => s.create_commit(&w.commit).await,
            Self::Release => s.create_release(&w.release).await,
            Self::Workspace => s.create_workspace(&w.workspace).await,
            Self::User => s.upsert_user(&w.user).await.map(|_| ()),
            Self::Dependency => {
                let [server, base] = w.parts.each_ref().map(|part| part.id);
                let protocol = Some("embedded".to_string());
                s.add_component_dependency(server, base, protocol, true)
                    .await
            }
            Self::Synapses => {
                let [one, two] = w.notes.each_ref().map(|note| note.id);
                s.create_synapses(one, &[(two, 0.75)]).await.map(|_| ())
            }
            Self::Archive => s.archive_inactive_synapses(None).await.map(|_| ()),
            Self::Day => s.set_day_plan(w.user.id, DAY, &[w.whole.id]).await,
            Self::WorksOn => s.upsert_works_on(SOMEONE, w.home.id).await,
        }
    }

    /// What it writes, as it is read; `null` when it is not there.
    async fn seen(self, s: &ObrainGraphStore, w: &World) -> Value {
        fn told<T: Serialize>(read: anyhow::Result<T>) -> Value {
            to_value(read.unwrap()).unwrap()
        }
        match self {
            Self::Project => told(s.get_project(w.project.id).await),
            Self::Rename => told(s.get_project(w.home.id).await),
            Self::Plan => told(s.get_plan(w.plan.id).await),
            Self::Task => told(s.get_task(w.task.id).await),
            Self::Step => told(
                s.get_task_steps(w.whole.id)
                    .await
                    .map(|steps| steps.first().cloned()),
            ),
            Self::Note => told(s.get_note(w.note.id).await),
            Self::Commit => told(s.get_commit(&w.commit.hash).await),
            Self::Release => told(s.get_release(w.release.id).await),
            Self::Workspace => told(s.get_workspace(w.workspace.id).await),
            Self::User => told(s.get_user_by_id(w.user.id).await),
            Self::Dependency => told(s.get_workspace_topology(w.atelier.id).await.map(|parts| {
                parts
                    .into_iter()
                    .flat_map(|(_, _, on)| on)
                    .collect::<Vec<_>>()
            })),
            Self::Synapses => told(s.get_synapses(w.notes[0].id).await),
            Self::Archive => told(s.count_inactive_synapses(None).await),
            Self::Day => told(s.get_day_plan(w.user.id, DAY).await),
            // Without when, which each run says anew.
            Self::WorksOn => told(s.get_works_on(SOMEONE).await.map(|works| {
                works
                    .into_iter()
                    .map(|work| (work.project_id, work.frequency))
                    .collect::<Vec<_>>()
            })),
        }
    }
}

#[tokio::test]
async fn a_value_that_the_engine_refuses_is_never_acknowledged() {
    let world = World::new();
    for act in ACTS {
        let dir = tempfile::tempdir().unwrap();
        let store = open(&dir.path().join("whole")).await;
        world.write(&store).await;
        let before = act.seen(&store, &world).await;
        act.run(&store, &world).await.unwrap();
        let whole = act.seen(&store, &world).await;
        assert_ne!(before, whole, "{act:?}");

        for n in 1.. {
            let path = dir.path().join(n.to_string());
            let store = open(&path).await;
            world.write(&store).await;
            store.interrompre_au_prochain(Interruption::ValeurRefusee(n));
            let answer = act.run(&store, &world).await;
            let all_taken = answer.is_ok();
            if !all_taken {
                refused(answer, "ses fichiers l'ont refusé");
                refused(store.get_project(world.home.id).await, "indéterminé");
            }

            let store = again(&store, &path).await;
            let unread = &store.rapport_d_ouverture().en_quarantaine;
            assert!(unread.is_empty(), "{act:?} {n}: {unread:?}");
            let left = act.seen(&store, &world).await;
            if all_taken {
                assert_eq!(left, whole, "{act:?}, whose value {n} was refused");
                assert!(n > 2, "{act:?}");
                break;
            }
            // A name and a description are two writes of the same act; so are a link and what it says, and
            // the two ways of a synapse.
            let partly = matches!(act, Act::Rename | Act::Dependency | Act::Archive);
            assert!(
                left == before || left == whole || partly,
                "{act:?} {n}: {left}"
            );
            if left != whole {
                act.run(&store, &world).await.unwrap();
                assert_eq!(act.seen(&store, &world).await, whole, "{act:?} {n}");
            }
        }
    }
}

/// A disk without room refuses what is written, and nothing else. No write starts on it, so none is lost, and PO needs no
/// restart to write again.
#[tokio::test]
async fn a_full_disk_refuses_a_write_and_nothing_else() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let store = open(&path).await;
    let project = a_project("kept");
    store.create_project(&project).await.unwrap();
    let written = store.get_project(project.id).await.unwrap();
    assert_eq!(store.refuses_writes(), None);

    store.garder_libre(u64::MAX);
    let refused = store
        .delete_project(project.id, &project.name)
        .await
        .unwrap_err();
    let why = refused.downcast_ref::<Unavailable>();
    assert!(
        matches!(why, Some(Unavailable::NoRoom { .. })),
        "{refused:#}"
    );
    assert_eq!(store.refuses_writes().as_ref(), why);
    assert!(store.health_check().await.unwrap(), "it is still read");
    let read = store.get_project(project.id).await.unwrap();
    assert_eq!(to_value(read).unwrap(), to_value(&written).unwrap());

    store.garder_libre(0);
    store
        .delete_project(project.id, &project.name)
        .await
        .unwrap();
    let store = again(&store, &path).await;
    assert!(store.get_project(project.id).await.unwrap().is_none());
}

/// A base that could not keep a write says so to whoever asks it anything, and says what to do.
#[tokio::test]
async fn a_base_that_lost_a_write_says_that_it_has_stopped() {
    let store = ObrainGraphStore::open_temporary_avec(Durabilite::EchoueAPourTest).unwrap();
    let project = a_project("lost");
    let lost = store.create_project(&project).await.unwrap_err();
    let after = store.get_project(project.id).await.unwrap_err();
    for error in [lost, after] {
        assert_eq!(
            error.downcast_ref(),
            Some(&Unavailable::Stopped),
            "{error:#}"
        );
    }
    assert_eq!(store.refuses_writes(), Some(Unavailable::Stopped));
}
