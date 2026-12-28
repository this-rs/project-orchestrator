//! The skills of a project, on any backend: written, changed, told by project and by note, ranked for a
//! question, taken away when nothing holds them any more.
//!
//! A store shared by several tests holds the skills that every project sees: a list is read for those of
//! the check.

use std::collections::HashMap;

use chrono::{DateTime, Duration, TimeZone, Utc};
use project_orchestrator::identity::InstanceIdentity;
use project_orchestrator::neo4j::models::{ProjectNode, TaskNode};
use project_orchestrator::neo4j::{AgentExecutionNode, GraphStore};
use project_orchestrator::notes::{Note, NoteType};
use project_orchestrator::protocol::{Protocol, ProtocolState, ProtocolTransition, StateType};
use project_orchestrator::runner::{RunnerState, TriggerSource};
use project_orchestrator::skills::{
    export_skill, import_skill, ConflictStrategy, SkillNode, SkillStatus, SkillTrigger,
    SkillsWanted,
};
use serde_json::json;
use uuid::Uuid;

use super::documents::a_published_skill;
use super::triggers::a_plan;
use super::whole;

fn at(seconds: i64) -> DateTime<Utc> {
    Utc.timestamp_opt(1_700_000_000 + seconds, 0).unwrap()
}

fn json_of<T: serde::Serialize>(it: &T) -> serde_json::Value {
    serde_json::to_value(it).unwrap()
}

async fn two_projects(store: &dyn GraphStore) -> [ProjectNode; 2] {
    let projects = [(); 2].map(|_| {
        let id = Uuid::new_v4();
        serde_json::from_value::<ProjectNode>(json!({
            "id": id, "name": format!("skills {id}"), "slug": format!("skills-{id}"),
            "root_path": "", "created_at": at(0),
        }))
        .unwrap()
    });
    for project in &projects {
        store.create_project(project).await.unwrap();
    }
    projects
}

async fn gone(store: &dyn GraphStore, projects: &[ProjectNode]) {
    for project in projects {
        let deleted = store.delete_project(project.id, &project.name);
        deleted.await.unwrap();
    }
}

fn a_skill(project: Option<Uuid>, name: &str, energy: f64, status: SkillStatus) -> SkillNode {
    SkillNode {
        energy,
        status,
        created_at: at(0),
        updated_at: at(0),
        ..SkillNode::new(project, name)
    }
}

/// A skill reads as it was last written, without the triggers that are not to be trusted. It changes
/// project, or goes to every project.
pub async fn check_a_skill_is_kept_as_written(store: &dyn GraphStore) {
    let projects = two_projects(store).await;
    let [mine, theirs] = [projects[0].id, projects[1].id];
    let sure = SkillTrigger::regex("obr.*n", 0.6);
    let doubtful = SkillTrigger {
        quality_score: Some(0.1),
        ..SkillTrigger::file_glob("src/**", 0.6)
    };
    let reads = |wanted: SkillNode| async move {
        let read = store.get_skill(wanted.id).await.unwrap().unwrap();
        assert_eq!(json_of(&read), json_of(&wanted));
    };
    let bare = a_skill(Some(mine), "bare", 0.0, SkillStatus::Emerging);
    let full = SkillNode {
        name: "full".to_string(),
        description: "« why »".to_string(),
        status: SkillStatus::Imported,
        trigger_patterns: vec![doubtful.clone(), sure.clone()],
        context_template: Some("## {{notes}}".to_string()),
        // A whole number is still a measure.
        energy: 1.0,
        cohesion: 0.5,
        coverage: 7,
        note_count: 3,
        decision_count: 2,
        activation_count: 9,
        hit_rate: 0.25,
        last_activated: Some(at(5)),
        version: 4,
        fingerprint: Some("abc".to_string()),
        imported_at: Some(at(1)),
        is_validated: true,
        tags: vec!["é".to_string(), "b \"c\"".to_string()],
        updated_at: at(6),
        ..bare.clone()
    };
    let kept = SkillNode {
        trigger_patterns: vec![sure],
        ..full.clone()
    };
    store.create_skill(&bare).await.unwrap();
    reads(bare.clone()).await;
    for (told, read) in [(&full, &kept), (&bare, &bare), (&full, &kept)] {
        store.update_skill(told).await.unwrap();
        reads(read.clone()).await;
    }
    let nobody = a_skill(Some(mine), "nobody", 0.0, SkillStatus::Active);
    assert!(store.update_skill(&nobody).await.is_err());
    let nowhere = a_skill(Some(Uuid::new_v4()), "nowhere", 0.0, SkillStatus::Active);
    assert!(store.create_skill(&nowhere).await.is_err());
    assert!(store.get_skill(nowhere.id).await.unwrap().is_none());

    // Used, it says when and how many times.
    let begun = Utc::now() - Duration::minutes(1);
    store.increment_skill_activation(full.id).await.unwrap();
    store.increment_skill_activation(nobody.id).await.unwrap();
    let mut used = store.get_skill(full.id).await.unwrap().unwrap();
    assert!(used.last_activated.unwrap() > begun && used.updated_at > begun);
    (used.last_activated, used.updated_at) = (kept.last_activated, kept.updated_at);
    let wanted = SkillNode {
        activation_count: 10,
        ..kept.clone()
    };
    assert_eq!(json_of(&used), json_of(&wanted));

    for project in [Some(theirs), None, Some(mine)] {
        store.rescope_skill(full.id, project).await.unwrap();
        let read = store.get_skill(full.id).await.unwrap().unwrap();
        assert_eq!(read.project_id, project);
        for of in [mine, theirs] {
            let told = store.get_skills_for_project(of).await.unwrap();
            assert_eq!(told.len(), usize::from(project == Some(of)));
        }
    }
    store.rescope_skill(nobody.id, None).await.unwrap();
    assert!(store.get_skill(nobody.id).await.unwrap().is_none());
    assert!(store.delete_skill(full.id).await.unwrap());
    assert!(!store.delete_skill(full.id).await.unwrap());
    gone(store, &projects).await;
}

/// The skills of a project, the most alive first: with those of every project in a list, alone when the
/// project is asked for its own. Those of a note are told the same way.
pub async fn check_the_skills_of_a_project(store: &dyn GraphStore) {
    use SkillStatus::*;
    let projects = two_projects(store).await;
    let mine = Some(projects[0].id);
    let skills = [
        a_skill(mine, "b", 0.5, Active),
        a_skill(mine, "a", 0.5, Active),
        a_skill(mine, "low", 0.1, Emerging),
        a_skill(mine, "dead", 0.9, Archived),
        a_skill(None, "everyone's", 0.3, Active),
        a_skill(Some(projects[1].id), "theirs", 0.8, Active),
    ];
    let note = Note::new(mine, NoteType::Tip, "held".to_string(), "test".to_string());
    store.create_note(&note).await.unwrap();
    for skill in &skills {
        store.create_skill(skill).await.unwrap();
    }
    for held in [0, 2, 3] {
        let added = store.add_skill_member(skills[held].id, "note", note.id);
        added.await.unwrap();
    }
    let names = |told: Vec<SkillNode>| -> Vec<String> {
        let mine = |s: &SkillNode| skills.iter().any(|k| k.id == s.id);
        let told = told.into_iter().filter(mine);
        told.map(|s| s.name).collect()
    };
    let list = |project, status| async move {
        names(whole(|| store.list_skills(project, status, 100_000, 0)).await)
    };
    let everything = ["dead", "a", "b", "everyone's", "low"];
    assert_eq!(list(mine, None).await, everything);
    assert_eq!(list(mine, Some(Active)).await, ["a", "b", "everyone's"]);
    assert_eq!(list(None, None).await, ["everyone's"]);
    // Those of several projects, by status first when asked, and by what they say.
    let both = [projects[0].id, projects[1].id];
    let among = |status, words, by_status| {
        let projects = &both;
        async move {
            let wanted = SkillsWanted {
                projects,
                status,
                words,
                by_status,
            };
            let wanted = &wanted;
            names(whole(|| store.list_skills_among(wanted, 100_000, 0)).await)
        }
    };
    let by_life = ["dead", "theirs", "a", "b", "everyone's", "low"];
    assert_eq!(among(None, "", false).await, by_life);
    let by_status = ["theirs", "a", "b", "everyone's", "low", "dead"];
    assert_eq!(among(None, "", true).await, by_status);
    assert_eq!(among(None, "THEIR", false).await, ["theirs"]);
    assert_eq!(among(Some(Emerging), "lo", true).await, ["low"]);
    let own = store.get_skills_for_project(projects[0].id).await.unwrap();
    assert_eq!(names(own), ["dead", "a", "b", "low"]);
    let live = store.get_live_skills_for_project(projects[0].id).await;
    let mut live = names(live.unwrap());
    live.sort();
    assert_eq!(live, ["a", "b", "low"]);
    let holding = store.get_skills_for_note(note.id).await.unwrap();
    assert_eq!(names(holding), ["dead", "b", "low"]);
    let nothing = store.get_skills_for_note(Uuid::new_v4()).await.unwrap();
    assert!(nothing.is_empty());

    for skill in &skills {
        store.delete_skill(skill.id).await.unwrap();
    }
    store.delete_note(note.id).await.unwrap();
    gone(store, &projects).await;
}

/// The skills are ranked for a question by their triggers, by their notes, then by how alive they are.
/// Only those that are active, or that a trigger wakes.
pub async fn check_the_skills_are_ranked(store: &dyn GraphStore) {
    use SkillStatus::*;
    let projects = two_projects(store).await;
    let mine = Some(projects[0].id);
    let woken = |skill: SkillNode| SkillNode {
        trigger_patterns: vec![SkillTrigger::regex("OBRA.N", 0.5)],
        ..skill
    };
    let skills = [
        woken(a_skill(mine, "woken", 0.0, Active)),
        woken(a_skill(mine, "young", 0.0, Emerging)),
        a_skill(mine, "alive", 1.0, Active),
        a_skill(mine, "by its notes", 0.0, Active),
        a_skill(mine, "silent", 0.0, Active),
        a_skill(mine, "young and silent", 1.0, Emerging),
        woken(a_skill(mine, "asleep", 1.0, Dormant)),
        woken(a_skill(None, "everyone's", 0.5, Active)),
        woken(a_skill(Some(projects[1].id), "theirs", 1.0, Active)),
    ];
    for skill in &skills {
        store.create_skill(skill).await.unwrap();
    }
    let affinity = HashMap::from([(skills[3].id, 1.0)]);
    let ranked = store.search_skills_with_affinity(mine, "the obrain base", 100_000, &affinity);
    let ranked = ranked.await.unwrap();
    let mine_only = |id: Uuid| skills.iter().any(|s| s.id == id);
    let told: Vec<_> = ranked
        .iter()
        .filter(|m| mine_only(m.skill.id))
        .map(|m| {
            let thousandth = |x: f64| (x * 1000.0).round() as i64;
            let channels = (thousandth(m.trigger_score), thousandth(m.semantic_score));
            (m.skill.name.as_str(), thousandth(m.score), channels)
        })
        .collect();
    let wanted = [
        ("everyone's", 500, (1000, 0)),
        ("woken", 450, (1000, 0)),
        ("young", 360, (800, 0)),
        ("by its notes", 300, (0, 1000)),
        ("alive", 100, (0, 0)),
        ("silent", 0, (0, 0)),
    ];
    assert_eq!(told, wanted);
    for skill in &skills {
        store.delete_skill(skill.id).await.unwrap();
    }
    gone(store, &projects).await;
}

/// An archived skill goes when it has been archived long enough and nothing refers to it any more.
pub async fn check_the_skills_that_nothing_holds_go(store: &dyn GraphStore) {
    use SkillStatus::*;
    let projects = two_projects(store).await;
    let mine = Some(projects[0].id);
    let archived = |name: &str, seconds| SkillNode {
        updated_at: at(seconds),
        ..a_skill(mine, name, 0.0, Archived)
    };
    let skills = [
        archived("empty", 1),
        archived("empty too", 2),
        archived("just archived", 100),
        archived("holds a note", 1),
        archived("of a protocol", 1),
        archived("used", 1),
        a_skill(mine, "active", 0.0, Active),
        a_skill(Some(projects[1].id), "theirs", 0.0, Archived),
    ];
    for skill in &skills {
        store.create_skill(skill).await.unwrap();
    }
    let note = Note::new(mine, NoteType::Tip, "held".to_string(), "test".to_string());
    store.create_note(&note).await.unwrap();
    let added = store.add_skill_member(skills[3].id, "note", note.id);
    added.await.unwrap();
    // A member is a change of the skill: it is archived again, as long ago as the others.
    let mut held = store.get_skill(skills[3].id).await.unwrap().unwrap();
    held.updated_at = at(1);
    store.update_skill(&held).await.unwrap();
    let mut protocol = Protocol::new(mine, "refers", Uuid::new_v4());
    protocol.skill_id = Some(skills[4].id);
    store.upsert_protocol(&protocol).await.unwrap();
    let plan = a_plan();
    store.create_plan(&plan).await.unwrap();
    let task = TaskNode::new("uses a skill".to_string());
    store.create_task(plan.id, &task).await.unwrap();
    let run = RunnerState::new(Uuid::new_v4(), plan.id, 1, TriggerSource::Manual);
    store.create_plan_run(&run).await.unwrap();
    let execution = AgentExecutionNode::new(run.run_id, task.id);
    store.create_agent_execution(&execution).await.unwrap();
    for (execution, skill, result) in [
        (execution.id, skills[5].id, "running"),
        (execution.id, skills[5].id, "success"),
        (execution.id, Uuid::new_v4(), "success"),
        (Uuid::new_v4(), skills[0].id, "success"),
    ] {
        let used = store.create_used_skill_relation(execution, skill, result);
        used.await.unwrap();
    }

    let purged = |before| store.purge_archived_empty_skills(projects[0].id, before);
    assert_eq!(purged(at(1)).await.unwrap(), 0, "archived before, not at");
    assert_eq!(purged(at(50)).await.unwrap(), 2);
    assert_eq!(purged(at(50)).await.unwrap(), 0);
    let mut left = Vec::new();
    for skill in &skills {
        if let Some(skill) = store.get_skill(skill.id).await.unwrap() {
            left.push(skill.name);
        }
    }
    let wanted = [
        "just archived",
        "holds a note",
        "of a protocol",
        "used",
        "active",
        "theirs",
    ];
    assert_eq!(left, wanted);

    for skill in &skills {
        store.delete_skill(skill.id).await.unwrap();
    }
    store.delete_protocol(protocol.id).await.unwrap();
    store.delete_note(note.id).await.unwrap();
    store.delete_plan(plan.id).await.unwrap();
    gone(store, &projects).await;
}

/// A skill that goes to another project takes there what its agents follow: a protocol, its states, and how it goes from
/// one to the next.
pub async fn check_a_skill_brings_its_protocol(store: &dyn GraphStore) {
    let projects = two_projects(store).await;
    let [from, to] = [Some(projects[0].id), Some(projects[1].id)];
    let skill = a_skill(from, "steps", 0.5, SkillStatus::Active);
    store.create_skill(&skill).await.unwrap();
    let note = Note::new(from, NoteType::Tip, "one by one".into(), "test".into());
    store.create_note(&note).await.unwrap();
    let member = store.add_skill_member(skill.id, "note", note.id);
    member.await.unwrap();

    let protocol = Uuid::new_v4();
    let [begin, end] = [("begin", StateType::Start), ("end", StateType::Terminal)];
    let state = |(name, state_type): (&str, StateType)| ProtocolState {
        state_type,
        ..ProtocolState::new(protocol, name)
    };
    let (begin, end) = (state(begin), state(end));
    let protocol = Protocol {
        id: protocol,
        skill_id: Some(skill.id),
        terminal_states: vec![end.id],
        ..Protocol::new(from, "steps", begin.id)
    };
    let go = ProtocolTransition::new(protocol.id, begin.id, end.id, "go");
    store.upsert_protocol(&protocol).await.unwrap();
    for state in [&begin, &end] {
        store.upsert_protocol_state(state).await.unwrap();
    }
    store.upsert_protocol_transition(&go).await.unwrap();

    let server = InstanceIdentity::generate();
    let package = export_skill(skill.id, store, None, Some(&server));
    let package = package.await.unwrap();
    let brought = import_skill(&package, projects[1].id, store, ConflictStrategy::Skip);
    let brought = brought.await.unwrap();
    let there = brought.protocols[0].id;
    let read = store.get_protocol(there).await.unwrap().unwrap();
    assert_eq!(
        (read.project_id, read.skill_id),
        (to, Some(brought.skill_id))
    );
    let states = store.get_protocol_states(there).await.unwrap();
    let named = |id: Uuid| {
        let state = states.iter().find(|state| state.id == id);
        state.map(|state| state.name.as_str())
    };
    let transitions = store.get_protocol_transitions(there).await.unwrap();
    let steps = transitions.iter();
    let steps = steps.map(|t| (named(t.from_state), t.trigger.as_str(), named(t.to_state)));
    let steps: Vec<_> = steps.collect();
    assert_eq!(steps, [(Some("begin"), "go", Some("end"))]);
    assert_eq!((states.len(), named(read.entry_state)), (2, Some("begin")));
    assert_eq!(named(read.terminal_states[0]), Some("end"));
    let copy = store.get_skill(brought.skill_id).await.unwrap().unwrap();
    assert_eq!((copy.note_count, copy.status), (1, SkillStatus::Imported));

    for protocol in [protocol.id, there] {
        store.delete_protocol(protocol).await.unwrap();
    }
    for note in [note.id, brought.notes[0].id] {
        store.delete_note(note).await.unwrap();
    }
    for skill in [skill.id, copy.id] {
        store.delete_skill(skill).await.unwrap();
    }
    gone(store, &projects).await;
}

/// A published skill counts those who took it.
pub async fn check_a_published_skill_counts_who_takes_it(store: &dyn GraphStore) {
    let tags = [format!("counted {}", Uuid::new_v4())];
    let published = a_published_skill(Uuid::new_v4(), "counted", &tags);
    store.upsert_published_skill(&published).await.unwrap();
    for id in [published.id, Uuid::new_v4(), published.id] {
        store.increment_published_skill_imports(id).await.unwrap();
    }
    let read = store.get_published_skill(published.id).await.unwrap();
    let mut wanted = json_of(&published);
    wanted["import_count"] = json!(2);
    assert_eq!(json_of(&read.unwrap()), wanted);
}
