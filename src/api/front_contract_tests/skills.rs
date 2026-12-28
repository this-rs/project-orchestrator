//! The skills, as their screens read and change them.

use po_contract::skills::{
    BringPublished, BringSkill, CalledBy, NewSkill, OnConflict, PublishedSeen, PublishedWhole,
    SkillAdvice, SkillAnswer, SkillBrought, SkillChange, SkillFile, SkillHealth, SkillMembers,
    SkillQuestion, SkillSeen, SkillStatus, SkillsFound, TriggerType,
};
use uuid::Uuid;

use super::*;
use crate::test_helpers::{test_decision, test_note};

fn names(page: PageOf<SkillSeen>) -> Vec<String> {
    let all = page.items.into_iter();
    all.map(|it| it.heading.name).collect()
}

#[tokio::test]
async fn the_skills_are_read_and_changed_as_the_screens_do() {
    let graph = Arc::new(MockGraphStore::new());
    let workspace = test_workspace();
    graph.create_workspace(&workspace).await.unwrap();
    let projects = ["alpha", "beta", "elsewhere"].map(test_project_named);
    for project in &projects {
        graph.create_project(project).await.unwrap();
    }
    for project in &projects[..2] {
        let joined = graph.add_project_to_workspace(workspace.id, project.id);
        joined.await.unwrap();
    }
    let note = test_note(projects[0].id, NoteType::Gotcha, "The port is 6600");
    graph.create_note(&note).await.unwrap();
    let decision = test_decision("Keep one port", "Two were confused");
    let kept = graph.create_decision_global(&decision, Some(projects[0].id));
    kept.await.unwrap();
    let screens = Screens::on(graph).await;
    let all = format!("/api/skills?workspace_slug={}", workspace.slug);

    let new = |project: Uuid, name: &str, tag: &str| NewSkill {
        project_id: project,
        name: name.to_string(),
        description: "What is known of the ports".to_string(),
        tags: vec![tag.to_string()],
    };
    let ports = new(projects[0].id, "Ports", "net");
    let ports: SkillSeen = screens.writes("/api/skills", ports).await;
    let names_of = new(projects[1].id, "Names", "dns");
    let _: SkillSeen = screens.writes("/api/skills", names_of).await;
    let far = new(projects[2].id, "Far", "net");
    let _: SkillSeen = screens.writes("/api/skills", far).await;

    // Those of the projects of the workspace, and of no other, by what they say and where they stand.
    assert_eq!(names(screens.reads(&all).await), ["Names", "Ports"]);
    let of = |more: &str| format!("{all}&{more}");
    assert_eq!(names(screens.reads(&of("search=NET")).await), ["Ports"]);
    let id = ports.heading.id;
    let at = format!("/api/skills/{id}");
    let active = SkillChange {
        status: Some(SkillStatus::Active),
        context_template: Some("Ask before you open one".to_string()),
        ..Default::default()
    };
    screens.changes("PUT", &at, sent(&active)).await;
    let by_status = names(screens.reads(&of("sort_by=status")).await);
    assert_eq!(by_status, ["Ports", "Names"]);
    let kept = names(screens.reads(&of("status=active")).await);
    assert_eq!(kept, ["Ports"]);
    let one = format!("{all}&project_id={}", projects[1].id);
    assert_eq!(names(screens.reads(&one).await), ["Names"]);
    let nowhere = "/api/skills?workspace_slug=nowhere";
    let (status, _) = screens.ask("GET", nowhere, None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // What is not told stays: its project, first.
    let read: SkillSeen = screens.reads(&at).await;
    assert_eq!(read.heading.project_id, Some(projects[0].id));
    assert_eq!((read.tags, read.status), (ports.tags, SkillStatus::Active));
    let template = read.context_template.as_deref();
    assert_eq!(template, Some("Ask before you open one"));

    // What it is made of.
    let members = format!("{at}/members");
    for (kind, member) in [("note", note.id), ("decision", decision.id)] {
        let with = json!({"entity_type": kind, "entity_id": member});
        screens.changes("POST", &members, Some(with)).await;
    }
    let made_of: SkillMembers = screens.reads(&members).await;
    assert_eq!(made_of.notes[0].content, "The port is 6600");
    assert_eq!(made_of.decisions[0].id, decision.id);
    let leaves = format!("{members}/decision/{}", decision.id);
    screens.changes("DELETE", &leaves, None).await;
    let made_of: SkillMembers = screens.reads(&members).await;
    assert!(made_of.decisions.is_empty());

    let health: SkillHealth = screens.reads(&format!("{at}/health")).await;
    assert!(!health.is_validated && health.days_since_import.is_none());
    assert_ne!(health.recommendation, SkillAdvice::ShouldArchive);
    let question = SkillQuestion {
        query: "which port".to_string(),
    };
    let _: SkillAnswer = screens.writes(&format!("{at}/activate"), question).await;
    let found = json!({"project_id": projects[1].id});
    let found: SkillsFound = screens.writes("/api/admin/detect-skills", found).await;
    assert!(found.is_not_enough());

    // It goes to another project as the file that the browser saved, which says what it brings.
    let export = format!("{at}/export");
    let package: Value = screens.reads(&export).await;
    let file: SkillFile = screens.reads(&export).await;
    assert_eq!((file.skill.name.as_str(), file.notes.len()), ("Ports", 1));
    let bring = BringSkill {
        project_id: projects[1].id,
        package,
        conflict_strategy: OnConflict::Merge,
    };
    let brought: SkillBrought = screens.writes("/api/skills/import", bring).await;
    assert_eq!(brought.notes_created, 1);
    let there: SkillSeen = screens
        .reads(&format!("/api/skills/{}", brought.skill_id))
        .await;
    assert_eq!(there.status, SkillStatus::Imported);
    assert!(there.imported_at.is_some());

    // Or by what the projects show to each other.
    let shown = json!({"skill_id": id, "project_id": projects[0].id});
    screens
        .changes("POST", "/api/registry/publish", Some(shown))
        .await;
    let published: PageOf<PublishedSeen> = screens
        .reads("/api/registry/search?query=port&limit=5")
        .await;
    let published = &published.items[0];
    assert_eq!(
        (published.name.as_str(), published.note_count),
        ("Ports", 1)
    );
    let whole = format!("/api/registry/{}", published.id);
    let whole: PublishedWhole = screens.reads(&whole).await;
    assert_eq!(whole.package.notes[0].content, "The port is 6600");
    let bring = BringPublished {
        project_id: projects[2].id,
        conflict_strategy: OnConflict::Skip,
    };
    let import = format!("/api/registry/{}/import", published.id);
    let brought: SkillBrought = screens.writes(&import, bring).await;
    assert_eq!(brought.notes_created, 1);

    // One does not come back from the archives.
    let to = |status| SkillChange {
        status: Some(status),
        ..Default::default()
    };
    let archived = sent(&to(SkillStatus::Archived));
    screens.changes("PUT", &at, archived).await;
    let back = sent(&to(SkillStatus::Active));
    let (status, _) = screens.ask("PUT", &at, back).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    screens.changes("DELETE", &at, None).await;
}

/// What the notes of an answer were called by, and what makes a skill come up, as the server writes them.
#[test]
fn what_calls_and_what_is_called_are_written_the_same() {
    use crate::neurons::activation::ActivationSource;
    let via = Uuid::new_v4();
    let by = |source: ActivationSource| -> CalledBy {
        serde_json::from_value(serde_json::to_value(source).unwrap()).unwrap()
    };
    assert_eq!(by(ActivationSource::Direct), CalledBy::Direct);
    let far = ActivationSource::Propagated { via, hops: 2 };
    assert_eq!(by(far), CalledBy::Propagated { via, hops: 2 });

    let skill = crate::skills::SkillNode {
        trigger_patterns: vec![crate::skills::SkillTrigger::file_glob("src/**", 0.6)],
        ..crate::skills::SkillNode::new(None, "Ports")
    };
    let seen: SkillSeen = serde_json::from_value(serde_json::to_value(skill).unwrap()).unwrap();
    assert_eq!(seen.trigger_patterns[0].pattern_type, TriggerType::FileGlob);
    assert_eq!(seen.heading.project_id, None);
}
