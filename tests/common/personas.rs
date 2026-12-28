//! The personas, on any backend: what they are linked to, who a file, a note or a decision concerns, how
//! they grow, merge and are kept up. On the small code base of `code_graph.rs`.

use chrono::{Duration, TimeZone, Utc};
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::GraphStore;
use project_orchestrator::notes::{EntityType, Note, NoteStatus};
use uuid::Uuid;

use super::analysis::ranked;
use super::code_graph::{id_of, touched, CodeBase};
use super::feature_graphs::a_feature_graph;
use super::knowledge::{a_dated_decision, a_full_note, relative};
use super::linked_entities::LinkedEntities;

pub fn a_persona(project: Uuid, name: &str) -> PersonaNode {
    PersonaNode {
        id: Uuid::new_v4(),
        project_id: Some(project),
        name: name.to_string(),
        description: format!("{name}, a persona"),
        status: PersonaStatus::Active,
        complexity_default: None,
        timeout_secs: None,
        max_cost_usd: None,
        model_preference: None,
        system_prompt_override: None,
        energy: 0.5,
        cohesion: 0.0,
        activation_count: 0,
        success_rate: 0.0,
        avg_duration_secs: 0.0,
        last_activated: None,
        energy_boost_accumulated: 0.0,
        energy_history: vec![],
        origin: PersonaOrigin::Manual,
        created_at: Utc.timestamp_opt(1_700_000_000, 0).unwrap(),
        updated_at: None,
    }
}

async fn created(store: &dyn GraphStore, project: Uuid, name: &str) -> PersonaNode {
    let persona = a_persona(project, name);
    store.create_persona(&persona).await.unwrap();
    persona
}

/// What a persona is linked to, as `kind:identifier=weight`, in the order it is told.
pub fn told(relations: &[PersonaWeightedRelation]) -> Vec<String> {
    let relation =
        |r: &PersonaWeightedRelation| format!("{}:{}={}", r.entity_type, r.entity_id, r.weight);
    relations.iter().map(relation).collect()
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

async fn delete(store: &dyn GraphStore, personas: &[&PersonaNode]) {
    for persona in personas {
        store.delete_persona(persona.id).await.unwrap();
    }
}

/// Each link of a persona, drawn, weighted again, then removed: a file by its path or by the end of it, a
/// function by its identifier or by its name, the others by their identifier. What is not current is not
/// told.
pub async fn check_a_persona_is_linked_to_what_it_knows(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let e = LinkedEntities::new("persona");
    e.create(store).await;
    let id = |kind: EntityType| e.id(&kind).parse::<Uuid>().unwrap();
    let p = created(store, c.project.id, "knows").await;
    let (parent, grandparent) = (
        created(store, c.project.id, "parent").await,
        created(store, c.other.id, "grandparent").await,
    );
    let (light, heavy) = (
        a_full_note(c.project.id, "light"),
        a_full_note(c.project.id, "heavy"),
    );
    for note in [&light, &heavy] {
        store.create_note(note).await.unwrap();
    }
    let decision = a_dated_decision("which", 1);
    store.create_decision(e.task.id, &decision).await.unwrap();

    // The functions of this name in the project of the persona: the other one has a `start` as well.
    let start = c.name("start");
    let of_usage = relative(&c.usage);
    for weight in [0.2, 0.5] {
        store
            .add_persona_file(p.id, &of_usage, weight)
            .await
            .unwrap();
        store
            .add_persona_function(p.id, &start, weight)
            .await
            .unwrap();
        store
            .add_persona_note(p.id, light.id, weight)
            .await
            .unwrap();
        store
            .add_persona_decision(p.id, decision.id, weight)
            .await
            .unwrap();
        store
            .add_persona_skill(p.id, id(EntityType::Skill))
            .await
            .unwrap();
        store
            .add_persona_protocol(p.id, id(EntityType::Protocol))
            .await
            .unwrap();
        store.add_persona_extends(p.id, parent.id).await.unwrap();
    }
    store.add_persona_file(p.id, &c.engine, 0.75).await.unwrap();
    store.add_persona_note(p.id, heavy.id, 0.75).await.unwrap();
    let run = id_of(&c.run());
    store.add_persona_function(p.id, &run, 0.25).await.unwrap();
    store
        .add_persona_extends(parent.id, grandparent.id)
        .await
        .unwrap();
    let scope = a_feature_graph(c.project.id, "scope");
    store.create_feature_graph(&scope).await.unwrap();
    for graph in [id(EntityType::FeatureGraph), scope.id] {
        store.set_persona_feature_graph(p.id, graph).await.unwrap();
    }

    let whole = store.get_persona_subgraph(p.id).await.unwrap();
    assert_eq!((whole.persona_id, &whole.persona_name), (p.id, &p.name));
    assert_eq!(
        told(&whole.files),
        [
            format!("file:{}=0.75", c.engine),
            format!("file:{}=0.5", c.usage)
        ]
    );
    assert_eq!(
        told(&whole.functions),
        [
            format!("function:{}=0.5", id_of(&c.start())),
            format!("function:{run}=0.25")
        ]
    );
    assert_eq!(
        told(&whole.notes),
        [
            format!("note:{}=0.75", heavy.id),
            format!("note:{}=0.5", light.id)
        ]
    );
    assert_eq!(
        told(&whole.decisions),
        [format!("decision:{}=0.5", decision.id)]
    );
    // Each says what one calls it, but for the code, that its identifier names.
    let called = |all: &[PersonaWeightedRelation]| -> Vec<(String, Option<String>)> {
        let called = |it: &PersonaWeightedRelation| Some((it.name.clone()?, it.detail.clone()));
        all.iter().filter_map(called).collect()
    };
    let note = |note: &Note| (note.content.clone(), Some(note.note_type.to_string()));
    assert_eq!(called(&whole.notes), [note(&heavy), note(&light)]);
    let chosen = decision.chosen_option.clone();
    assert_eq!(
        called(&whole.decisions),
        [(decision.description.clone(), chosen)]
    );
    let skill = store.get_skill(id(EntityType::Skill)).await.unwrap();
    let skill = skill.unwrap();
    assert_eq!(
        called(&whole.skills),
        [(skill.name, Some(skill.status.to_string()))]
    );
    assert_eq!(called(&whole.protocols).len(), 1);
    assert_eq!(
        called(&whole.parents),
        [
            (parent.name.clone(), None),
            (grandparent.name.clone(), None)
        ]
    );
    assert!(called(&whole.files).is_empty() && called(&whole.functions).is_empty());

    let mastered = [format!("skill:{}=1", e.id(&EntityType::Skill))];
    assert_eq!(told(&whole.skills), mastered);
    let followed = [format!("protocol:{}=1", e.id(&EntityType::Protocol))];
    assert_eq!(told(&whole.protocols), followed);
    assert_eq!(whole.feature_graph_id, Some(scope.id), "the last one alone");
    assert_eq!(
        told(&whole.parents),
        [
            format!("persona:{}=1", parent.id),
            format!("persona:{}=1", grandparent.id)
        ]
    );
    let of_parent = store.get_persona_subgraph(parent.id).await.unwrap();
    assert_eq!(told(&of_parent.children), [format!("persona:{}=1", p.id)]);
    assert_eq!(called(&of_parent.children), [(p.name.clone(), None)]);
    assert_eq!(whole.stats.total_entities, 10);

    // What does not hold any more is not told.
    store
        .update_note(light.id, None, None, Some(NoteStatus::Archived), None, None)
        .await
        .unwrap();
    store
        .update_decision(
            decision.id,
            None,
            None,
            None,
            Some(DecisionStatus::Deprecated),
        )
        .await
        .unwrap();
    let current = store.get_persona_subgraph(p.id).await.unwrap();
    assert_eq!(told(&current.notes), [format!("note:{}=0.75", heavy.id)]);
    assert!(current.decisions.is_empty());

    for _ in 0..2 {
        store.remove_persona_file(p.id, &of_usage).await.unwrap();
        store.remove_persona_file(p.id, &c.engine).await.unwrap();
        store.remove_persona_function(p.id, &start).await.unwrap();
        store.remove_persona_function(p.id, &run).await.unwrap();
        for note in [&light, &heavy] {
            store.remove_persona_note(p.id, note.id).await.unwrap();
        }
        store
            .remove_persona_decision(p.id, decision.id)
            .await
            .unwrap();
        store
            .remove_persona_skill(p.id, id(EntityType::Skill))
            .await
            .unwrap();
        store
            .remove_persona_protocol(p.id, id(EntityType::Protocol))
            .await
            .unwrap();
        store.remove_persona_extends(p.id, parent.id).await.unwrap();
        store.remove_persona_feature_graph(p.id).await.unwrap();
    }
    let nothing = store.get_persona_subgraph(p.id).await.unwrap();
    assert_eq!(nothing.stats.total_entities, 0);
    assert!(nothing.parents.is_empty() && nothing.feature_graph_id.is_none());

    delete(store, &[&p, &parent, &grandparent]).await;
    for note in [&light, &heavy] {
        store.delete_note(note.id).await.unwrap();
    }
    store.delete_decision(decision.id).await.unwrap();
    store.delete_feature_graph(scope.id).await.unwrap();
    e.remove(store).await;
}

/// A list holds the personas of some projects, those of none when it is asked, by what they are called and where they
/// stand; each with how much it knows. And the files that an analysis put together are told by path.
pub async fn check_a_list_of_personas_is_the_one_asked(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let e = LinkedEntities::new("list");
    e.create(store).await;
    let word = Uuid::new_v4().simple().to_string();
    let make = |project: Option<Uuid>, name: &str, status, energy| PersonaNode {
        project_id: project,
        status,
        energy,
        ..a_persona(c.project.id, &format!("{name} {word}"))
    };
    let (mine, other) = (Some(c.project.id), Some(c.other.id));
    let active = make(mine, "Active", PersonaStatus::Active, 0.2);
    let dormant = make(mine, "Dormant", PersonaStatus::Dormant, 0.9);
    let elsewhere = make(other, "Elsewhere", PersonaStatus::Emerging, 0.5);
    let global = make(None, "Global", PersonaStatus::Active, 0.7);
    let all = [&active, &dormant, &elsewhere, &global];
    for persona in all {
        store.create_persona(persona).await.unwrap();
    }
    let both = [c.project.id, c.other.id];
    let list = |wanted: PersonasWanted<'static>, limit, offset| async move {
        let (page, total) = store
            .list_personas_among(&wanted, limit, offset)
            .await
            .unwrap();
        let names = page
            .iter()
            .map(|p| p.name.split(' ').next().unwrap().to_string());
        (names.collect::<Vec<_>>(), total)
    };
    // The tests of the other checks have global ones: this word is of these alone.
    let word: &'static str = word.leak();
    let these: &'static [Uuid] = both.to_vec().leak();
    let wanted = PersonasWanted {
        projects: these,
        global: true,
        words: word,
        ..Default::default()
    };
    let names = |all: &[&str]| all.iter().map(|it| it.to_string()).collect::<Vec<_>>();
    let by_energy = names(&["Dormant", "Global", "Elsewhere", "Active"]);
    assert_eq!(list(wanted, 10, 0).await, (by_energy, 4));
    let by_status = PersonasWanted {
        by_status: true,
        ..wanted
    };
    let served = names(&["Global", "Active", "Elsewhere", "Dormant"]);
    assert_eq!(list(by_status, 10, 0).await, (served, 4));
    assert_eq!(list(by_status, 2, 1).await.0, ["Active", "Elsewhere"]);
    let of_projects = PersonasWanted {
        global: false,
        ..wanted
    };
    assert_eq!(list(of_projects, 10, 0).await.1, 3);
    let one = PersonasWanted {
        projects: &these[..1],
        status: Some(PersonaStatus::Dormant),
        ..of_projects
    };
    assert_eq!(list(one, 10, 0).await, (names(&["Dormant"]), 1));
    // Whatever the case, in the name or in what is said of it.
    let said = format!("DORMANT {}, A PERSONA", word.to_uppercase()).leak();
    let said = PersonasWanted {
        words: said,
        ..wanted
    };
    assert_eq!(list(said, 10, 0).await, (names(&["Dormant"]), 1));
    let (of_one, total) = store
        .list_personas(c.project.id, None, 10, 0)
        .await
        .unwrap();
    assert_eq!((of_one.len(), total), (2, 2), "without the global one");
    let globals = store.list_global_personas().await.unwrap();
    assert!(globals.iter().all(|p| p.project_id.is_none()));
    assert!(globals.iter().any(|p| p.id == global.id));

    let skill = e.id(&EntityType::Skill).parse().unwrap();
    store.add_persona_skill(active.id, skill).await.unwrap();
    for (path, weight) in [(&c.usage, 0.5), (&c.engine, 0.75)] {
        store
            .add_persona_file(active.id, path, weight)
            .await
            .unwrap();
    }
    let asked = [active.id, global.id, Uuid::new_v4()];
    let known = store.what_personas_know(&asked).await.unwrap();
    assert_eq!(known.len(), 2, "one that is not there is not told");
    let knows = Knows {
        files: 2,
        first_files: vec![c.engine.clone(), c.usage.clone()],
        skills: 1,
    };
    assert_eq!(
        (&known[&active.id], &known[&global.id]),
        (&knows, &Knows::default())
    );

    let rows = [
        ranked(&c.usage, (0.1, 0.0), (41, "core"), 0.0),
        ranked(&c.engine, (0.1, 0.0), (41, "core"), 0.0),
    ];
    store.batch_update_file_analytics(&rows).await.unwrap();
    let mut together = vec![c.usage.clone(), c.engine.clone()];
    together.sort();
    let files = store.get_community_files(c.project.id, 41).await.unwrap();
    assert_eq!(files, together);
    for (project, community) in [(c.project.id, 42), (c.other.id, 41)] {
        let none = store.get_community_files(project, community).await.unwrap();
        assert!(none.is_empty());
    }

    delete(store, &all).await;
    e.remove(store).await;
}

/// The personas that a file concerns: those that know it, by the weight of the link, and those whose scope
/// includes it. Neither the archived ones nor those of another project.
pub async fn check_the_personas_that_a_file_concerns(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id;
    let best = created(store, project, "best").await;
    let scoped = created(store, project, "scoped").await;
    let both = created(store, project, "both").await;
    let mut archived = created(store, project, "archived").await;
    let stranger = created(store, c.other.id, "stranger").await;
    let graph = a_feature_graph(project, "scope");
    store.create_feature_graph(&graph).await.unwrap();
    store
        .add_entity_to_feature_graph(graph.id, "file", &c.engine, None, Some(project))
        .await
        .unwrap();
    for persona in [&scoped, &both] {
        store
            .set_persona_feature_graph(persona.id, graph.id)
            .await
            .unwrap();
    }
    for (persona, file, weight) in [
        (&best, &c.engine, 0.9),
        (&best, &c.usage, 0.4),
        (&both, &c.engine, 0.1),
        (&archived, &c.engine, 1.0),
        (&stranger, &c.engine, 1.0),
        (&both, &c.model, 0.6),
    ] {
        store
            .add_persona_file(persona.id, file, weight)
            .await
            .unwrap();
    }
    archived.status = PersonaStatus::Archived;
    store.update_persona(&archived).await.unwrap();

    for path in [c.engine.clone(), relative(&c.engine)] {
        let found = store.find_personas_for_file(&path, project).await.unwrap();
        let mut found: Vec<_> = found.into_iter().map(|(p, w)| (w, p.id)).collect();
        let first = found.remove(0);
        assert_eq!(first, (0.9, best.id));
        // The scope is worth 0.3, and more than what `both` knows of the file itself.
        let mut others = [(0.3, scoped.id), (0.3, both.id)];
        others.sort_by_key(|(_, id)| std::cmp::Reverse(*id));
        assert_eq!(found, others, "{path}");
    }
    let none = store.find_personas_for_file("/nowhere.rs", project).await;
    assert!(none.unwrap().is_empty());

    let known = store.get_all_persona_knows(project).await.unwrap();
    let known: Vec<_> = known
        .iter()
        .map(|(p, path, weight)| (p.name.as_str(), path, *weight))
        .collect();
    assert_eq!(
        known,
        [
            ("best", &c.engine, 0.9),
            ("best", &c.usage, 0.4),
            ("both", &c.model, 0.6),
            ("both", &c.engine, 0.1),
        ]
    );
    delete(store, &[&best, &scoped, &both, &archived, &stranger]).await;
    store.delete_feature_graph(graph.id).await.unwrap();
}

/// The active personas that something near a file concerns: another file of its directory, a file one import
/// away, when they know it well.
pub async fn check_the_personas_next_to_a_file(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id;
    let beside = created(store, project, "beside").await;
    let guesses = created(store, project, "guesses").await;
    let above = created(store, project, "above").await;
    let mut asleep = a_persona(project, "asleep");
    asleep.status = PersonaStatus::Dormant;
    store.create_persona(&asleep).await.unwrap();
    for (persona, file, weight) in [
        (&beside, &c.engine, 0.5),
        (&guesses, &c.engine, 0.3),
        (&asleep, &c.engine, 1.0),
        // `README.md` is in the directory above.
        (&above, &c.readme, 1.0),
    ] {
        store
            .add_persona_file(persona.id, file, weight)
            .await
            .unwrap();
    }
    let next_to = |path: String| async move {
        let found = store.find_adjacent_personas(&path, project).await.unwrap();
        found.into_iter().map(|(_, name)| name).collect::<Vec<_>>()
    };
    assert_eq!(next_to(c.usage.clone()).await, ["beside"]);
    // A file that is not known yet has a directory all the same.
    let new_file = c.usage.replace("usage.rs", "new.rs");
    assert_eq!(next_to(new_file).await, ["beside"]);
    // Knowing the file itself is not being next to it; what it imports, and what imports it, is.
    assert!(next_to(c.readme.clone()).await.is_empty());
    store
        .remove_persona_file(beside.id, &c.engine)
        .await
        .unwrap();
    store
        .add_persona_file(beside.id, &c.readme, 0.9)
        .await
        .unwrap();
    assert!(next_to(c.usage.clone()).await.is_empty());
    let import = (c.usage.clone(), c.readme.clone(), "readme".to_string());
    store
        .batch_create_import_relationships(&[import])
        .await
        .unwrap();
    let mut found = next_to(c.usage.clone()).await;
    found.sort();
    assert_eq!(found, ["above", "beside"]);
    delete(store, &[&beside, &guesses, &above, &asleep]).await;
}

/// The active personas that a note or a decision concerns, by the files it is about: those that know the most
/// of them first.
pub async fn check_the_personas_that_a_text_concerns(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let e = LinkedEntities::new("persona-text");
    e.create(store).await;
    let project = c.project.id;
    let two = created(store, project, "two").await;
    let one = created(store, project, "one").await;
    let mut emerging = a_persona(project, "emerging");
    emerging.status = PersonaStatus::Emerging;
    store.create_persona(&emerging).await.unwrap();
    for (persona, file, weight) in [
        (&two, &c.engine, 0.2),
        (&two, &c.usage, 0.4),
        (&one, &c.engine, 0.9),
        (&emerging, &c.engine, 1.0),
    ] {
        store
            .add_persona_file(persona.id, file, weight)
            .await
            .unwrap();
    }
    let ranked = |found: Vec<(Uuid, f64)>| {
        assert_eq!(found.len(), 2, "{found:?}");
        assert_eq!((found[0].0, found[1].0), (two.id, one.id));
        assert!(near(found[0].1, 0.3) && near(found[1].1, 0.9), "{found:?}");
    };
    let word = c.engine.split('/').nth(2).unwrap();
    for start in ["", "./", "/"] {
        let engine = format!("{start}{}", relative(&c.engine));
        let paths = [
            engine.clone(),
            engine,
            c.usage.clone(),
            // The end of a name is not the end of a path.
            relative(&c.model)[1..].to_string(),
        ];
        let of_note = store.find_relevant_personas_for_note(&paths, project).await;
        ranked(of_note.unwrap());
    }
    let none = [format!("{word}/one/src/nothing.rs")];
    let none = store.find_relevant_personas_for_note(&none, project).await;
    assert!(none.unwrap().is_empty());

    let decision = a_dated_decision("which", 1);
    store.create_decision(e.task.id, &decision).await.unwrap();
    let concerned = || store.find_relevant_personas_for_decision(decision.id, project);
    assert!(concerned().await.unwrap().is_empty());
    // The file of a function that it affects counts, once.
    let start = id_of(&c.start());
    for affected in [
        &[("File", &c.usage), ("Function", &start)][..],
        &[("File", &c.engine)],
    ] {
        for (kind, id) in affected {
            store
                .add_decision_affects(decision.id, kind, id, None)
                .await
                .unwrap();
        }
        ranked(concerned().await.unwrap());
    }
    delete(store, &[&two, &one, &emerging]).await;
    store.delete_decision(decision.id).await.unwrap();
    e.remove(store).await;
}

/// What a persona meets makes it grow: a link is drawn or gets heavier, never lighter; and a file brings
/// those that change with it.
pub async fn check_a_persona_grows(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let e = LinkedEntities::new("persona-grows");
    e.create(store).await;
    let p = created(store, c.project.id, "grows").await;
    let note = a_full_note(c.project.id, "met");
    store.create_note(&note).await.unwrap();
    for (weight, expected) in [(0.4, 0.4), (0.2, 0.4), (0.6, 0.6)] {
        store
            .auto_link_note_to_persona(p.id, note.id, weight)
            .await
            .unwrap();
        store
            .auto_link_decision_to_persona(p.id, e.decision.id, weight)
            .await
            .unwrap();
        store
            .auto_link_file_to_persona(p.id, &c.readme, weight)
            .await
            .unwrap();
        let grown = store.get_persona_subgraph(p.id).await.unwrap();
        for links in [&grown.notes, &grown.decisions, &grown.files] {
            assert_eq!(links.len(), 1);
            assert_eq!(links[0].weight, expected);
        }
    }

    // The engine changed three times with its usage, twice with its model.
    let (engine, usage, model) = (&c.engine, &c.usage, &c.model);
    let both: &[&String] = &[engine, usage];
    let three: &[&String] = &[engine, usage, model];
    c.commit(store, 1, &[both, three, three]).await.unwrap();
    store
        .compute_co_changed(c.project.id, None, 1, 1000)
        .await
        .unwrap();
    store.auto_grow_file_knows(p.id, engine, 0.5).await.unwrap();
    let grown = store.get_persona_subgraph(p.id).await.unwrap();
    assert_eq!(
        told(&grown.files),
        [
            format!("file:{}=0.6", c.readme),
            format!("file:{engine}=0.5"),
            format!("file:{usage}=0.2"),
        ]
    );
    let spread = store.propagate_knows_via_co_change(p.id, engine, 0.25);
    assert_eq!(spread.await.unwrap(), 1);
    let kept = store.get_persona_subgraph(p.id).await.unwrap();
    assert_eq!(
        told(&kept.files),
        told(&grown.files),
        "0.1 is less than 0.2"
    );
    let spread = store.propagate_knows_via_co_change(p.id, &c.readme, 1.0);
    assert_eq!(spread.await.unwrap(), 0);

    let begun = chrono::Utc::now() - chrono::Duration::minutes(1);
    let read = || async { store.get_persona(p.id).await.unwrap().unwrap() };
    let before = read().await;
    for id in [p.id, Uuid::new_v4(), p.id] {
        store.increment_persona_activation(id).await.unwrap();
    }
    let after = read().await;
    assert_eq!(after.activation_count, before.activation_count + 2);
    assert!(after.last_activated.unwrap() > begun);
    delete(store, &[&p]).await;
    store.delete_note(note.id).await.unwrap();
    e.remove(store).await;
}

async fn notes_of(store: &dyn GraphStore, persona: &PersonaNode, count: usize) -> Vec<Note> {
    let mut notes = Vec::new();
    for n in 0..count {
        let project = persona.project_id.unwrap();
        let note = a_full_note(project, &format!("{} {n}", persona.name));
        store.create_note(&note).await.unwrap();
        store
            .add_persona_note(persona.id, note.id, 0.5)
            .await
            .unwrap();
        notes.push(note);
    }
    notes
}

/// How close two personas are: the files they share, the synapses between their notes. Merged, one has all
/// that both had, with the greater weight; the other is gone.
pub async fn check_personas_are_compared_and_merged(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id;
    let (a, b) = (
        created(store, project, "a").await,
        created(store, project, "b").await,
    );
    let of_a = notes_of(store, &a, 2).await;
    let of_b = notes_of(store, &b, 2).await;
    // Two synapses, one of them light; to another persona, light ones alone; and one of its own.
    let faint = created(store, project, "faint").await;
    let of_faint = notes_of(store, &faint, 1).await;
    for (from, to, weight) in [
        (&of_a[0], &of_b[0], 0.8),
        (&of_a[1], &of_b[1], 0.2),
        (&of_a[0], &of_faint[0], 0.2),
        (&of_a[0], &of_a[1], 0.9),
    ] {
        store
            .create_synapses(from.id, &[(to.id, weight)])
            .await
            .unwrap();
    }
    let linked = store.find_synapse_linked_personas(a.id).await.unwrap();
    let [(id, name, weight)] = &linked[..] else {
        panic!("one persona: {linked:?}")
    };
    assert_eq!((*id, name.as_str()), (b.id, "b"));
    assert!(near(*weight, 0.5), "{weight}");
    // Nothing in common as long as one of them knows no file.
    let score = store.compute_persona_affinity(a.id, b.id).await.unwrap();
    assert_eq!((score.jaccard_files, score.synapse_density), (0.0, 0.0));

    for (persona, file, weight) in [
        (&a, &c.engine, 0.3),
        (&a, &c.usage, 0.9),
        (&b, &c.engine, 0.7),
        (&b, &c.usage, 0.1),
        (&b, &c.model, 0.5),
    ] {
        store
            .add_persona_file(persona.id, file, weight)
            .await
            .unwrap();
    }
    let score = store.compute_persona_affinity(a.id, b.id).await.unwrap();
    assert!(near(score.jaccard_files, 2.0 / 3.0), "{score:?}");
    assert!(near(score.synapse_density, 0.5), "{score:?}");
    assert!(near(score.combined, 0.6), "{score:?}");

    let itself = store.merge_personas(a.id, a.id).await;
    assert!(itself.is_err());
    assert!(store.get_persona(a.id).await.unwrap().is_some());
    store.add_persona_note(b.id, of_a[0].id, 0.9).await.unwrap();
    store.merge_personas(a.id, b.id).await.unwrap();
    assert!(store.get_persona(b.id).await.unwrap().is_none());
    let merged = store.get_persona_subgraph(a.id).await.unwrap();
    assert_eq!(
        told(&merged.files),
        [
            format!("file:{}=0.9", c.usage),
            format!("file:{}=0.7", c.engine),
            format!("file:{}=0.5", c.model),
        ]
    );
    assert_eq!(merged.notes.len(), 4);
    assert_eq!(merged.notes[0].entity_id, of_a[0].id.to_string());
    assert_eq!(merged.notes[0].weight, 0.9);

    // One that knows nothing, and uses nothing, goes as well.
    let empty = created(store, project, "empty").await;
    store.merge_personas(a.id, empty.id).await.unwrap();
    assert!(store.get_persona(empty.id).await.unwrap().is_none());
    let same = store.get_persona_subgraph(a.id).await.unwrap();
    assert_eq!(same.stats.total_entities, merged.stats.total_entities);
    delete(store, &[&a, &faint]).await;
    for note in of_a.iter().chain(&of_b).chain(&of_faint) {
        store.delete_note(note.id).await.unwrap();
    }
}

/// An upkeep: what the personas know fades, the faintest links go, the others stay whatever they weigh;
/// each says how its notes hold together, remembers its energy, and falls asleep when it has none for long.
pub async fn check_personas_are_kept_up(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id;
    // The project works: one commit today.
    let commit = CommitNode {
        timestamp: Utc::now() - Duration::hours(1),
        ..c.a_commit(1)
    };
    store.create_commit(&commit).await.unwrap();
    let files = [touched(&c.engine, None, None)];
    store
        .create_commit_touches(&commit.hash, &files)
        .await
        .unwrap();

    let knows = created(store, project, "knows").await;
    let mut tired = a_persona(project, "tired");
    tired.energy = 0.1;
    tired.energy_history = vec![0.9, 0.1, 0.1, 0.1, 0.1];
    tired.energy_boost_accumulated = 0.2;
    store.create_persona(&tired).await.unwrap();
    // As tired, but not for long.
    let mut young = a_persona(project, "young");
    young.energy = 0.1;
    young.energy_history = vec![0.1; 3];
    store.create_persona(&young).await.unwrap();
    let stranger = created(store, c.other.id, "stranger").await;
    let notes = notes_of(store, &knows, 3).await;
    store
        .create_synapses(notes[0].id, &[(notes[1].id, 0.9)])
        .await
        .unwrap();
    for (persona, file, weight) in [
        (&knows, &c.engine, 1.0),
        (&knows, &c.usage, 0.05),
        (&stranger, &c.engine, 1.0),
    ] {
        store
            .add_persona_file(persona.id, file, weight)
            .await
            .unwrap();
    }
    let kept_up = store.maintain_personas(project).await.unwrap();
    assert_eq!(kept_up, (5, 1, 3));
    let faded = store.get_persona_subgraph(knows.id).await.unwrap();
    assert_eq!(told(&faded.files), [format!("file:{}=0.95", c.engine)]);
    assert_eq!(faded.notes.len(), 3);
    assert!(faded.notes.iter().all(|n| near(n.weight, 0.475)));
    let of_other = store.get_persona_subgraph(stranger.id).await.unwrap();
    assert_eq!(of_other.files[0].weight, 1.0);
    let now = store.get_persona(knows.id).await.unwrap().unwrap();
    // One pair of the three is linked, both ways.
    assert!(near(now.cohesion, 2.0 / 3.0), "{}", now.cohesion);
    assert_eq!(now.energy_history, [0.5]);
    assert_eq!((now.status, now.energy), (PersonaStatus::Active, 0.5));
    let slept = store.get_persona(tired.id).await.unwrap().unwrap();
    assert_eq!(slept.energy_history, [0.1; 5]);
    assert_eq!(slept.status, PersonaStatus::Dormant);
    assert_eq!(slept.energy_boost_accumulated, 0.0);
    let young = store.get_persona(young.id).await.unwrap().unwrap();
    assert_eq!(
        (young.energy_history.len(), young.status),
        (4, PersonaStatus::Active)
    );

    // As many links as a distribution takes, that all weigh the same: they fade together, and stay.
    let even = created(store, c.other.id, "even").await;
    let of_even = notes_of(store, &even, 12).await;
    let kept_up = store.maintain_personas(c.other.id).await.unwrap();
    assert_eq!(kept_up, (13, 0, 2));
    let faded = store.get_persona_subgraph(even.id).await.unwrap();
    assert_eq!(faded.notes.len(), 12);
    delete(store, &[&knows, &tired, &young, &stranger, &even]).await;
    for note in notes.iter().chain(&of_even) {
        store.delete_note(note.id).await.unwrap();
    }
}

/// Two personas that know the same files and use the same notes are one after an upkeep.
pub async fn check_an_upkeep_merges_the_same_personas(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id;
    let mut twins = [a_persona(project, "one"), a_persona(project, "two")];
    twins.sort_by_key(|p| p.id);
    let other = a_persona(project, "other");
    for persona in twins.iter().chain([&other]) {
        store.create_persona(persona).await.unwrap();
    }
    let notes = notes_of(store, &twins[0], 1).await;
    let more = notes_of(store, &twins[1], 1).await;
    store
        .create_synapses(notes[0].id, &[(more[0].id, 0.9)])
        .await
        .unwrap();
    for persona in &twins {
        for file in [&c.engine, &c.usage] {
            store.add_persona_file(persona.id, file, 0.5).await.unwrap();
        }
    }
    store
        .add_persona_file(other.id, &c.engine, 0.5)
        .await
        .unwrap();
    store.maintain_personas(project).await.unwrap();
    let (left, _) = store.list_personas(project, None, 10, 0).await.unwrap();
    let mut left: Vec<Uuid> = left.into_iter().map(|p| p.id).collect();
    left.sort();
    let mut expected = [twins[0].id, other.id];
    expected.sort();
    assert_eq!(left, expected, "the least identifier of the two stays");
    let merged = store.get_persona_subgraph(twins[0].id).await.unwrap();
    assert_eq!((merged.files.len(), merged.notes.len()), (2, 2));
    delete(store, &[&twins[0], &other]).await;
    for note in notes.iter().chain(&more) {
        store.delete_note(note.id).await.unwrap();
    }
}

/// How a project goes: the tasks completed and the commits of the last two days, the frustration of the tasks
/// under way, the energy of the notes. Three bad signs of these four, and it stagnates.
pub async fn check_a_project_stagnates(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id;
    let plan = PlanNode {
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
    };
    store.create_plan(&plan).await.unwrap();
    store.link_plan_to_project(plan.id, project).await.unwrap();
    let task = |title: &str| TaskNode {
        title: Some(title.to_string()),
        ..TaskNode::new("d".into())
    };
    let (stuck, fine) = (task("stuck"), task("fine"));
    let done = TaskNode {
        status: TaskStatus::Completed,
        completed_at: Some(Utc::now() - Duration::days(3)),
        ..task("done long ago")
    };
    store.create_task(plan.id, &done).await.unwrap();
    for task in [&stuck, &fine] {
        store.create_task(plan.id, task).await.unwrap();
        store
            .update_task_status(task.id, TaskStatus::InProgress)
            .await
            .unwrap();
    }
    store.increment_frustration(stuck.id, 1.0).await.unwrap();
    store.increment_frustration(fine.id, 0.5).await.unwrap();
    let mut note = a_full_note(project, "faint");
    note.energy = 0.25;
    store.create_note(&note).await.unwrap();
    // What nobody reads any more does not count.
    let mut archived = a_full_note(project, "archived");
    archived.status = NoteStatus::Archived;
    store.create_note(&archived).await.unwrap();
    let old = c.a_commit(1);
    store.create_commit(&old).await.unwrap();
    let files = [touched(&c.engine, None, None)];
    store
        .create_commit_touches(&old.hash, &files)
        .await
        .unwrap();

    let of_the_week = CommitNode {
        timestamp: Utc::now() - Duration::days(3),
        ..c.a_commit(4)
    };
    store.create_commit(&of_the_week).await.unwrap();
    store
        .create_commit_touches(&of_the_week.hash, &files)
        .await
        .unwrap();
    let report = store.detect_global_stagnation(project).await.unwrap();
    assert!(report.is_stagnating, "{report:?}");
    assert_eq!(report.signals_triggered, 4);
    assert_eq!((report.tasks_completed_48h, report.commits_48h), (0, 0));
    assert!(near(report.avg_frustration, 0.75), "{report:?}");
    assert!(near(report.energy_trend, -0.25), "{report:?}");
    // Then an upkeep wakes up those who know what a commit of the week touched.
    let [awake, asleep] = [("awake", &c.engine), ("asleep", &c.usage)].map(|(name, file)| {
        let persona = a_persona(project, name);
        (persona, file)
    });
    for (persona, file) in [&awake, &asleep] {
        store.create_persona(persona).await.unwrap();
        store.add_persona_file(persona.id, file, 0.9).await.unwrap();
    }
    store.maintain_personas(project).await.unwrap();
    for ((persona, _), energy) in [(&awake, 0.6), (&asleep, 0.5)] {
        let now = store.get_persona(persona.id).await.unwrap().unwrap();
        assert!(near(now.energy, energy), "{}: {}", now.name, now.energy);
    }
    delete(store, &[&awake.0, &asleep.0]).await;

    store
        .update_task_status(stuck.id, TaskStatus::Completed)
        .await
        .unwrap();
    let recent = CommitNode {
        timestamp: Utc::now() - Duration::hours(1),
        ..c.a_commit(2)
    };
    store.create_commit(&recent).await.unwrap();
    store
        .create_commit_touches(&recent.hash, &files)
        .await
        .unwrap();
    // One that touches nothing of this project.
    let elsewhere = CommitNode {
        timestamp: Utc::now(),
        ..c.a_commit(3)
    };
    store.create_commit(&elsewhere).await.unwrap();
    let files = [touched(&c.elsewhere, None, None)];
    store
        .create_commit_touches(&elsewhere.hash, &files)
        .await
        .unwrap();
    let report = store.detect_global_stagnation(project).await.unwrap();
    assert!(!report.is_stagnating, "{report:?}");
    assert_eq!((report.tasks_completed_48h, report.commits_48h), (1, 1));
    assert_eq!(report.signals_triggered, 1, "the energy alone: {report:?}");
    for note in [note.id, archived.id] {
        store.delete_note(note).await.unwrap();
    }
    store.delete_plan(plan.id).await.unwrap();
}
