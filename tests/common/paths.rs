//! What a store tells by following the links, on any backend: what is around an entity, what lies between
//! two files, which files break a rule, why a thing is as it is, whether the code is as a note asserts, and the
//! notes that every agent starts from.

use std::collections::{BTreeMap, BTreeSet};

use chrono::{DateTime, TimeZone, Utc};
use project_orchestrator::graph::models::{TopologyRule, TopologyRuleType, TopologySeverity};
use project_orchestrator::graph::neighborhood::{
    Layer, NeighborhoodParams, ProjectFilter, RawEdge, RawNeighborhood,
};
use project_orchestrator::graph::rules::FoundationCandidate;
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::GraphStore;
use project_orchestrator::notes::{EntityType, Note, NoteImportance, NoteStatus};
use project_orchestrator::protocol::{Protocol, ProtocolState, StateType};
use project_orchestrator::skills::SkillNode;
use uuid::Uuid;

use super::analysis::a_plan;
use super::code_graph::{id_of, CodeBase};
use super::knowledge::{a_dated_decision, a_full_note, a_session, relative};

fn at(seconds: i64) -> DateTime<Utc> {
    Utc.timestamp_opt(1_700_000_000 + seconds, 0).unwrap()
}

fn of_layers(depth: u32, layers: &[Layer]) -> NeighborhoodParams {
    NeighborhoodParams::clamped(Some(depth), None, None, layers.to_vec())
}

/// The identifiers of the nodes around, the centre apart.
fn around(found: &RawNeighborhood) -> BTreeSet<&str> {
    found.nodes.iter().map(|n| n.id.as_str()).collect()
}

fn edge<'a>(found: &'a RawNeighborhood, source: &str, target: &str, rel: &str) -> &'a RawEdge {
    let is = |e: &&RawEdge| (&*e.source, &*e.target, &*e.rel) == (source, target, rel);
    let mut edges = found.edges.iter().filter(is);
    let edge = edges.next();
    assert!(
        edges.next().is_none(),
        "{source} {rel} {target} is told once"
    );
    edge.unwrap_or_else(|| panic!("no {rel} from {source} to {target}: {:?}", found.edges))
}

/// What is around an entity, hop by hop: over the layers that are asked for, the strong links alone when
/// asked, never through a project.
pub async fn check_what_is_around_an_entity(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let note = a_full_note(c.project.id, "# About the engine\nmore");
    let next = a_full_note(c.project.id, "next to it");
    for n in [&note, &next] {
        store.create_note(n).await.unwrap();
    }
    let id = note.id.to_string();
    store
        .link_note_to_entity(note.id, &EntityType::File, &c.engine, None, None)
        .await
        .unwrap();
    store
        .create_synapses(note.id, &[(next.id, 0.4)])
        .await
        .unwrap();
    let read = |kind: &'static str, id: String, params: NeighborhoodParams| async move {
        let found = store.get_entity_neighborhood(kind, &id, &params).await;
        found.unwrap()
    };

    let found = read("note", id.clone(), of_layers(1, &Layer::ALL))
        .await
        .unwrap();
    let center = found.center.as_ref().unwrap();
    assert_eq!((&*center.id, &*center.node_type), (&*id, "note"));
    assert_eq!(center.label, "About the engine");
    assert_eq!(center.subtitle.as_deref(), Some("tip · critical · active"));
    assert_eq!(center.weight, 1.0);
    let (project, next_id) = (c.project.id.to_string(), next.id.to_string());
    assert_eq!(
        around(&found),
        BTreeSet::from([&*c.engine, &*project, &*next_id])
    );
    let link = edge(&found, &id, &c.engine, "LINKED_TO");
    assert_eq!((link.weight, link.layer), (1.0, Layer::Knowledge));
    assert_eq!(
        edge(&found, &project, &id, "HAS_NOTE").layer,
        Layer::Knowledge
    );
    let engine = found.nodes.iter().find(|n| n.id == c.engine).unwrap();
    assert_eq!(
        (&*engine.label, engine.subtitle.as_deref()),
        ("engine.rs", Some(&*c.engine))
    );

    // One layer: the synapse alone, unless it is too weak.
    let mut neural = of_layers(2, &[Layer::Neural]);
    let found = read("note", id.clone(), neural.clone()).await.unwrap();
    assert_eq!(around(&found), BTreeSet::from([&*next_id]));
    assert!(found.edges.iter().all(|e| (e.weight - 0.4).abs() < 1e-9));
    neural.min_weight = 0.5;
    let found = read("note", id.clone(), neural).await.unwrap();
    assert!(found.nodes.is_empty() && found.edges.is_empty());

    // Two hops: the symbols of the file and those that import it. Not what the project holds besides.
    let code = [Layer::Code, Layer::Knowledge];
    let found = read("note", id.clone(), of_layers(2, &code)).await.unwrap();
    let names = around(&found);
    assert!(names.contains(&*c.usage) && names.contains(&*c.model));
    assert!(names.contains(&*id_of(&c.start())) && !names.contains(&*c.readme));
    let import = edge(&found, &c.usage, &c.engine, "IMPORTS");
    assert_eq!((import.weight, import.layer), (1.0, Layer::Code));
    // The calls weigh what they are sure of; a symbol says where it is.
    let found = read("function", id_of(&c.start()), of_layers(1, &[Layer::Code])).await;
    let found = found.unwrap();
    let call = edge(&found, &id_of(&c.run()), &id_of(&c.start()), "CALLS");
    assert!((call.weight - 0.9).abs() < 1e-9);
    let run = found
        .nodes
        .iter()
        .find(|n| n.id == id_of(&c.run()))
        .unwrap();
    assert_eq!(run.subtitle.as_deref(), Some("usage.rs:5"));

    let nobody = read(
        "note",
        Uuid::new_v4().to_string(),
        of_layers(1, &Layer::ALL),
    )
    .await;
    assert!(nobody.is_none());
    let params = of_layers(1, &Layer::ALL);
    let unknown = store.get_entity_neighborhood("banana", &id, &params).await;
    assert!(unknown.unwrap_err().to_string().contains("banana"));
}

/// Of a node that has many links, the strongest are followed: then the most alive end, then the least identifier, then
/// the one that leaves the node.
pub async fn check_the_strongest_links_are_followed(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.create(store).await.unwrap();
    let hub = a_full_note(c.project.id, "hub");
    store.create_note(&hub).await.unwrap();
    let mut others = Vec::new();
    for (weight, energy) in [(0.3, 1.0), (0.9, 0.2), (0.9, 0.7), (0.9, 0.7), (0.6, 0.5)] {
        let mut note = a_full_note(c.project.id, "n");
        note.energy = energy;
        store.create_note(&note).await.unwrap();
        store
            .create_synapses(hub.id, &[(note.id, weight)])
            .await
            .unwrap();
        others.push(note.id.to_string());
    }
    let mut twins = [others[2].clone(), others[3].clone()];
    twins.sort();
    let [first, second] = twins;
    let ranked = [&first, &second, &others[1], &others[4], &others[0]];
    for count in 1..=5 {
        let mut params = of_layers(1, &[Layer::Neural]);
        (params.fanout, params.limit) = (count, count);
        let found = store
            .get_entity_neighborhood("note", &hub.id.to_string(), &params)
            .await;
        let found = found.unwrap().unwrap();
        // Each synapse is drawn both ways.
        let expected: BTreeSet<&str> = ranked[..count.div_ceil(2)]
            .iter()
            .map(|id| id.as_str())
            .collect();
        assert_eq!(around(&found), expected, "{count}");
        let hub = hub.id.to_string();
        let leaving = found.edges.iter().filter(|edge| edge.source == hub);
        assert_eq!(leaving.count(), count.div_ceil(2), "{count}");
    }
}

/// What belongs to a project, a protocol or a skill is around it, whatever way the store keeps it.
pub async fn check_what_belongs_to_an_entity_is_around_it(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.create(store).await.unwrap();
    let project = c.project.id;
    let milestone = MilestoneNode {
        id: Uuid::new_v4(),
        title: "Ship it".into(),
        description: None,
        status: MilestoneStatus::Open,
        target_date: None,
        closed_at: None,
        created_at: at(1),
        project_id: project,
    };
    store.create_milestone(&milestone).await.unwrap();
    let release = ReleaseNode {
        id: Uuid::new_v4(),
        version: "1.0".into(),
        title: Some("One".into()),
        description: None,
        status: ReleaseStatus::Planned,
        target_date: None,
        released_at: None,
        created_at: at(1),
        project_id: project,
    };
    store.create_release(&release).await.unwrap();
    let session = a_session(Some(&c.project.slug), "Talk", 1);
    store.create_chat_session(&session).await.unwrap();
    let skill = SkillNode::new(Some(project), "Skilled");
    store.create_skill(&skill).await.unwrap();
    let mut protocol = Protocol::new(Some(project), "Steps", Uuid::new_v4());
    protocol.skill_id = Some(skill.id);
    let mut state = ProtocolState::new(protocol.id, "First");
    state.state_type = StateType::Start;
    state.id = protocol.entry_state;
    store.upsert_protocol(&protocol).await.unwrap();
    store.upsert_protocol_state(&state).await.unwrap();
    let plan = a_plan(project);
    store.create_plan(&plan).await.unwrap();

    let ids = [
        milestone.id,
        release.id,
        session.id,
        skill.id,
        protocol.id,
        state.id,
        plan.id,
        project,
    ];
    let [milestone, release, session, skill, protocol, state, plan, project] =
        ids.map(|id| id.to_string());
    let read = |kind: &'static str, id: String| async move {
        let params = of_layers(1, &Layer::ALL);
        let found = store.get_entity_neighborhood(kind, &id, &params).await;
        found.unwrap().unwrap()
    };
    let found = read("project", project.clone()).await;
    let expected = [&milestone, &release, &session, &skill, &protocol, &plan];
    assert_eq!(
        around(&found),
        expected
            .iter()
            .map(|id| id.as_str())
            .collect::<BTreeSet<_>>()
    );
    for (source, target, rel, layer) in [
        (&project, &milestone, "HAS_MILESTONE", Layer::Planning),
        (&project, &release, "HAS_RELEASE", Layer::Planning),
        (&project, &session, "HAS_CHAT_SESSION", Layer::Behavioral),
        (&project, &plan, "HAS_PLAN", Layer::Planning),
        (&protocol, &project, "BELONGS_TO", Layer::Behavioral),
        (&skill, &project, "BELONGS_TO", Layer::Neural),
    ] {
        let told = edge(&found, source, target, rel);
        assert_eq!((told.layer, told.weight), (layer, 1.0), "{rel}");
    }
    let found = read("protocol", protocol.clone()).await;
    let expected = BTreeSet::from([&*project, &*skill, &*state]);
    assert_eq!(around(&found), expected);
    edge(&found, &protocol, &state, "HAS_STATE");
    edge(&found, &protocol, &skill, "BELONGS_TO_SKILL");
    for (kind, id) in [
        ("milestone", &milestone),
        ("release", &release),
        ("chat_session", &session),
    ] {
        let found = read(kind, id.clone()).await;
        assert_eq!(around(&found), BTreeSet::from([&*project]), "{kind}");
    }
    let found = read("protocol_state", state.clone()).await;
    assert_eq!(around(&found), BTreeSet::from([&*protocol]));
    assert_eq!(around(&read("skill", skill.clone()).await).len(), 2);
}

/// A walk that keeps to some projects goes through nothing of another, nor of nobody; it tells whose each node
/// is, and what its owner lets out.
pub async fn check_a_walk_keeps_to_its_projects(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let plan = a_plan(c.project.id);
    store.create_plan(&plan).await.unwrap();
    let task = TaskNode::new("t".into());
    store.create_task(plan.id, &task).await.unwrap();
    let mine = a_full_note(c.project.id, "mine");
    let theirs = Note {
        project_id: Some(c.other.id),
        ..a_full_note(c.other.id, "theirs")
    };
    let global = Note {
        project_id: None,
        ..a_full_note(c.project.id, "global")
    };
    for note in [&mine, &theirs, &global] {
        store.create_note(note).await.unwrap();
        for (kind, id) in [
            (EntityType::Task, task.id.to_string()),
            (EntityType::File, c.engine.clone()),
        ] {
            let linked = store.link_note_to_entity(note.id, &kind, &id, None, None);
            linked.await.unwrap();
        }
    }
    let params = of_layers(2, &[Layer::Knowledge, Layer::Planning]);
    let walk = |projects: Vec<Uuid>| {
        let filter = ProjectFilter {
            project_ids: projects.iter().map(Uuid::to_string).collect(),
        };
        let (params, id) = (params.clone(), mine.id.to_string());
        async move {
            let found = store.get_scoped_entity_neighborhood("note", &id, &params, &filter);
            let found = found.await.unwrap().unwrap();
            let owners = found.nodes.into_iter();
            let owners: BTreeMap<String, Option<String>> =
                owners.map(|n| (n.node.id, n.project_id)).collect();
            (found.center.unwrap(), owners)
        }
    };
    let (project, other) = (c.project.id.to_string(), c.other.id.to_string());
    let (center, owners) = walk(vec![c.project.id]).await;
    assert_eq!(center.project_id.as_deref(), Some(&*project));
    let names: BTreeSet<&str> = owners.keys().map(String::as_str).collect();
    let (task_id, plan_id) = (task.id.to_string(), plan.id.to_string());
    let expected = BTreeSet::from([&*project, &*task_id, &*plan_id, &*c.engine]);
    assert_eq!(names, expected);
    assert!(owners.values().all(|o| o.as_deref() == Some(&*project)));
    let (_, owners) = walk(vec![c.project.id, c.other.id]).await;
    let theirs = owners.get(&theirs.id.to_string()).unwrap();
    assert_eq!(theirs.as_deref(), Some(&*other));
    assert!(!owners.contains_key(&global.id.to_string()));
    // Of no project: only the centre.
    let (center, owners) = walk(vec![]).await;
    assert_eq!(center.node.id, mine.id.to_string());
    assert!(owners.is_empty());
}

/// Two files, and what lies between them: the files that are near both, and the links between these.
pub async fn check_what_lies_between_two_files(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id.to_string();
    let bridge = |target: String, hops: u32, relations: &'static [&'static str]| {
        let (source, project) = (c.usage.clone(), project.clone());
        async move {
            let relations: Vec<String> = relations.iter().map(|r| r.to_string()).collect();
            let found = store.find_bridge_subgraph(&source, &target, hops, &relations, &project);
            let (nodes, edges) = found.await.unwrap();
            assert!(nodes.iter().all(|n| n.node_type == "File"));
            let mut nodes: Vec<String> = nodes.into_iter().map(|n| n.path).collect();
            nodes.sort();
            let edges = edges
                .into_iter()
                .map(|e| (e.from_path, e.rel_type, e.to_path));
            let mut edges: Vec<_> = edges.collect();
            edges.sort();
            (nodes, edges)
        }
    };
    let import = |from: &String| (from.clone(), "IMPORTS".to_string(), c.engine.clone());
    let sorted = |mut paths: Vec<String>| {
        paths.sort();
        paths
    };
    // Both import the engine.
    let (nodes, edges) = bridge(c.model.clone(), 1, &[]).await;
    assert_eq!(
        nodes,
        sorted(vec![c.usage.clone(), c.model.clone(), c.engine.clone()])
    );
    let mut expected = vec![import(&c.usage), import(&c.model)];
    expected.sort();
    assert_eq!(edges, expected);
    let same = bridge(c.model.clone(), 9, &["imports", "banana"]).await;
    assert_eq!(same, (nodes, edges));
    // Nothing links these two; nothing that is asked for links the others.
    for (target, relations) in [
        (&c.readme, &[] as &'static [&'static str]),
        (&c.model, &["CO_CHANGED"]),
    ] {
        let (nodes, edges) = bridge(target.clone(), 3, relations).await;
        assert_eq!(nodes, sorted(vec![c.usage.clone(), target.clone()]));
        assert!(edges.is_empty());
    }
    let (nodes, _) = bridge(c.elsewhere.clone(), 2, &[]).await;
    assert!(nodes.is_empty(), "a file of another project is not between");
    // No farther than asked: the readme is three links away, through the engine and the model.
    let last = (c.readme.clone(), c.model.clone(), "x".to_string());
    store
        .batch_create_import_relationships(&[last])
        .await
        .unwrap();
    let mut all = vec![c.usage.clone(), c.readme.clone()];
    assert_eq!(
        bridge(c.readme.clone(), 1, &[]).await.0,
        sorted(all.clone())
    );
    all.extend([c.engine.clone(), c.model.clone()]);
    assert_eq!(bridge(c.readme.clone(), 2, &[]).await.0, sorted(all));
}

pub fn a_rule(project: &str, rule_type: TopologyRuleType, source: &str) -> TopologyRule {
    TopologyRule {
        id: Uuid::new_v4().to_string(),
        project_id: project.to_string(),
        rule_type,
        source_pattern: source.to_string(),
        target_pattern: None,
        threshold: None,
        severity: TopologySeverity::Error,
        description: "a rule".to_string(),
    }
}

/// The files that break the rules of a project, the worst first: a pattern names them from the root.
pub async fn check_the_rules_of_the_topology(store: &dyn GraphStore) {
    use TopologyRuleType::*;
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let project = c.project.id.to_string();
    // The engine imports the usage: they turn in a circle.
    let (engine, usage, model) = (&c.engine, &c.usage, &c.model);
    let back = (engine.clone(), usage.clone(), "usage".to_string());
    store
        .batch_create_import_relationships(&[back])
        .await
        .unwrap();

    // Each rule alone: who breaks it, towards what, how much.
    let judge = |rule: TopologyRule| {
        let project = project.clone();
        async move {
            store.create_topology_rule(&rule).await.unwrap();
            let kept = store.list_topology_rules(&project).await.unwrap();
            assert_eq!(kept[0].threshold, rule.threshold);
            let breaches = store.check_topology_rules(&project).await.unwrap();
            assert!(breaches.iter().all(|b| b.rule_id == rule.id));
            store.delete_topology_rule(&rule.id).await.unwrap();
            let told = breaches.into_iter();
            told.map(|b| (b.violator_path, b.target_path, b.violation_score))
                .collect::<Vec<_>>()
        }
    };
    let rule = |kind, source: &str| a_rule(&project, kind, source);
    let to = |target: &str, rule: TopologyRule| TopologyRule {
        target_pattern: Some(target.to_string()),
        ..rule
    };
    let breach =
        |from: &String, to: Option<&String>, score: f64| (from.clone(), to.cloned(), score);

    let imports = judge(to("src/engine.rs", rule(MustNotImport, "src/*"))).await;
    let mut expected = [
        breach(model, Some(engine), 1.0),
        breach(usage, Some(engine), 1.0),
    ];
    expected.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(imports, expected);
    let warned = TopologyRule {
        severity: TopologySeverity::Warning,
        ..rule(MustNotImport, "**/engine.rs")
    };
    let warning = judge(warned.clone()).await;
    assert_eq!(warning, [breach(engine, Some(usage), 0.5)]);
    assert!(judge(rule(MustNotImport, "lib/**")).await.is_empty());

    let calls = judge(to("src/engine.rs", rule(MustNotCall, "src/usage.rs"))).await;
    assert_eq!(calls, [breach(usage, Some(engine), 1.0)]);
    let calls = judge(to("src/model.py", rule(MustNotCall, "src/usage.rs"))).await;
    assert!(calls.is_empty(), "it calls the engine alone");

    let few = judge(rule(MaxFanOut, "**")).await;
    assert!(few.is_empty(), "twenty, when the rule says no number");
    let at_most = |threshold: u32, rule: TopologyRule| TopologyRule {
        threshold: Some(threshold),
        ..rule
    };
    assert!(judge(at_most(1, rule(MaxFanOut, "**"))).await.is_empty());
    let many = judge(at_most(0, rule(MaxFanOut, "**"))).await;
    assert_eq!(many.len(), 3);
    assert!(many
        .iter()
        .all(|(_, target, score)| target.is_none() && *score == 1.0));

    let circle = judge(rule(NoCircular, "**")).await;
    let mut expected = [breach(engine, None, 0.5), breach(usage, None, 0.5)];
    expected.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(circle, expected);

    // The model reaches the usage through the engine.
    let far = to("src/usage.rs", at_most(3, rule(MaxDistance, "src/*")));
    let near = judge(far).await;
    let (two, one) = (1.0 - 2.0 / 3.0, 1.0 - 1.0 / 3.0);
    assert_eq!(near.len(), 2);
    assert_eq!((&near[0].0, &near[0].1), (engine, &Some(usage.clone())));
    assert!((near[0].2 - one).abs() < 1e-9);
    assert_eq!((&near[1].0, &near[1].1), (model, &Some(usage.clone())));
    assert!((near[1].2 - two).abs() < 1e-9);

    // Of two rules, the worst breach comes first: not the one of the first rule.
    let forbidden = to("src/engine.rs", rule(MustNotImport, "src/usage.rs"));
    let both = [warned, forbidden];
    for rule in &both {
        store.create_topology_rule(rule).await.unwrap();
    }
    let breaches = store.check_topology_rules(&project).await.unwrap();
    let scores: Vec<f64> = breaches.iter().map(|b| b.violation_score).collect();
    assert_eq!(scores, [1.0, 0.5]);
    for rule in &both {
        store.delete_topology_rule(&rule.id).await.unwrap();
    }

    // Before an import is written: the file and the import as their paths from the root, or whole.
    let forbids = to("src/engine.rs", rule(MustNotImport, "src/model.py"));
    store.create_topology_rule(&forbids).await.unwrap();
    let check = |file: String, import: String| {
        let project = project.clone();
        async move {
            let breaches = store.check_file_topology(&project, &file, &[import]).await;
            breaches.unwrap().len()
        }
    };
    assert_eq!(
        check("src/model.py".into(), "src/engine.rs".into()).await,
        1
    );
    assert_eq!(check(model.clone(), engine.clone()).await, 1);
    assert_eq!(check("src/model.py".into(), "src/usage.rs".into()).await, 0);
    assert_eq!(check(usage.clone(), engine.clone()).await, 0);
    store.delete_topology_rule(&forbids.id).await.unwrap();
}

/// Why a thing is as it is: what a task was informed by, what it led to, and so on. How far the walk went is
/// told.
pub async fn check_why_things_are(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.create(store).await.unwrap();
    let plan = a_plan(c.project.id);
    store.create_plan(&plan).await.unwrap();
    let task = TaskNode {
        title: Some("The task".into()),
        ..TaskNode::new("t".into())
    };
    store.create_task(plan.id, &task).await.unwrap();
    let [old, new] = [("old", 1), ("new", 2)].map(|(d, s)| a_dated_decision(d, s));
    store.create_decision(task.id, &old).await.unwrap();
    store.create_decision(task.id, &new).await.unwrap();
    store.supersede_decision(new.id, old.id).await.unwrap();
    let commit = c.a_commit(1);
    store.create_commit(&commit).await.unwrap();
    store
        .link_commit_to_task(&commit.hash, task.id)
        .await
        .unwrap();
    store
        .link_commit_to_plan(&commit.hash, plan.id)
        .await
        .unwrap();

    let (task_id, plan_id) = (task.id.to_string(), plan.id.to_string());
    let (old, new) = (old.id.to_string(), new.id.to_string());
    let walk = |label: &'static str, id: String, depth: u32| async move {
        store.causal_walk(label, &id, depth).await.unwrap()
    };
    let steps = |walk: &project_orchestrator::graph::schema::CausalWalk| {
        let steps = walk.steps.iter();
        let steps = steps.map(|s| (s.depth, s.edge.clone(), s.label.clone(), s.id.clone()));
        steps.collect::<BTreeSet<_>>()
    };
    let step = |depth: u32, edge: &str, label: &str, id: &String| {
        (depth, edge.to_string(), label.to_string(), id.clone())
    };
    let informed = |id| step(1, "INFORMED_BY", "Decision", id);
    let resolved = step(1, "RESOLVED_BY", "Commit", &commit.hash);
    let first = walk("Task", task_id.clone(), 1).await;
    let near = BTreeSet::from([informed(&old), informed(&new), resolved]);
    assert_eq!(steps(&first), near);
    assert_eq!((first.max_depth, first.truncated), (1, true));
    let whole = walk("Task", task_id.clone(), 0xffff).await;
    let mut all = near.clone();
    all.insert(step(2, "SUPERSEDES", "Decision", &old));
    assert_eq!(steps(&whole), all);
    assert_eq!((whole.max_depth, whole.truncated), (4, false));
    // As far as asked, and nothing beyond.
    let enough = walk("Task", task_id.clone(), 2).await;
    assert_eq!(steps(&enough), all);
    assert_eq!((enough.max_depth, enough.truncated), (2, false));
    let of_plan = walk("Plan", plan_id.clone(), 2).await;
    assert_eq!(
        steps(&of_plan),
        BTreeSet::from([step(1, "RESULTED_IN", "Commit", &commit.hash)])
    );
    assert!(walk("Commit", commit.hash.clone(), 2)
        .await
        .steps
        .is_empty());
    assert!(walk("Note", Uuid::new_v4().to_string(), 2)
        .await
        .steps
        .is_empty());
    let refused = store.causal_walk("File", &c.engine, 2).await;
    assert!(refused
        .unwrap_err()
        .to_string()
        .contains("not a causal anchor"));

    // From one to the other: the shortest way.
    let path = |from: (&'static str, String), to: (&'static str, String), depth: u32| async move {
        let found = store.typed_path(from.0, &from.1, to.0, &to.1, depth).await;
        found.unwrap()
    };
    let (the_task, the_old) = (("Task", task_id.clone()), ("Decision", old.clone()));
    let short = path(the_task.clone(), the_old.clone(), 3).await;
    assert_eq!(
        (short.endpoints_found, &*short.edges),
        (true, &["INFORMED_BY".to_string()][..])
    );
    let told: Vec<_> = short.nodes.iter().map(|n| (&*n.label, &*n.id)).collect();
    assert_eq!(told, [("Task", &*task_id), ("Decision", &*old)]);
    assert_eq!(short.nodes[0].title.as_deref(), Some("The task"));
    let to_commit = path(the_task.clone(), ("Commit", commit.hash.clone()), 1).await;
    assert_eq!(to_commit.edges, ["RESOLVED_BY"]);
    assert_eq!(to_commit.nodes[1].id, commit.hash);
    // The way back does not exist; nor does the way to nobody.
    let back = path(the_old.clone(), the_task.clone(), 4).await;
    assert!(back.endpoints_found && !back.exists() && back.nodes.is_empty());
    let nobody = path(the_task.clone(), ("Note", Uuid::new_v4().to_string()), 4).await;
    assert!(!nobody.endpoints_found && !nobody.exists());
    let same = store
        .typed_path("Task", &task_id, "Task", &task_id, 2)
        .await;
    assert!(same.unwrap_err().to_string().contains("two distinct nodes"));
    // The links of a way are told in their order.
    let older = a_dated_decision("older", 3);
    store.create_decision_global(&older, None).await.unwrap();
    let old: Uuid = old.parse().unwrap();
    store.supersede_decision(old, older.id).await.unwrap();
    let long = path(the_task, ("Decision", older.id.to_string()), 4).await;
    assert_eq!(long.edges, ["INFORMED_BY", "SUPERSEDES"]);
    assert_eq!(long.nodes.len(), 3);
}

/// Whether the code is as a note asserts. What cannot be told is not refuted.
pub async fn check_what_a_note_asserts_of_the_code(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let (mine, theirs) = (Some(c.project.id), Some(c.other.id));
    let exists = |kind: &'static str, name: String, project: Option<Uuid>| async move {
        store.entity_exists(kind, &name, project).await.unwrap()
    };
    let (run, engine_struct) = (c.run().name, c.name("Engine"));
    assert_eq!(exists("function", run.clone(), None).await, Some(true));
    assert_eq!(exists("function", run.clone(), mine).await, Some(true));
    assert_eq!(exists("function", run.clone(), theirs).await, Some(false));
    assert_eq!(exists("struct", run.clone(), mine).await, Some(false));
    assert_eq!(
        exists("struct", engine_struct.clone(), mine).await,
        Some(true)
    );
    assert_eq!(exists("trait", c.name("Pilot"), mine).await, Some(true));
    assert_eq!(exists("enum", c.name("Mode"), mine).await, Some(true));
    for path in [c.engine.clone(), relative(&c.engine)] {
        assert_eq!(exists("file", path.clone(), mine).await, Some(true));
        assert_eq!(exists("file", path, theirs).await, Some(false));
    }
    assert_eq!(exists("file", "ngine.rs".into(), mine).await, Some(false));
    assert_eq!(exists("impl", engine_struct.clone(), mine).await, None);

    let linked = |from: (&'static str, String), edge: &'static str, to: (&'static str, String)| async move {
        let found = store.entities_linked(from.0, &from.1, edge, to.0, &to.1, mine);
        found.await.unwrap()
    };
    let function = |f: FunctionNode| ("function", f.name);
    let file = |path: &String| ("file", relative(path));
    let calls = linked(function(c.run()), "CALLS", function(c.start())).await;
    assert_eq!(calls, Some(true));
    let back = linked(function(c.start()), "CALLS", function(c.run())).await;
    assert_eq!(back, Some(false));
    // A file depends on those that it imports.
    for edge in ["IMPORTS", "DEPENDS_ON"] {
        assert_eq!(
            linked(file(&c.usage), edge, file(&c.engine)).await,
            Some(true)
        );
        assert_eq!(
            linked(file(&c.engine), edge, file(&c.usage)).await,
            Some(false)
        );
    }
    // Through a block, or as a class that says it.
    let pilot = || ("trait", c.name("Pilot"));
    for (kind, name, expected) in [
        ("struct", "Engine", true),
        ("struct", "Car", true),
        ("struct", "Base", false),
        ("enum", "Mode", false),
    ] {
        let of = linked((kind, c.name(name)), "IMPLEMENTS_TRAIT", pilot()).await;
        assert_eq!(of, Some(expected), "{name}");
    }
    let unknown = linked(function(c.run()), "BANANA", function(c.start())).await;
    assert_eq!(unknown, None);
    let unknown = linked(function(c.run()), "DEPENDS_ON", function(c.start())).await;
    assert_eq!(unknown, None);
}

/// The notes that every agent starts from: important, alive, in use, and linked to files; the best linked
/// first.
pub async fn check_the_notes_that_every_agent_starts_from(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let write = |note: Note, files: Vec<String>| async move {
        store.create_note(&note).await.unwrap();
        for file in files {
            let linked = store.link_note_to_entity(note.id, &EntityType::File, &file, None, None);
            linked.await.unwrap();
        }
        note.id
    };
    let note = || a_full_note(c.project.id, "n");
    let (engine, usage) = (c.engine.clone(), c.usage.clone());
    let critical = write(note(), vec![engine.clone()]).await;
    let high = Note {
        importance: NoteImportance::High,
        energy: 0.8,
        ..note()
    };
    let high = write(high, vec![engine.clone(), usage.clone()]).await;
    let both = write(note(), vec![engine.clone(), c.elsewhere.clone()]).await;
    // None of these: it is linked to nothing, it matters little, it is tired, it is out of use.
    write(note(), vec![]).await;
    for (importance, energy, status) in [
        (NoteImportance::Medium, 1.0, NoteStatus::Active),
        (NoteImportance::Critical, 0.79, NoteStatus::Active),
        (NoteImportance::Critical, 1.0, NoteStatus::NeedsReview),
    ] {
        let other = Note {
            importance,
            energy,
            status,
            ..note()
        };
        write(other, vec![engine.clone()]).await;
    }
    let global = Note {
        project_id: None,
        ..note()
    };
    let global = write(global, vec![engine.clone()]).await;
    // A strong link counts, once whatever its way; a weak one, or one to a note out of use, does not.
    let friend = write(note(), vec![]).await;
    let archived = Note {
        status: NoteStatus::Archived,
        ..note()
    };
    let archived = write(archived, vec![]).await;
    let synapses = [(friend, 0.5), (archived, 0.9), (critical, 0.49)];
    store.create_synapses(high, &synapses).await.unwrap();

    let ranked = store
        .ranked_foundation(Some(c.project.id), 10)
        .await
        .unwrap();
    let told = |c: &FoundationCandidate| (c.note, c.strong_links, c.anchors, c.critical);
    let told: BTreeMap<Uuid, _> = ranked.iter().map(|c| (c.note, told(c))).collect();
    let expected = [
        (high, 1, 2, false),
        (critical, 0, 1, true),
        (both, 0, 2, true),
    ];
    assert_eq!(told, expected.into_iter().map(|e| (e.0, e)).collect());
    let ids: Vec<Uuid> = ranked.iter().map(|c| c.note).collect();
    let mut by_score = ranked.clone();
    by_score.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.note.cmp(&b.note)));
    assert_eq!(ids, by_score.iter().map(|c| c.note).collect::<Vec<_>>());
    let first = store
        .ranked_foundation(Some(c.project.id), 1)
        .await
        .unwrap();
    assert_eq!(first[0].note, ids[0]);

    // For all the projects: what holds in several of them, or belongs to none.
    let everywhere = store.ranked_foundation(None, 10_000).await.unwrap();
    let everywhere: Vec<Uuid> = everywhere.iter().map(|c| c.note).collect();
    assert!(everywhere.contains(&both) && everywhere.contains(&global));
    assert!(!everywhere.contains(&critical) && !everywhere.contains(&high));
}

/// The types of links that the graph has, and how many of each.
pub async fn check_the_shape_of_the_graph(store: &dyn GraphStore) {
    let c = CodeBase::new();
    c.write(store).await.unwrap();
    let shape = store.schema_catalog().await.unwrap();
    for label in ["Project", "File", "Function", "Struct"] {
        assert!(shape.labels.iter().any(|l| l == label), "{label}");
    }
    for edge in ["CONTAINS", "CALLS", "IMPORTS"] {
        assert!(shape.has_edge(edge), "{edge}");
        assert!(shape.volume(edge).unwrap() >= 2, "{edge}");
    }
    assert!(!shape.has_edge("BANANA") && shape.volume("BANANA").is_none());
    let none = shape.volumes.iter().filter(|(_, edges)| **edges == 0);
    assert_eq!(none.count(), 0, "named by an index alone");
    let sorted = |names: &[String]| names.windows(2).all(|w| w[0] < w[1]);
    assert!(sorted(&shape.labels) && sorted(&shape.types));
}
