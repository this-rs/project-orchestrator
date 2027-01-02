//! What following the links tells on obrain (`src/obrain/voisinage.rs`, `causes.rs`, `code/topologie.rs`,
//! `agent.rs`): what only this backend does. The bounds of each walk, the links that this backend keeps as a
//! property, a base that comes from Neo4j, what opening could not read.
//!
//! The behaviour shared with Neo4j is in `tests/common/paths.rs` (`path_checks!`).
#![cfg(feature = "obrain-backend")]

mod common;

use std::collections::BTreeSet;

use common::code_graph::a_file;
use common::knowledge::{a_dated_decision, a_full_note, a_session};
use common::on_obrain::{hurt, node_of, refused, written};
use common::paths::a_rule;
use project_orchestrator::graph::models::{TopologyRule, TopologyRuleType, TopologyViolation};
use project_orchestrator::graph::neighborhood::{Layer, NeighborhoodParams, RawNeighborhood};
use project_orchestrator::meilisearch::SearchStore;
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::notes::EntityType;
use project_orchestrator::obrain::{etiquettes, ObrainGraphStore};
use project_orchestrator::protocol::{Protocol, ProtocolState};
use serde_json::json;
use uuid::Uuid;

/// Files of a project, `f000` and so on, and what each imports, by number.
async fn importing(
    s: &ObrainGraphStore,
    project: &ProjectNode,
    imports: &[(usize, usize)],
) -> Vec<String> {
    let count = imports.iter().map(|(a, b)| a.max(b) + 1).max().unwrap_or(0);
    let path = |n: usize| format!("{}/ring/f{n:03}.rs", project.root_path);
    let paths: Vec<String> = (0..count).map(path).collect();
    let files: Vec<FileNode> = paths
        .iter()
        .map(|p| a_file(p, "rust", project.id))
        .collect();
    s.batch_upsert_files(&files).await.unwrap();
    for path in &paths {
        s.link_file_to_project(path, project.id).await.unwrap();
    }
    let imports = imports.iter();
    let imports = imports.map(|(a, b)| (paths[*a].clone(), paths[*b].clone(), "x".to_string()));
    let imports: Vec<_> = imports.collect();
    s.batch_create_import_relationships(&imports).await.unwrap();
    paths
}

/// What breaks this rule alone: who, and what its details say.
async fn broken(s: &ObrainGraphStore, rule: TopologyRule) -> Vec<TopologyViolation> {
    s.create_topology_rule(&rule).await.unwrap();
    let found = s.check_topology_rules(&rule.project_id).await.unwrap();
    s.delete_topology_rule(&rule.id).await.unwrap();
    found
}

/// The files of the shortest cycles are told, ten of them; what turns in more than six steps is not, nor is
/// a file that imports itself.
#[tokio::test]
async fn the_shortest_cycles_are_told() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    // One of seven files, one of six, one of three with a longer way around, and a file on its own.
    let ring = |from: usize, len: usize| (0..len).map(move |n| (from + n, from + (n + 1) % len));
    let mut imports: Vec<(usize, usize)> =
        ring(0, 7).chain(ring(7, 6)).chain(ring(13, 3)).collect();
    imports.extend([(13, 16), (16, 14), (17, 17)]);
    let paths = importing(&s, &c.project, &imports).await;
    let rule = || {
        a_rule(
            &c.project.id.to_string(),
            TopologyRuleType::NoCircular,
            "ring/**",
        )
    };
    let found = broken(&s, rule()).await;
    let told: Vec<(&str, f64)> = found
        .iter()
        .map(|b| (&*b.violator_path, b.violation_score))
        .collect();
    let mut expected: Vec<(&str, f64)> = Vec::new();
    expected.extend(paths[13..16].iter().map(|p| (&**p, 1.0 / 3.0)));
    // f016 comes back through f014 and f013.
    expected.push((&paths[16], 1.0 / 4.0));
    expected.extend(paths[7..13].iter().map(|p| (&**p, 1.0 / 6.0)));
    assert_eq!(told, expected);

    // Two more, of two files: the ten shortest, and no more.
    let more = [(18, 19), (19, 18)].map(|(a, b)| (a, b));
    importing(&s, &c.project, &more).await;
    let found = broken(&s, rule()).await;
    assert_eq!(found.len(), 10);
    assert!(found[..2].iter().all(|b| b.violation_score == 0.5));
    assert_eq!(found[9].violation_score, 1.0 / 6.0);
    // A rule about one file of the cycle alone.
    let one = TopologyRule {
        source_pattern: "ring/f013.rs".into(),
        ..rule()
    };
    assert_eq!(broken(&s, one).await.len(), 1);
}

/// A hundred breaches of a rule are told: of the files that import too many, those that import the most.
#[tokio::test]
async fn the_worst_files_are_told() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let mut line: Vec<(usize, usize)> = (0..110).map(|n| (n, n + 1)).collect();
    line.push((109, 0));
    let paths = importing(&s, &c.project, &line).await;
    let project = c.project.id.to_string();
    let too_many = TopologyRule {
        threshold: Some(0),
        ..a_rule(&project, TopologyRuleType::MaxFanOut, "ring/**")
    };
    let found = broken(&s, too_many).await;
    assert_eq!(found.len(), 100);
    assert!(found.iter().any(|b| b.violator_path == paths[109]));
    let forbidden = a_rule(&project, TopologyRuleType::MustNotImport, "ring/**");
    assert_eq!(broken(&s, forbidden).await.len(), 100);
}

/// Files too near are told by how near they are, fifty of them, ten links away at most.
#[tokio::test]
async fn the_nearest_files_are_told() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let line: Vec<(usize, usize)> = (0..14).map(|n| (n, n + 1)).collect();
    let paths = importing(&s, &c.project, &line).await;
    let project = c.project.id.to_string();
    let far = |threshold: u32, source: &str, target: &str| TopologyRule {
        threshold: Some(threshold),
        target_pattern: Some(target.to_string()),
        ..a_rule(&project, TopologyRuleType::MaxDistance, source)
    };
    let found = broken(&s, far(99, "ring/f000.rs", "ring/**")).await;
    let targets: Vec<&str> = found
        .iter()
        .map(|b| b.target_path.as_deref().unwrap())
        .collect();
    assert_eq!(
        targets,
        paths[1..=10].iter().map(|p| &**p).collect::<Vec<_>>()
    );
    // Fourteen at one link, thirteen at two, twelve at three: eleven of those at four.
    let found = broken(&s, far(99, "ring/**", "ring/**")).await;
    assert_eq!(found.len(), 50);
    let at = |links: usize| {
        let details = format!(" is {links} (");
        found
            .iter()
            .filter(|b| b.details.contains(&details))
            .count()
    };
    assert_eq!([at(1), at(2), at(3), at(4), at(5)], [14, 13, 12, 11, 0]);
    assert!(broken(&s, far(1, "ring/**", "ring/**")).await.is_empty());

    let forbidden = a_rule(&project, TopologyRuleType::MustNotImport, "ring/**");
    assert_eq!(broken(&s, forbidden).await.len(), 14);
}

fn around(found: &RawNeighborhood) -> BTreeSet<&str> {
    found.nodes.iter().map(|n| n.id.as_str()).collect()
}

async fn near(s: &ObrainGraphStore, kind: &str, id: &str, layers: &[Layer]) -> RawNeighborhood {
    let params = NeighborhoodParams::clamped(Some(1), None, None, layers.to_vec());
    let found = s.get_entity_neighborhood(kind, id, &params).await;
    found.unwrap().unwrap()
}

/// A base that comes from Neo4j has the edges that this backend keeps as a property: each link is told once,
/// and takes the place of no other.
#[tokio::test]
async fn a_link_that_is_kept_twice_is_told_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let session = a_session(Some(&c.project.slug), "s", 1);
    s.create_chat_session(&session).await.unwrap();
    let first_of = |protocol: &Protocol| ProtocolState {
        id: protocol.entry_state,
        ..ProtocolState::new(protocol.id, "first")
    };
    let protocol = Protocol::new(Some(c.project.id), "p", Uuid::new_v4());
    let state = first_of(&protocol);
    // One of no project, that has its own.
    let another = Protocol::new(None, "another", Uuid::new_v4());
    for protocol in [&protocol, &another] {
        s.upsert_protocol(protocol).await.unwrap();
        let state = first_of(protocol);
        s.upsert_protocol_state(&state).await.unwrap();
    }
    let ids = [c.project.id, session.id, protocol.id, state.id].map(|id| id.to_string());
    let [project, talk, protocol, state] = ids.clone();
    let layers = [Layer::Behavioral];
    let files = importing(&s, &c.project, &[(0, 1)]).await;
    let own = files[0].clone();
    let before = near(&s, "project", &project, &layers).await;
    assert_eq!(around(&before), BTreeSet::from([&*talk, &*protocol]));
    let s = hurt(s, &path, move |db| {
        let labels = ["Project", "ChatSession", "Protocol", "ProtocolState"];
        let nodes = [0, 1, 2, 3].map(|n| node_of(db, labels[n], "id", &ids[n]));
        db.create_edge(nodes[0], nodes[1], "HAS_CHAT_SESSION");
        db.create_edge(nodes[2], nodes[0], "BELONGS_TO");
        db.create_edge(nodes[2], nodes[3], "HAS_STATE");
        // A file that imports itself.
        let file = node_of(db, "File", "path", &own);
        db.create_edge(file, file, "IMPORTS");
    })
    .await;
    let after = near(&s, "project", &project, &layers).await;
    assert_eq!(around(&after), around(&before));
    assert_eq!(after.edges.len(), before.edges.len());
    let two = |kind: &'static str, id: String, layer: Layer| {
        let params = NeighborhoodParams {
            fanout: 2,
            ..NeighborhoodParams::clamped(Some(1), None, Some(2), vec![layer])
        };
        let s = &s;
        async move {
            let found = s.get_entity_neighborhood(kind, &id, &params).await;
            found.unwrap().unwrap()
        }
    };
    let both = two("project", project.clone(), Layer::Behavioral).await;
    assert_eq!(around(&both), around(&before));
    let next = two("file", files[0].clone(), Layer::Code).await;
    assert_eq!(around(&next), BTreeSet::from([&*files[1]]));
    // Nor is it forbidden to a file to import itself.
    let alone = a_rule(&project, TopologyRuleType::MustNotImport, "ring/**");
    let breaches = broken(&s, alone).await;
    let targets: Vec<_> = breaches.iter().map(|b| b.target_path.as_deref()).collect();
    assert_eq!(targets, [Some(&*files[1])]);
    let of_protocol = near(&s, "protocol", &protocol, &layers).await;
    assert_eq!(around(&of_protocol), BTreeSet::from([&*project, &*state]));
    assert_eq!(of_protocol.edges.len(), 2);
}

/// What opening could not read is around what it is linked to all the same; nothing is around it.
#[tokio::test]
async fn what_could_not_be_read_is_around() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let note = a_full_note(c.project.id, "lost");
    s.create_note(&note).await.unwrap();
    s.link_note_to_entity(note.id, &EntityType::File, &c.engine, None, None)
        .await
        .unwrap();
    let id = note.id.to_string();
    let lost = id.clone();
    let s = hurt(s, &path, move |db| {
        // hors-poser: the damage of a base written elsewhere.
        let note = node_of(db, "Note", "id", &lost);
        db.remove_node_property(note, "created_at");
    })
    .await;
    assert_eq!(s.rapport_d_ouverture().en_quarantaine.len(), 1);
    let found = near(&s, "file", &c.engine, &[Layer::Knowledge]).await;
    assert_eq!(around(&found), BTreeSet::from([&*id]));
    let params = NeighborhoodParams::clamped(Some(1), None, None, Layer::ALL.to_vec());
    refused(
        s.get_entity_neighborhood("note", &id, &params).await,
        "quarantaine",
    );
    // The foundation would miss it.
    refused(s.ranked_foundation(None, 5).await, "quarantaine");
    refused(
        s.ranked_foundation(Some(c.other.id), 5).await,
        "quarantaine",
    );
}

/// Two decisions that replace one another: a walk ends, and follows each link once on its way.
#[tokio::test]
async fn a_circle_of_reasons_ends() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, _) = written(&path).await;
    let [a, b] = ["a", "b"].map(|d| a_dated_decision(d, 1));
    for d in [&a, &b] {
        s.create_decision_global(d, None).await.unwrap();
    }
    let ids = [a.id.to_string(), b.id.to_string()];
    let [from, to] = ids.clone();
    let s = hurt(s, &path, move |db| {
        let [a, b] = [0, 1].map(|n| node_of(db, "Decision", "id", &ids[n]));
        db.create_edge(a, b, "SUPERSEDES");
        db.create_edge(b, a, "SUPERSEDES");
    })
    .await;
    let walk = s.causal_walk("Decision", &from, 4).await.unwrap();
    let told: Vec<_> = walk.steps.iter().map(|s| (s.depth, &*s.id)).collect();
    assert_eq!(told, [(1, &*to), (2, &*from)]);
    assert!(!walk.truncated);
    // The limit falls on a node that has more to follow.
    let short = s.causal_walk("Decision", &from, 1).await.unwrap();
    assert_eq!((short.steps.len(), short.truncated), (1, true));
}

/// The segments of a conversation follow one another through its boundaries, whether an edge says it too or not.
#[tokio::test]
async fn a_segment_precedes_the_next() {
    use project_orchestrator::chat::provider::cognitive::segment::{Boundary, Segment};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, _) = written(&path).await;
    let segments: Vec<Segment> = (0..3)
        .map(|n| {
            serde_json::from_value(serde_json::json!({
                "id": format!("segment-{n}"),
                "dimension": "topic",
                "start_turn": n * 3,
                "last_turn": n * 3 + 2,
                "observations": 3,
                "closed": n < 2,
                "fingerprint": [],
                "opened_by": null,
            }))
            .unwrap()
        })
        .collect();
    let boundaries: Vec<Boundary> = (0..2)
        .map(|n| {
            serde_json::from_value(serde_json::json!({
                "dimension": "topic",
                "at_turn": n * 3 + 3,
                "from": format!("segment-{n}"),
                "to": format!("segment-{}", n + 1),
                "reason": {
                    "kind": "drift",
                    "distance_permille": 500,
                    "threshold_permille": 400,
                    "confirmations": 2,
                },
            }))
            .unwrap()
        })
        .collect();
    s.put_segments("talk", &segments).await.unwrap();
    s.put_boundaries("talk", &boundaries).await.unwrap();
    let label = "ConversationSegment";
    let s = hurt(s, &path, move |db| {
        // As Neo4j has it.
        let [first, next] = ["segment-0", "segment-1"].map(|id| node_of(db, label, "id", id));
        db.create_edge(first, next, "PRECEDES");
    })
    .await;
    let walk = s.causal_walk(label, "segment-0", 4).await.unwrap();
    let told: Vec<_> = walk
        .steps
        .iter()
        .map(|s| (s.depth, &*s.edge, &*s.label, &*s.id))
        .collect();
    let step = |depth, id| (depth, "PRECEDES", label, id);
    assert_eq!(told, [step(1, "segment-1"), step(2, "segment-2")]);
    let path = s
        .typed_path(label, "segment-0", label, "segment-2", 4)
        .await;
    assert_eq!(path.unwrap().edges, ["PRECEDES", "PRECEDES"]);
    let back = s
        .typed_path(label, "segment-2", label, "segment-0", 4)
        .await;
    assert!(back.unwrap().edges.is_empty());
}

/// The shapes come from a sample of the nodes, and from the labels that the engine knows at the ends of each
/// type; the types and their volumes are all of them.
#[tokio::test]
async fn the_shape_of_a_large_graph() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    let line: Vec<(usize, usize)> = (0..2500).map(|n| (n, n + 1)).collect();
    importing(&s, &c.project, &line).await;
    // A search document is on obrain too, but it is no part of the graph.
    let document = json!({"id": "one", "description": "one", "rationale": "", "agent": "", "timestamp": "", "tags": []});
    let document = serde_json::from_value(document).unwrap();
    s.recherche().index_decision(&document).await.unwrap();
    let before = s.schema_catalog().await.unwrap();
    assert!(!before.labels.iter().any(|l| l.starts_with("Recherche")));
    assert_eq!(before.volume("IMPORTS"), Some(2500 + 2));
    let shapes = before.shapes_of("IMPORTS");
    assert_eq!(shapes.len(), 1);
    assert_eq!((&*shapes[0].from, &*shapes[0].to), ("File", "File"));
    // A type that is on one node of thousands is known, with each label at its ends; one that is gone is not.
    // Among the many of one node, the types that few have are told, those that came first as the last.
    let s = hurt(s, &path, |db| {
        let files = db.store().nodes_by_label("File");
        db.create_edge(files[1], files[2], "RARE");
        let function = db.store().nodes_by_label("Function")[0];
        db.create_edge(files[1], function, "RARE");
        // A label that shares its own: the engine cannot tell it from the others that do.
        let feature = etiquettes::creer_avec(db, "FeatureGraph", vec![("name", "f".into())]);
        db.create_edge(files[1], feature, "RARE");
        let project = db.store().nodes_by_label("Project")[0];
        db.create_edge(project, files[1], "FIRST");
        for file in &files[..1000] {
            db.create_edge(project, *file, "MANY");
        }
        db.create_edge(project, files[1], "LAST");
    })
    .await;
    let shape = s.schema_catalog().await.unwrap();
    for of_the_project in ["FIRST", "MANY", "LAST"] {
        assert_eq!(shape.shapes_of(of_the_project).len(), 1, "{of_the_project}");
    }
    assert!(shape.has_edge("RARE"));
    assert_eq!(shape.volume("RARE"), Some(3));
    let rare = shape.shapes_of("RARE").into_iter();
    let rare: Vec<(&str, &str)> = rare.map(|s| (&*s.from, &*s.to)).collect();
    assert_eq!(
        rare,
        [
            ("File", "FeatureGraph"),
            ("File", "File"),
            ("File", "Function")
        ],
        "one file in three"
    );
    assert!(!shape.has_edge("SYNAPSE"));
}

/// A link that this backend keeps as a name is of the shape, once: drawn by an edge as well or not. Of a label that
/// has more nodes than the sample, it is counted in proportion.
#[tokio::test]
async fn a_link_that_is_kept_as_a_name_is_of_the_shape() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let (s, c) = written(&path).await;
    // One that a base that comes from Neo4j draws, one that nothing draws, one of a project that is gone.
    let talks =
        [&*c.project.slug, &c.project.slug, "gone"].map(|slug| a_session(Some(slug), "s", 1));
    for talk in &talks {
        s.create_chat_session(talk).await.unwrap();
    }
    let protocol = Protocol::new(Some(c.project.id), "p", Uuid::new_v4());
    s.upsert_protocol(&protocol).await.unwrap();
    let ids = [c.project.id, talks[0].id].map(|id| id.to_string());
    let s = hurt(s, &path, move |db| {
        let project = node_of(db, "Project", "id", &ids[0]);
        let talk = node_of(db, "ChatSession", "id", &ids[1]);
        db.create_edge(project, talk, "HAS_CHAT_SESSION");
        for n in 0..2500 {
            let alert = db.create_node(&["Alert"]);
            db.set_node_property(alert, "project_id", ids[0].clone().into());
            if n % 2 == 0 {
                db.create_edge(project, alert, "HAS_ALERT");
            }
        }
    })
    .await;
    let shape = s.schema_catalog().await.unwrap();
    for (kind, ends, count) in [
        ("HAS_CHAT_SESSION", ("Project", "ChatSession"), 2),
        ("BELONGS_TO", ("Protocol", "Project"), 1),
        ("HAS_ALERT", ("Project", "Alert"), 2500),
    ] {
        assert_eq!(shape.volume(kind), Some(count), "{kind}");
        let shapes = shape.shapes_of(kind).into_iter();
        let shapes: Vec<(&str, &str)> = shapes.map(|s| (&*s.from, &*s.to)).collect();
        assert_eq!(shapes, [ends], "{kind}");
    }
    assert!(!shape.has_edge("BELONGS_TO_SKILL"));
}

/// The only node of a label comes and goes while someone asks for the shape.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_shape_is_told_while_a_label_empties() {
    let dir = tempfile::tempdir().unwrap();
    let (s, c) = written(&dir.path().join("base")).await;
    let project = c.project.id.to_string();
    let rule = a_rule(&project, TopologyRuleType::MustNotImport, "ring/**");
    let come_and_go = async {
        for _ in 0..200 {
            s.create_topology_rule(&rule).await.unwrap();
            s.delete_topology_rule(&rule.id).await.unwrap();
        }
    };
    tokio::pin!(come_and_go);
    loop {
        tokio::select! {
            () = &mut come_and_go => break,
            shape = s.schema_catalog() => assert!(shape.unwrap().has_edge("IMPORTS")),
        }
    }
}
