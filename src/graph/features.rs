//! What is measured of a feature graph: how it holds together, what it shares with another, and what a
//! build of one leaves out. One implementation for every store: a store reads its graph, and hands over
//! what it read.

use std::collections::{BTreeSet, HashMap};

use crate::neo4j::models::{
    FeatureGraphComparison, FeatureGraphComparisonSide, FeatureGraphDetail, FeatureGraphEntity,
    FeatureGraphOverlap, FeatureGraphStatistics,
};

/// The traits that nearly every type implements: they say nothing of a feature.
const COMMON_TRAITS: &[&str] = &[
    // std
    "Debug",
    "Display",
    "Clone",
    "Copy",
    "Default",
    "PartialEq",
    "Eq",
    "PartialOrd",
    "Ord",
    "Hash",
    "From",
    "Into",
    "TryFrom",
    "TryInto",
    "AsRef",
    "AsMut",
    "Deref",
    "DerefMut",
    "Drop",
    "Send",
    "Sync",
    "Sized",
    // serde
    "Serialize",
    "Deserialize",
    "Serializer",
    "Deserializer",
    // tokio / async
    "AsyncRead",
    "AsyncWrite",
    "AsyncSeek",
    "AsyncBufRead",
    "Error",
    "Future",
    "Stream",
];

/// Whether a trait is one that nearly every type implements.
pub fn is_common_trait(name: &str) -> bool {
    COMMON_TRAITS.contains(&name)
}

/// Whether a build follows this relation: it follows them all when it was asked for none.
pub fn follows(asked: Option<&[String]>, relation: &str) -> bool {
    asked.is_none_or(|asked| asked.iter().any(|r| r.eq_ignore_ascii_case(relation)))
}

/// The edges between what a feature graph includes and the rest of the code.
#[derive(Debug, Default)]
pub struct Border {
    edges: usize,
    entered: BTreeSet<String>,
    left: BTreeSet<String>,
}

impl Border {
    /// One edge, by its end in the graph: `outgoing` when it leaves from there.
    pub fn cross(&mut self, entity: String, outgoing: bool) {
        self.edges += 1;
        let side = match outgoing {
            true => &mut self.left,
            false => &mut self.entered,
        };
        side.insert(entity);
    }
}

fn count_by<'a>(values: impl Iterator<Item = &'a String>) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    for value in values {
        *counts.entry(value.clone()).or_default() += 1;
    }
    counts
}

/// The statistics of a feature graph.
pub fn statistics(detail: FeatureGraphDetail, border: Border) -> FeatureGraphStatistics {
    let FeatureGraphDetail {
        graph,
        entities,
        relations,
    } = detail;
    let count = entities.len();
    let pairs = (count * count.saturating_sub(1) / 2).max(1);
    let edges = relations.len() + border.edges;
    let scores: Vec<f64> = entities.iter().filter_map(|e| e.importance_score).collect();
    FeatureGraphStatistics {
        id: graph.id,
        name: graph.name,
        entity_count: count,
        entity_breakdown: count_by(entities.iter().map(|e| &e.entity_type)),
        role_breakdown: count_by(entities.iter().filter_map(|e| e.role.as_ref())),
        internal_edge_count: relations.len(),
        external_edge_count: border.edges,
        cohesion: relations.len() as f64 / pairs as f64,
        coupling: match edges {
            0 => 0.0,
            edges => border.edges as f64 / edges as f64,
        },
        avg_importance: match scores.len() {
            0 => None,
            n => Some(scores.iter().sum::<f64>() / n as f64),
        },
        entry_points: border.entered.into_iter().collect(),
        exit_points: border.left.into_iter().collect(),
    }
}

/// What designates an entity, whatever graph includes it.
type Key<'a> = (&'a str, &'a str);

fn key(entity: &FeatureGraphEntity) -> Key<'_> {
    (&entity.entity_type, &entity.entity_id)
}

fn keys(detail: &FeatureGraphDetail) -> BTreeSet<Key<'_>> {
    detail.entities.iter().map(key).collect()
}

/// What two feature graphs share, and what each has alone.
pub fn comparison(a: &FeatureGraphDetail, b: &FeatureGraphDetail) -> FeatureGraphComparison {
    let (of_a, of_b) = (keys(a), keys(b));
    let of = |detail: &FeatureGraphDetail, other: &BTreeSet<Key<'_>>, shared: bool| {
        let entities = detail.entities.iter();
        let kept = entities.filter(|e| other.contains(&key(e)) == shared);
        kept.cloned().collect::<Vec<_>>()
    };
    let side = |detail: &FeatureGraphDetail| FeatureGraphComparisonSide {
        id: detail.graph.id,
        name: detail.graph.name.clone(),
        entity_count: detail.entities.len(),
    };
    let shared = of_a.intersection(&of_b).count();
    let union = of_a.len() + of_b.len() - shared;
    FeatureGraphComparison {
        graph_a: side(a),
        graph_b: side(b),
        shared_entities: of(a, &of_b, true),
        unique_to_a: of(a, &of_b, false),
        unique_to_b: of(b, &of_a, false),
        similarity: match union {
            0 => 0.0,
            union => shared as f64 / union as f64,
        },
    }
}

/// Those of these graphs that share with the first one at least this part of the smaller of the two:
/// the closest first, then in the order given.
pub fn overlaps(
    reference: &FeatureGraphDetail,
    others: &[FeatureGraphDetail],
    at_least: f64,
) -> Vec<FeatureGraphOverlap> {
    let of_reference = keys(reference);
    let overlap = |other: &FeatureGraphDetail| {
        let of_other = keys(other);
        let shared: Vec<String> = of_reference
            .intersection(&of_other)
            .map(|(kind, id)| format!("{kind}:{id}"))
            .collect();
        let smaller = of_reference.len().min(of_other.len());
        let overlap_ratio = shared.len() as f64 / smaller as f64;
        (!shared.is_empty() && overlap_ratio >= at_least).then(|| FeatureGraphOverlap {
            id: other.graph.id,
            name: other.graph.name.clone(),
            entity_count: of_other.len(),
            shared_count: shared.len(),
            shared_entities: shared,
            overlap_ratio,
        })
    };
    let others = others.iter().filter(|o| o.graph.id != reference.graph.id);
    let mut overlaps: Vec<_> = others.filter_map(overlap).collect();
    overlaps.sort_by(|a, b| b.overlap_ratio.total_cmp(&a.overlap_ratio));
    overlaps
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neo4j::models::{FeatureGraphNode, FeatureGraphRelation};
    use chrono::Utc;
    use uuid::Uuid;

    fn a_graph(name: &str, entities: &[(&str, &str, Option<&str>)]) -> FeatureGraphDetail {
        let entity = |(kind, id, role): &(&str, &str, Option<&str>)| FeatureGraphEntity {
            entity_type: kind.to_string(),
            entity_id: id.to_string(),
            role: role.map(str::to_string),
            ..Default::default()
        };
        FeatureGraphDetail {
            graph: FeatureGraphNode {
                id: Uuid::new_v4(),
                name: name.into(),
                description: None,
                project_id: Uuid::new_v4(),
                created_at: Utc::now(),
                updated_at: Utc::now(),
                entity_count: None,
                entry_function: None,
                build_depth: None,
                include_relations: None,
                filter_community: None,
            },
            entities: entities.iter().map(entity).collect(),
            relations: vec![],
        }
    }

    #[test]
    fn a_graph_that_includes_nothing_measures_nothing() {
        let stats = statistics(a_graph("empty", &[]), Border::default());
        assert_eq!((stats.entity_count, stats.cohesion), (0, 0.0));
        assert_eq!((stats.coupling, stats.avg_importance), (0.0, None));
    }

    #[test]
    fn the_statistics_count_what_is_inside_and_what_crosses_the_border() {
        let mut graph = a_graph(
            "g",
            &[
                ("Function", "start", Some("entry_point")),
                ("Function", "stop", Some("core_logic")),
                ("File", "a.rs", None),
            ],
        );
        graph.entities[0].importance_score = Some(1.0);
        graph.entities[1].importance_score = Some(0.5);
        graph.relations = vec![FeatureGraphRelation {
            source_type: "Function".into(),
            source_id: "start".into(),
            target_type: "Function".into(),
            target_id: "stop".into(),
            relation_type: "CALLS".into(),
        }];
        let mut border = Border::default();
        border.cross("stop".into(), true);
        border.cross("stop".into(), true);
        border.cross("start".into(), false);
        let stats = statistics(graph, border);
        assert_eq!(stats.entity_breakdown["Function"], 2);
        assert_eq!(stats.role_breakdown.len(), 2);
        assert_eq!(
            (stats.internal_edge_count, stats.external_edge_count),
            (1, 3)
        );
        assert_eq!((stats.cohesion, stats.coupling), (1.0 / 3.0, 0.75));
        assert_eq!(stats.avg_importance, Some(0.75));
        assert_eq!(
            (stats.entry_points, stats.exit_points),
            (vec!["start".into()], vec!["stop".into()])
        );
    }

    #[test]
    fn a_name_is_shared_with_its_kind() {
        let a = a_graph("a", &[("Function", "x", None), ("Struct", "y", None)]);
        let b = a_graph("b", &[("Struct", "x", None), ("Struct", "y", None)]);
        let compared = comparison(&a, &b);
        assert_eq!(compared.shared_entities.len(), 1);
        assert_eq!(compared.shared_entities[0].entity_id, "y");
        assert_eq!(
            (compared.unique_to_a.len(), compared.unique_to_b.len()),
            (1, 1)
        );
        assert_eq!(compared.similarity, 1.0 / 3.0);
    }

    #[test]
    fn the_overlap_is_a_part_of_the_smaller_graph() {
        let graph = |name, ids: &[&'static str]| {
            let entities: Vec<_> = ids.iter().map(|id| ("Function", *id, None)).collect();
            a_graph(name, &entities)
        };
        let reference = graph("reference", &["a", "b", "c", "d"]);
        let others = [
            graph("half", &["a", "x"]),
            graph("whole", &["b"]),
            graph("nothing", &["y"]),
            graph("empty", &[]),
            reference.clone(),
        ];
        let named = |at_least| {
            let found = overlaps(&reference, &others, at_least).into_iter();
            found.map(|o| (o.name, o.overlap_ratio)).collect::<Vec<_>>()
        };
        assert_eq!(named(0.0), [("whole".into(), 1.0), ("half".into(), 0.5)]);
        assert_eq!(named(0.6), [("whole".into(), 1.0)]);
    }

    #[test]
    fn a_build_follows_what_it_was_asked_for() {
        assert!(follows(None, "imports"));
        let asked = ["IMPORTS".to_string()];
        assert!(follows(Some(&asked), "imports"));
        assert!(!follows(Some(&asked), "implements_for"));
        assert!(!follows(Some(&[]), "imports"));
        assert!(is_common_trait("Clone") && !is_common_trait("GraphStore"));
    }
}
