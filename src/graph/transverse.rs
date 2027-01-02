//! What belongs to no project: the notes, the skills and the protocols that are there for all of them, and the projects
//! where these skills serve.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::Result;
use serde::Serialize;
use serde_json::json;
use uuid::Uuid;

use super::drawing::{each, Layer, Node};
use crate::neo4j::GraphStore;
use crate::notes::{NoteFilters, NoteStatus};

const NOTES: i64 = 5_000;
const SKILLS: usize = 200;
const PROTOCOLS: usize = 200;
/// The notes of a skill whose links are read: one can hold hundreds.
const NOTES_OF_A_SKILL: usize = 50;
/// The notes of a skill that reach a project, for it to be said that it serves there. Measured on a real base: 18, 13,
/// 10, 6, 4, 3, then ones.
const ENOUGH: usize = 3;

#[derive(Debug, Clone, Serialize)]
pub struct TransverseGraph {
    pub nodes: Vec<Node>,
    pub carriers: Vec<Carrier>,
    pub total: usize,
}

/// A project where a skill of nobody serves: notes of the skill are linked to notes of the project.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Carrier {
    pub skill_id: Uuid,
    pub project_id: Uuid,
    /// The notes of the skill that reach the project.
    pub notes: usize,
    /// How strong their links are, on average.
    pub weight: f64,
}

pub async fn read(store: &dyn GraphStore) -> Result<TransverseGraph> {
    let of_nobody = NoteFilters {
        status: Some(vec![NoteStatus::Active]),
        global_only: Some(true),
        limit: Some(NOTES),
        ..Default::default()
    };
    let (notes, _) = store.list_notes(None, None, &of_nobody).await?;
    let (skills, _) = store.list_skills(None, None, SKILLS, 0).await?;
    let (protocols, _) = store.list_protocols(None, None, PROTOCOLS, 0).await?;

    // Every link of these skills, then the project at the other end: a note is read once, however many reach it.
    let members = each(skills.iter().map(|s| store.get_skill_members(s.id))).await?;
    let members = skills.iter().zip(&members).flat_map(|(skill, (notes, _))| {
        let read = notes.iter().take(NOTES_OF_A_SKILL);
        read.map(|note| (skill.id, note.id))
    });
    let members: Vec<(Uuid, Uuid)> = members.collect();
    let links = each(members.iter().map(|(_, note)| store.get_synapses(*note))).await?;
    let ends: HashSet<Uuid> = links.iter().flatten().map(|(end, _)| *end).collect();
    let ends = each(ends.iter().map(|end| store.get_note(*end))).await?;
    let ends = ends.into_iter().flatten();
    let project_of: HashMap<Uuid, Uuid> =
        ends.filter_map(|n| Some((n.id, n.project_id?))).collect();

    let mut reached: BTreeMap<(Uuid, Uuid), (HashSet<Uuid>, Vec<f64>)> = BTreeMap::new();
    for ((skill, note), links) in members.iter().zip(links) {
        for (end, weight) in links {
            if let Some(project) = project_of.get(&end) {
                let (notes, weights) = reached.entry((*skill, *project)).or_default();
                notes.insert(*note);
                weights.push(weight);
            }
        }
    }
    let enough = reached
        .into_iter()
        .filter(|(_, (notes, _))| notes.len() >= ENOUGH);
    let carriers = enough.map(|((skill_id, project_id), (notes, weights))| Carrier {
        skill_id,
        project_id,
        notes: notes.len(),
        weight: weights.iter().sum::<f64>() / weights.len() as f64,
    });

    let node = |layer, kind: &str, id: Uuid, label: String, mut says: serde_json::Value| {
        says["scope"] = "global".into();
        Node {
            id: id.to_string(),
            kind: kind.to_string(),
            label,
            layer,
            attributes: says,
            at: None,
        }
    };
    let notes = notes.iter().map(|note| {
        let says = json!({"note_type": note.note_type.to_string()});
        node(Layer::Knowledge, "note", note.id, note.graph_label(), says)
    });
    let skills = skills.iter().map(|skill| {
        let says = json!({"status": format!("{:?}", skill.status).to_lowercase()});
        node(Layer::Skills, "skill", skill.id, skill.name.clone(), says)
    });
    let protocols = protocols.iter().map(|protocol| {
        let (kind, name) = ("protocol", protocol.name.clone());
        node(Layer::Behavioral, kind, protocol.id, name, json!({}))
    });
    let nodes: Vec<Node> = notes.chain(skills).chain(protocols).collect();
    Ok(TransverseGraph {
        total: nodes.len(),
        nodes,
        carriers: carriers.collect(),
    })
}
