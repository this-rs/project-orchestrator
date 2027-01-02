//! What is known of a project, in numbers; and of several projects together.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::BTreeMap;

use anyhow::Result;
use serde::Serialize;
use uuid::Uuid;

use crate::neo4j::models::{FileChurnScore, ProjectCounts};
use crate::neo4j::GraphStore;
use crate::protocol::ProtocolCategory;
use crate::skills::SkillStatus;

/// The files that change the most: those of a project, and those of several.
const HOTSPOTS: usize = 5;
const HOTSPOTS_TOGETHER: usize = 10;
/// The skills and the protocols that are read of a project.
const MOST: usize = 10_000;

#[derive(Debug, Clone, Default, Serialize)]
pub struct Overview {
    pub code: Code,
    pub knowledge: Knowledge,
    pub fabric: Fabric,
    pub neural: Neural,
    pub skills: Skills,
    pub behavioral: Behavioral,
    pub pm: Work,
    pub chat: Chat,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Code {
    pub files: usize,
    pub functions: usize,
    pub communities: usize,
    pub hotspots: Vec<Hotspot>,
    /// The files that nothing links to another.
    pub orphans: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Hotspot {
    pub path: String,
    pub churn_score: f64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Knowledge {
    pub notes: usize,
    pub decisions: usize,
    /// The notes to look at again.
    pub stale_count: usize,
    /// How many notes there are of each type.
    pub types_distribution: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Fabric {
    pub co_changed_pairs: usize,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Neural {
    pub active_synapses: i64,
    pub avg_energy: f64,
    pub weak_synapses_ratio: f64,
    pub dead_notes_count: i64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Skills {
    pub total: usize,
    pub active: usize,
    pub emerging: usize,
    pub avg_cohesion: f64,
    pub total_activations: i64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Behavioral {
    pub protocols: usize,
    pub states: i64,
    pub transitions: i64,
    pub system_protocols: usize,
    pub business_protocols: usize,
    /// Those that a skill brings.
    pub skill_linked: usize,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Work {
    pub plans: usize,
    pub tasks: u32,
    pub tasks_completed: u32,
    pub tasks_in_progress: u32,
    pub steps: usize,
    pub milestones: usize,
    pub releases: usize,
    /// From 0 to 1.
    pub completion_rate: f64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Chat {
    pub sessions: usize,
    pub total_messages: i64,
    pub total_cost_usd: f64,
    pub discussed_entity_count: usize,
}

/// What was read of a project, or of several: enough to say it, alone or with others. An average of averages would
/// count a project that holds nothing as much as another, and what is there for all the projects would be counted
/// once in each.
#[derive(Debug, Clone, Default)]
pub struct Known {
    counts: ProjectCounts,
    communities: usize,
    hotspots: Vec<Hotspot>,
    orphans: usize,
    co_changed: usize,
    synapses: i64,
    /// Of all the synapses: how strong, and how many are weak.
    strength: f64,
    weak: f64,
    dead_notes: i64,
    skills: BTreeMap<Uuid, (SkillStatus, f64, i64)>,
    protocols: BTreeMap<Uuid, (ProtocolCategory, bool)>,
    /// The states and the transitions of its own protocols, and of those that are for all.
    moves: [(i64, i64); 2],
}

impl Known {
    pub async fn read(store: &dyn GraphStore, project: Uuid) -> Result<Self> {
        // Those that are for all are counted with those of any project: here, of one that is none.
        let nobody = Uuid::nil();
        let (counts, communities, hotspots, orphans, co_changed, neurons) = tokio::try_join!(
            store.count_project(project),
            store.get_project_communities(project),
            store.get_top_hotspots(project, HOTSPOTS),
            store.count_orphan_files(project),
            store.count_co_change_pairs(project, 1),
            store.get_neural_metrics(project),
        )?;
        let ((skills, _), (protocols, _), for_all, with_its_own) = tokio::try_join!(
            store.list_skills(Some(project), None, MOST, 0),
            store.list_protocols(Some(project), None, MOST, 0),
            store.count_protocol_states_transitions(nobody),
            store.count_protocol_states_transitions(project),
        )?;
        let its_own = (with_its_own.0 - for_all.0, with_its_own.1 - for_all.1);
        let synapses = neurons.active_synapses;
        Ok(Self {
            counts,
            communities: communities.len(),
            hotspots: hotspots.into_iter().map(Hotspot::from).collect(),
            orphans: orphans as usize,
            co_changed: co_changed as usize,
            synapses,
            strength: neurons.avg_energy * synapses as f64,
            weak: neurons.weak_synapses_ratio * synapses as f64,
            dead_notes: neurons.dead_notes_count,
            skills: skills
                .into_iter()
                .map(|s| (s.id, (s.status, s.cohesion, s.activation_count)))
                .collect(),
            protocols: protocols
                .into_iter()
                .map(|p| (p.id, (p.protocol_category, p.skill_id.is_some())))
                .collect(),
            moves: [its_own, for_all],
        })
    }

    /// The two together.
    pub fn and(mut self, other: Self) -> Self {
        let (mine, its) = (&mut self.counts, other.counts);
        mine.files += its.files;
        mine.functions += its.functions;
        for (kind, count) in its.notes {
            *mine.notes.entry(kind).or_default() += count;
        }
        mine.to_review += its.to_review;
        mine.decisions += its.decisions;
        mine.plans += its.plans;
        mine.tasks.total += its.tasks.total;
        mine.tasks.completed += its.tasks.completed;
        mine.tasks.in_progress += its.tasks.in_progress;
        mine.steps += its.steps;
        mine.milestones += its.milestones;
        mine.releases += its.releases;
        mine.conversations += its.conversations;
        mine.messages += its.messages;
        mine.cost_usd += its.cost_usd;
        mine.discussed += its.discussed;
        self.communities += other.communities;
        self.hotspots.extend(other.hotspots);
        self.hotspots
            .sort_by(|a, b| b.churn_score.total_cmp(&a.churn_score));
        self.hotspots.truncate(HOTSPOTS_TOGETHER);
        self.orphans += other.orphans;
        self.co_changed += other.co_changed;
        self.synapses += other.synapses;
        self.strength += other.strength;
        self.weak += other.weak;
        self.dead_notes += other.dead_notes;
        self.skills.extend(other.skills);
        self.protocols.extend(other.protocols);
        let [(states, transitions), for_all] = other.moves;
        self.moves[0].0 += states;
        self.moves[0].1 += transitions;
        self.moves[1] = for_all;
        self
    }

    pub fn told(&self) -> Overview {
        let counts = &self.counts;
        let of = |part: f64, whole: f64| if whole > 0.0 { part / whole } else { 0.0 };
        let skills = |status| self.skills.values().filter(|s| s.0 == status).count();
        let protocols = |category| {
            let of_it = self.protocols.values().filter(|p| p.0 == category);
            of_it.count()
        };
        let synapses = self.synapses as f64;
        let cohesion: f64 = self.skills.values().map(|s| s.1).sum();
        let [its_own, for_all] = self.moves;
        Overview {
            code: Code {
                files: counts.files,
                functions: counts.functions,
                communities: self.communities,
                hotspots: self.hotspots.clone(),
                orphans: self.orphans,
            },
            knowledge: Knowledge {
                notes: counts.notes.values().sum(),
                decisions: counts.decisions,
                stale_count: counts.to_review,
                types_distribution: counts.notes.clone(),
            },
            fabric: Fabric {
                co_changed_pairs: self.co_changed,
            },
            neural: Neural {
                active_synapses: self.synapses,
                avg_energy: of(self.strength, synapses),
                weak_synapses_ratio: of(self.weak, synapses),
                dead_notes_count: self.dead_notes,
            },
            skills: Skills {
                total: self.skills.len(),
                active: skills(SkillStatus::Active),
                emerging: skills(SkillStatus::Emerging),
                avg_cohesion: of(cohesion, self.skills.len() as f64),
                total_activations: self.skills.values().map(|s| s.2).sum(),
            },
            behavioral: Behavioral {
                protocols: self.protocols.len(),
                states: its_own.0 + for_all.0,
                transitions: its_own.1 + for_all.1,
                system_protocols: protocols(ProtocolCategory::System),
                business_protocols: protocols(ProtocolCategory::Business),
                skill_linked: self.protocols.values().filter(|p| p.1).count(),
            },
            pm: Work {
                plans: counts.plans,
                tasks: counts.tasks.total,
                tasks_completed: counts.tasks.completed,
                tasks_in_progress: counts.tasks.in_progress,
                steps: counts.steps,
                milestones: counts.milestones,
                releases: counts.releases,
                completion_rate: of(counts.tasks.completed.into(), counts.tasks.total.into()),
            },
            chat: Chat {
                sessions: counts.conversations,
                total_messages: counts.messages,
                total_cost_usd: counts.cost_usd,
                discussed_entity_count: counts.discussed,
            },
        }
    }
}

impl From<FileChurnScore> for Hotspot {
    fn from(file: FileChurnScore) -> Self {
        Self {
            path: file.path,
            churn_score: file.churn_score,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neo4j::models::TaskCounts;

    fn hotspots(files: &[(&str, f64)]) -> Vec<Hotspot> {
        let hotspot = |(path, churn_score): &(&str, f64)| Hotspot {
            path: path.to_string(),
            churn_score: *churn_score,
        };
        files.iter().map(hotspot).collect()
    }

    /// Each project weighs what it holds, and what is there for all of them is counted once.
    #[test]
    fn several_projects_are_known_together() {
        let [shared, own] = [Uuid::new_v4(), Uuid::new_v4()];
        let with = |notes: &[(&str, usize)], done, tasks| ProjectCounts {
            files: 2,
            notes: notes
                .iter()
                .map(|(kind, n)| (kind.to_string(), *n))
                .collect(),
            to_review: 1,
            tasks: TaskCounts {
                completed: done,
                total: tasks,
                ..Default::default()
            },
            cost_usd: 0.5,
            ..Default::default()
        };
        let first = Known {
            counts: with(&[("tip", 1)], 1, 1),
            hotspots: hotspots(&[("a", 0.9), ("b", 0.1)]),
            orphans: 1,
            co_changed: 2,
            synapses: 1,
            strength: 0.9,
            skills: [(shared, (SkillStatus::Active, 0.6, 5))].into(),
            protocols: [(shared, (ProtocolCategory::System, true))].into(),
            moves: [(2, 1), (5, 4)],
            ..Default::default()
        };
        let second = Known {
            counts: with(&[("tip", 1), ("gotcha", 2)], 0, 3),
            hotspots: hotspots(&[("c", 0.5)]),
            communities: 3,
            synapses: 3,
            strength: 0.3,
            weak: 3.0,
            dead_notes: 1,
            skills: [
                (shared, (SkillStatus::Active, 0.6, 5)),
                (own, (SkillStatus::Emerging, 0.0, 1)),
            ]
            .into(),
            protocols: [(shared, (ProtocolCategory::System, true))].into(),
            moves: [(1, 0), (5, 4)],
            ..Default::default()
        };
        let known = Known::default().and(first).and(second).told();
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} is not {b}");
        near(known.neural.avg_energy, 0.3);
        near(known.neural.weak_synapses_ratio, 0.75);
        near(known.skills.avg_cohesion, 0.3);
        near(known.pm.completion_rate, 0.25);
        near(known.chat.total_cost_usd, 1.0);
        let skills = (
            known.skills.total,
            known.skills.active,
            known.skills.emerging,
        );
        assert_eq!((skills, known.skills.total_activations), ((2, 1, 1), 6));
        let behavioral = known.behavioral;
        assert_eq!((behavioral.states, behavioral.transitions), (8, 5));
        assert_eq!((behavioral.protocols, behavioral.skill_linked), (1, 1));
        let paths: Vec<_> = known.code.hotspots.iter().map(|h| &*h.path).collect();
        assert_eq!(paths, ["a", "c", "b"]);
        let code = (known.code.files, known.code.orphans, known.code.communities);
        assert_eq!((code, known.fabric.co_changed_pairs), ((4, 1, 3), 2));
        let types = serde_json::json!(known.knowledge.types_distribution);
        assert_eq!(types, serde_json::json!({"tip": 2, "gotcha": 2}));
        assert_eq!((known.knowledge.notes, known.knowledge.stale_count), (4, 2));
    }
}
