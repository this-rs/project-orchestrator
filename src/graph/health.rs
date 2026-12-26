//! How a project goes, in figures: the balance of what is written of it (homeostasis), the drift of its
//! files away from the others of their community, the help that its tasks need, what couples it to
//! another. One implementation for every store: a store counts what it holds, and hands it over.

use std::collections::BTreeMap;

use chrono::Utc;

use crate::neo4j::models::{
    AuditGapsReport, CommunityIdentity, CouplingSignals, HomeostasisRatio, HomeostasisReport,
    HomeostasisSeverity, ScaffoldingLevel, StructuralDrift, StructuralDriftReport,
};

/// What is counted of a project.
#[derive(Debug, Clone, Default)]
pub struct Balance {
    pub files: i64,
    /// The active ones.
    pub notes: i64,
    /// The files that a decision affects.
    pub files_with_decisions: i64,
    /// The decisions of its tasks.
    pub decisions: i64,
    /// The synapses that leave its notes, but the faintest.
    pub synapses: i64,
    /// The files that change more than half as much as the one that changes the most.
    pub hotspots: i64,
    /// Those of them that an active note is linked to.
    pub covered_hotspots: i64,
    /// The notes and the decisions that left a scar.
    pub scarred: i64,
}

/// How many the audit shows of the notes, of the decisions, of the commits and of the skills that nothing is linked to.
pub const SHOWN_ALONE: [usize; 4] = [100, 100, 100, 50];

/// What nothing is linked to in a project, each with its identifier and its text: its notes, its decisions, its
/// commits, its skills.
pub fn gaps(alone: [Vec<(String, String)>; 4]) -> AuditGapsReport {
    let mut most = SHOWN_ALONE.into_iter();
    AuditGapsReport::of(alone.map(|mut alone| {
        alone.sort();
        let cut = |text: &str, at| text.chars().take(at).collect::<String>();
        let line = |(id, text): &(String, String)| format!("{} — {}", cut(id, 8), cut(text, 80));
        let first = alone.iter().take(most.next().unwrap_or(0));
        (alone.len(), first.map(line).collect())
    }))
}

fn part(of: i64, among: i64, without: f64) -> f64 {
    match among > 0 {
        true => of as f64 / among as f64,
        false => without,
    }
}

/// How far each of five ratios is from the range where it is healthy, and what to do about it. `ranges`
/// takes the place of the usual ones, by name of ratio.
pub fn homeostasis(of: &Balance, ranges: Option<&[(String, f64, f64)]>) -> HomeostasisReport {
    let measured = [
        ("note_density", part(of.notes, of.files, 0.0), (0.3, 2.0)),
        (
            "decision_coverage",
            part(of.files_with_decisions, of.files, 0.0),
            (0.1, 0.8),
        ),
        (
            "synapse_health",
            part(of.synapses, of.notes, 0.0),
            (0.2, 3.0),
        ),
        // Nothing that changes much: nothing to cover.
        (
            "churn_balance",
            part(of.covered_hotspots, of.hotspots, 1.0),
            (0.3, 1.0),
        ),
        (
            "scar_load",
            part(of.scarred, of.notes + of.decisions, 0.0),
            (0.0, 0.15),
        ),
    ];
    let ratio = |(name, value, usual): (&str, f64, (f64, f64))| {
        let asked = ranges.into_iter().flatten().find(|(n, ..)| n == name);
        let (min, max) = asked.map_or(usual, |(_, min, max)| (*min, *max));
        ratio(name, value, min, max)
    };
    let ratios: Vec<HomeostasisRatio> = measured.into_iter().map(ratio).collect();
    let distances = ratios.iter().map(|r| r.distance_to_equilibrium);
    HomeostasisReport {
        pain_score: (distances.sum::<f64>() / ratios.len() as f64).clamp(0.0, 1.0),
        recommendations: ratios
            .iter()
            .filter_map(|r| r.recommendation.clone())
            .collect(),
        ratios,
        total_notes_count: of.notes,
    }
}

fn ratio(name: &str, value: f64, min: f64, max: f64) -> HomeostasisRatio {
    let distance = if value < min {
        (min - value) / min.max(0.01)
    } else if value > max {
        (value - max) / max.max(0.01)
    } else {
        0.0
    };
    let distance = distance.clamp(0.0, 2.0);
    let severity = match distance {
        0.0 => HomeostasisSeverity::Ok,
        d if d < 0.5 => HomeostasisSeverity::Warning,
        _ => HomeostasisSeverity::Critical,
    };
    let below = value < min;
    let (part, least, most) = (value * 100.0, min * 100.0, max * 100.0);
    let recommendation = match name {
        _ if distance == 0.0 => None,
        "note_density" if below => Some(format!(
            "Knowledge gap: only {value:.2} notes/file (target ≥ {min:.1}). Add notes to \
             under-documented files."
        )),
        "note_density" => Some(format!(
            "Over-documentation: {value:.2} notes/file (target ≤ {max:.1}). Consider consolidating \
             redundant notes."
        )),
        "decision_coverage" if below => Some(format!(
            "Low decision coverage: {part:.0}% of files have architectural decisions (target ≥ \
             {least:.0}%). Add AFFECTS links to decisions."
        )),
        "decision_coverage" => Some(format!(
            "High decision coverage: {part:.0}% (target ≤ {most:.0}%). Some decisions may be too granular."
        )),
        "synapse_health" if below => Some(format!(
            "Weak neural network: {value:.2} synapses/note (target ≥ {min:.1}). Run reinforce_neurons \
             on related notes."
        )),
        "synapse_health" => Some(format!(
            "Dense neural network: {value:.2} synapses/note (target ≤ {max:.1}). Run decay_synapses to \
             prune weak links."
        )),
        "churn_balance" if below => Some(format!(
            "Hotspot blind spots: only {part:.0}% of frequently-changed files have notes (target ≥ \
             {least:.0}%). Prioritize documenting hotspots."
        )),
        "scar_load" => Some(format!(
            "High scar load: {part:.1}% of nodes are scarred (target ≤ {most:.0}%). Run heal_scars on \
             resolved issues."
        )),
        // Hotspots cannot be covered too much.
        _ => None,
    };
    HomeostasisRatio {
        name: name.to_string(),
        value,
        target_range: (min, max),
        distance_to_equilibrium: distance,
        severity,
        recommendation,
    }
}

/// What the analysis of the code says of a file: the shape of its surroundings, and its community.
#[derive(Debug, Clone)]
pub struct Identity {
    pub path: String,
    pub fingerprint: Vec<f64>,
    pub community_id: i64,
    pub community_label: Option<String>,
}

/// How far each file is from the mean of its community: the furthest first, then the least path. The
/// communities by identifier.
pub fn drift(
    files: &[Identity],
    warning: Option<f64>,
    critical: Option<f64>,
) -> StructuralDriftReport {
    let (warning, critical) = (warning.unwrap_or(1.5), critical.unwrap_or(3.0));
    let mut members: BTreeMap<i64, Vec<&Identity>> = BTreeMap::new();
    for file in files {
        members.entry(file.community_id).or_default().push(file);
    }
    let last_computed = Utc::now();
    let mut centroids: BTreeMap<i64, CommunityIdentity> = BTreeMap::new();
    for (community_id, members) in members {
        let mut centroid = vec![0.0; members[0].fingerprint.len()];
        for member in &members {
            for (sum, value) in centroid.iter_mut().zip(&member.fingerprint) {
                *sum += value;
            }
        }
        for sum in &mut centroid {
            *sum /= members.len() as f64;
        }
        let label = members.iter().find_map(|m| m.community_label.clone());
        let community = CommunityIdentity {
            community_id,
            community_label: label.unwrap_or_else(|| format!("Community {community_id}")),
            centroid,
            member_count: members.len(),
            last_computed,
        };
        centroids.insert(community_id, community);
    }
    let of_file = |file: &Identity| {
        let community = &centroids[&file.community_id];
        let gaps = file.fingerprint.iter().zip(&community.centroid);
        let distance = gaps.map(|(x, y)| (x - y).powi(2)).sum::<f64>().sqrt();
        let id = file.community_id;
        let (severity, suggestion) = if distance >= critical {
            let suggestion = format!(
                "File has drifted significantly from Community {id} identity (distance: {distance:.2}). \
                 Consider migrating to a structurally closer community."
            );
            (HomeostasisSeverity::Critical, Some(suggestion))
        } else if distance >= warning {
            let suggestion = format!(
                "Moderate structural drift from Community {id} (distance: {distance:.2}). Monitor for \
                 further divergence."
            );
            (HomeostasisSeverity::Warning, Some(suggestion))
        } else {
            (HomeostasisSeverity::Ok, None)
        };
        StructuralDrift {
            file_path: file.path.clone(),
            community_id: id,
            community_label: community.community_label.clone(),
            drift_distance: distance,
            severity,
            suggestion,
        }
    };
    let mut drifting: Vec<StructuralDrift> = files.iter().map(of_file).collect();
    drifting.sort_by(|a, b| {
        let by_distance = b.drift_distance.total_cmp(&a.drift_distance);
        by_distance.then_with(|| a.file_path.cmp(&b.file_path))
    });
    let of = |severity: HomeostasisSeverity| {
        let of_severity = drifting.iter().filter(|d| d.severity == severity);
        of_severity.count()
    };
    let total: f64 = drifting.iter().map(|d| d.drift_distance).sum();
    StructuralDriftReport {
        mean_drift: match drifting.len() {
            0 => 0.0,
            n => total / n as f64,
        },
        warning_count: of(HomeostasisSeverity::Warning),
        critical_count: of(HomeostasisSeverity::Critical),
        drifting_files: drifting,
        centroids: centroids.into_values().collect(),
    }
}

/// How many lines make a function long.
pub const LONG_FUNCTION: i64 = 100;

/// How healthy the code of a project is, from 1 down to 0: the more functions are too long, and the more
/// files nothing is linked to, the less it is.
pub fn code_health(long_functions: i64, orphan_files: i64) -> f64 {
    1.0 / (1.0 + long_functions as f64 * 0.1 + orphan_files as f64 * 0.05)
}

/// How the last tasks of a project went, and in what state it is.
#[derive(Debug, Clone, Default)]
pub struct Experience {
    /// The last tasks that ended, well or not.
    pub ended: i64,
    pub completed: i64,
    /// The mean frustration of these.
    pub frustration: f64,
    /// The mean scar of the active notes.
    pub scars: f64,
    /// How far the project is from its balance ([`homeostasis`]).
    pub pain: f64,
}

/// How much a task of this project is to be broken down: the more its tasks fail, the more it is.
/// `forced` takes the place of what the figures say.
pub fn scaffolding(of: &Experience, forced: Option<u8>) -> ScaffoldingLevel {
    let success = part(of.completed, of.ended, 1.0);
    let competence_score = (success * 0.5
        + (1.0 - of.frustration) * 0.2
        + (1.0 - of.scars) * 0.15
        + (1.0 - of.pain) * 0.15)
        .clamp(0.0, 1.0);
    let steps = [0.9, 0.75, 0.5, 0.3];
    let reached = steps.iter().position(|step| competence_score >= *step);
    let level = forced.unwrap_or(reached.map_or(0, |step| 4 - step as u8));
    let (level, label, recommended_steps) = level_info(level.min(4));
    ScaffoldingLevel {
        level,
        label,
        recommended_steps,
        task_success_rate: success,
        avg_frustration: of.frustration,
        scar_density: of.scars,
        homeostasis_pain: of.pain,
        competence_score,
        is_overridden: forced.is_some(),
        tasks_analyzed: of.ended,
    }
}

/// What a level of help is called, and how many steps it recommends.
pub fn level_info(level: u8) -> (u8, String, String) {
    match level {
        0 => (
            0,
            "L0 — Reflexe".to_string(),
            "5+ steps détaillés avec snippets".to_string(),
        ),
        1 => (
            1,
            "L1 — Associatif".to_string(),
            "3-4 steps guidés".to_string(),
        ),
        2 => (
            2,
            "L2 — Contextuel".to_string(),
            "3-4 steps standard".to_string(),
        ),
        3 => (
            3,
            "L3 — Stratégique".to_string(),
            "2 steps, autonomie élevée".to_string(),
        ),
        _ => (
            4,
            "L4 — Méta-cognitif".to_string(),
            "1 step abstrait, libre décomposition".to_string(),
        ),
    }
}

/// How strongly two projects are coupled, from 0 to 1.
pub fn coupling_strength(signals: &CouplingSignals) -> f64 {
    let up_to = |count: usize, many: f64| (count as f64 / many).min(1.0);
    let strength = 0.35 * up_to(signals.structural_twins, 20.0)
        + 0.25 * up_to(signals.imported_skills, 10.0)
        + 0.20 * up_to(signals.shared_notes, 50.0)
        + 0.20 * signals.tag_overlap;
    strength.clamp(0.0, 1.0)
}

/// How much these weights differ from one another: 0 for fewer than two.
pub fn variance(weights: &[f64]) -> f64 {
    if weights.len() < 2 {
        return 0.0;
    }
    let count = weights.len() as f64;
    let mean = weights.iter().sum::<f64>() / count;
    weights.iter().map(|w| (w - mean).powi(2)).sum::<f64>() / count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_project_is_measured_against_its_healthy_ranges() {
        let balance = Balance {
            files: 10,
            notes: 10,
            files_with_decisions: 5,
            decisions: 10,
            synapses: 10,
            hotspots: 0,
            covered_hotspots: 0,
            scarred: 0,
        };
        let healthy = homeostasis(&balance, None);
        assert_eq!((healthy.pain_score, healthy.total_notes_count), (0.0, 10));
        assert!(healthy.recommendations.is_empty());
        let names: Vec<_> = healthy.ratios.iter().map(|r| r.name.as_str()).collect();
        let expected = [
            "note_density",
            "decision_coverage",
            "synapse_health",
            "churn_balance",
            "scar_load",
        ];
        assert_eq!(names, expected);

        // Nothing written: three ratios as far below their range as can be, and nothing scarred.
        let empty = homeostasis(
            &Balance {
                files: 10,
                ..Default::default()
            },
            None,
        );
        assert_eq!(empty.recommendations.len(), 3);
        assert!((empty.pain_score - 3.0 / 5.0).abs() < 1e-9);
        let strict = [("note_density".to_string(), 5.0, 6.0)];
        let asked = homeostasis(&balance, Some(&strict));
        assert_eq!(asked.ratios[0].target_range, (5.0, 6.0));
        assert_eq!(asked.ratios[0].severity, HomeostasisSeverity::Critical);
        assert_eq!(asked.ratios[1].severity, HomeostasisSeverity::Ok);
        let scarred = Balance {
            scarred: 4,
            ..balance
        };
        let scar = &homeostasis(&scarred, None).ratios[4];
        assert_eq!(
            (scar.value, scar.severity.clone()),
            (0.2, HomeostasisSeverity::Warning)
        );
    }

    #[test]
    fn a_file_drifts_from_the_mean_of_its_community() {
        let file = |path: &str, at: f64, community_id: i64| Identity {
            path: path.into(),
            fingerprint: vec![at, 0.0],
            community_id,
            community_label: (community_id == 1).then(|| "one".to_string()),
        };
        let files = [
            file("a", 0.0, 1),
            file("b", 0.0, 1),
            file("c", 6.0, 1),
            file("d", 9.0, 2),
        ];
        let report = drift(&files, None, None);
        let told: Vec<_> = report
            .drifting_files
            .iter()
            .map(|d| (d.file_path.as_str(), d.drift_distance))
            .collect();
        assert_eq!(told, [("c", 4.0), ("a", 2.0), ("b", 2.0), ("d", 0.0)]);
        assert_eq!((report.critical_count, report.warning_count), (1, 2));
        assert_eq!(report.mean_drift, 2.0);
        let communities: Vec<_> = report
            .centroids
            .iter()
            .map(|c| (c.community_id, c.community_label.as_str(), c.member_count))
            .collect();
        assert_eq!(communities, [(1, "one", 3), (2, "Community 2", 1)]);
        assert_eq!(report.centroids[0].centroid, [2.0, 0.0]);
        let lax = drift(&files, Some(3.0), Some(5.0));
        assert_eq!((lax.critical_count, lax.warning_count), (0, 1));
        assert!(drift(&[], None, None).centroids.is_empty());
    }

    #[test]
    fn the_more_the_tasks_fail_the_more_they_are_broken_down() {
        let level = |completed, frustration, scars, pain, forced| {
            let of = Experience {
                ended: 10,
                completed,
                frustration,
                scars,
                pain,
            };
            let told = scaffolding(&of, forced);
            (told.level, told.is_overridden)
        };
        assert_eq!(level(10, 0.0, 0.0, 0.0, None), (4, false));
        assert_eq!(level(8, 0.2, 0.0, 0.0, None), (3, false));
        assert_eq!(level(4, 0.5, 0.0, 0.0, None), (2, false));
        // Just enough: every task ended well, and nothing else did.
        assert_eq!(level(10, 1.0, 1.0, 1.0, None), (2, false));
        assert_eq!(level(2, 0.5, 0.5, 0.5, None), (1, false));
        assert_eq!(level(0, 1.0, 1.0, 0.5, None), (0, false));
        assert_eq!(level(10, 0.0, 0.0, 0.0, Some(9)), (4, true));
        // A project that never ended a task is not one that fails.
        assert_eq!(
            scaffolding(&Experience::default(), None).task_success_rate,
            1.0
        );
    }

    #[test]
    fn a_coupling_does_not_grow_for_ever() {
        let signals = |twins, skills, notes, tag_overlap| CouplingSignals {
            structural_twins: twins,
            imported_skills: skills,
            shared_notes: notes,
            tag_overlap,
        };
        assert_eq!(coupling_strength(&signals(0, 0, 0, 0.0)), 0.0);
        assert_eq!(coupling_strength(&signals(900, 900, 900, 1.0)), 1.0);
        assert!((coupling_strength(&signals(10, 0, 0, 0.5)) - 0.275).abs() < 1e-9);
        assert_eq!((code_health(0, 0), code_health(5, 10)), (1.0, 0.5));
        assert_eq!(variance(&[1.0]), 0.0);
        assert_eq!(variance(&[1.0, 3.0]), 1.0);
    }
}
