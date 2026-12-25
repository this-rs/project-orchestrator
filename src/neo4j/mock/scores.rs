//! What the in-memory store counts of the files of a project, and what it keeps of their scores: `graph::scores` weighs
//! them.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;
use uuid::Uuid;

use super::MockGraphStore;
use crate::graph::scores::{self, History, Knowledge, RiskSignals};
use crate::neo4j::models::{CoChangePair, FileChurnScore, FileKnowledgeDensity, FileRiskScore};
use crate::notes::{EntityType, NoteStatus};

/// The scores that were written on a file.
#[derive(Default)]
pub struct FileScores {
    churn: Option<FileChurnScore>,
    knowledge: Option<FileKnowledgeDensity>,
    risk: Option<FileRiskScore>,
}

impl MockGraphStore {
    async fn files_of(&self, project: Uuid) -> Vec<String> {
        let files = self.project_files.read().await;
        files.get(&project).cloned().unwrap_or_default()
    }

    /// It keeps neither the lines of a commit nor the files that change together.
    pub(super) async fn churn_of(&self, project: Uuid) -> Vec<FileChurnScore> {
        let files = self.files_of(project).await;
        let commits = self.commit_files.read().await;
        let history = files.into_iter().map(|path| History {
            commits: commits.values().filter(|c| c.contains(&path)).count() as i64,
            lines: 0,
            partners: 0,
            path,
        });
        scores::churn(history.collect())
    }

    /// The files of a project that as many commits changed together, or more: those that change the most together first.
    /// There is nothing to compute first here, as the other stores do.
    pub(super) async fn together_in(
        &self,
        project: Uuid,
        least: i64,
        most: i64,
    ) -> Vec<CoChangePair> {
        let files: BTreeSet<String> = self.files_of(project).await.into_iter().collect();
        let mut times: BTreeMap<(&String, &String), i64> = BTreeMap::new();
        let commits = self.commit_files.read().await;
        for changed in commits.values() {
            let changed: BTreeSet<&String> =
                changed.iter().filter(|f| files.contains(*f)).collect();
            for (n, a) in changed.iter().enumerate() {
                for b in changed.iter().skip(n + 1) {
                    *times.entry((a, b)).or_default() += 1;
                }
            }
        }
        let mut pairs: Vec<_> = times
            .into_iter()
            .filter(|(_, times)| *times >= least)
            .collect();
        pairs.sort_by_key(|(_, times)| std::cmp::Reverse(*times));
        let pairs = pairs.into_iter().take(most.max(0) as usize);
        let pair = |((a, b), count): ((&String, &String), i64)| CoChangePair {
            file_a: a.clone(),
            file_b: b.clone(),
            count,
            last_at: None,
        };
        pairs.map(pair).collect()
    }

    pub(super) async fn knowledge_of(&self, project: Uuid) -> Vec<FileKnowledgeDensity> {
        let files = self.files_of(project).await;
        let notes = self.notes.read().await;
        let anchors = self.note_anchors.read().await;
        let affects = self.decision_affects.read().await;
        let file = EntityType::File.to_string();
        let known = files.into_iter().map(|path| {
            let on_it = anchors.iter().filter(|(_, anchors)| {
                let mut anchors = anchors.iter();
                anchors.any(|a| a.entity_type == EntityType::File && a.entity_id == path)
            });
            let on_it = on_it.filter_map(|(note, _)| notes.get(note));
            let on_it = on_it.filter(|note| note.status != NoteStatus::Obsolete);
            let energies: Vec<f64> = on_it.map(|note| note.energy).collect();
            let decisions = affects.values().filter(|affects| {
                let mut affects = affects.iter();
                affects.any(|a| a.entity_type == file && a.entity_id == path)
            });
            Knowledge {
                notes: energies.len() as i64,
                decisions: decisions.count() as i64,
                energy: energies.iter().sum(),
                path,
            }
        });
        scores::knowledge(known.collect())
    }

    /// From the scores that are written on the files, as the analysis measured them.
    pub(super) async fn risks_of(&self, project: Uuid) -> Vec<FileRiskScore> {
        let files = self.files_of(project).await;
        let measured = self.file_analytics.read().await;
        let written = self.file_scores.read().await;
        let signals = files.into_iter().map(|path| {
            let (measured, written) = (measured.get(&path), written.get(&path));
            let churn = written.and_then(|scores| scores.churn.as_ref());
            let known = written.and_then(|scores| scores.knowledge.as_ref());
            RiskSignals {
                pagerank: measured.map_or(0.0, |file| file.pagerank),
                churn: churn.map_or(0.0, |churn| churn.churn_score),
                density: known.map_or(0.0, |known| known.knowledge_density),
                betweenness: measured.map_or(0.0, |file| file.betweenness),
                path,
            }
        });
        scores::risk(signals.collect())
    }

    /// Writes something on each of these files. One that is not there keeps nothing.
    pub(super) async fn write_scores<S: Clone>(
        &self,
        scores: &[S],
        path: impl Fn(&S) -> &String,
        write: impl Fn(&mut FileScores, S),
    ) {
        let files = self.files.read().await;
        let mut written = self.file_scores.write().await;
        for score in scores
            .iter()
            .filter(|score| files.contains_key(path(score)))
        {
            let file = written.entry(path(score).clone()).or_default();
            write(file, score.clone());
        }
    }

    pub(super) async fn write_churn(&self, scores: &[FileChurnScore]) {
        let write = |file: &mut FileScores, score| file.churn = Some(score);
        self.write_scores(scores, |score| &score.path, write).await;
    }

    pub(super) async fn write_knowledge(&self, scores: &[FileKnowledgeDensity]) {
        let write = |file: &mut FileScores, score| file.knowledge = Some(score);
        self.write_scores(scores, |score| &score.path, write).await;
    }

    pub(super) async fn write_risks(&self, scores: &[FileRiskScore]) {
        let write = |file: &mut FileScores, score| file.risk = Some(score);
        self.write_scores(scores, |score| &score.path, write).await;
    }

    /// What is written on the files of a project.
    async fn written_on<S>(&self, project: Uuid, of: impl Fn(&FileScores) -> Option<S>) -> Vec<S> {
        let files = self.files_of(project).await;
        let written = self.file_scores.read().await;
        let written = files.iter().filter_map(|file| written.get(file));
        written.filter_map(of).collect()
    }

    /// The files that change the most, as it is written on them.
    pub(super) async fn hotspots_of(&self, project: Uuid, most: usize) -> Vec<FileChurnScore> {
        let mut churned = self.written_on(project, |file| file.churn.clone()).await;
        churned.sort_by(|a, b| {
            let by_score = b.churn_score.total_cmp(&a.churn_score);
            by_score.then_with(|| b.path.cmp(&a.path))
        });
        churned.truncate(most);
        churned.iter_mut().for_each(|file| file.total_churn = 0);
        churned
    }

    /// The files that the least is known of, as it is written on them.
    pub(super) async fn gaps_of(&self, project: Uuid, most: usize) -> Vec<FileKnowledgeDensity> {
        let mut known = self
            .written_on(project, |file| file.knowledge.clone())
            .await;
        known.sort_by(|a, b| {
            let by_score = a.knowledge_density.total_cmp(&b.knowledge_density);
            by_score.then_with(|| a.path.cmp(&b.path))
        });
        known.truncate(most);
        known
    }

    pub(super) async fn risk_summary_of(&self, project: Uuid) -> Value {
        let risks = self.written_on(project, |file| file.risk.clone()).await;
        let risks = risks
            .into_iter()
            .map(|r| (r.risk_score, Some(r.risk_level)));
        scores::risk_summary(&risks.collect::<Vec<_>>())
    }
}
