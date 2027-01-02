//! What the analysis writes of the shape of the files, as the in-memory store keeps it.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::Ordering;

use uuid::Uuid;

use super::MockGraphStore;
use crate::graph::models::{ContextCard, FileSignalRecord, IsomorphicGroup};

/// What is written of the shape of a file.
#[derive(Default)]
pub struct FileShape {
    pub(super) dna: Vec<f64>,
    pub(super) fingerprint: Vec<f64>,
    pub(super) card: Option<ContextCard>,
}

impl MockGraphStore {
    /// Writes something on each of these files. One that is not there keeps nothing.
    pub(super) async fn write_shapes<S>(
        &self,
        shapes: &[S],
        path: impl Fn(&S) -> &String,
        write: impl Fn(&mut FileShape, &S),
    ) {
        let files = self.files.read().await;
        let mut written = self.file_shapes.write().await;
        for shape in shapes
            .iter()
            .filter(|shape| files.contains_key(path(shape)))
        {
            write(written.entry(path(shape).clone()).or_default(), shape);
        }
    }

    /// What is written on the files of a project, by path; none when the project is none.
    pub(super) async fn shapes_of<T>(
        &self,
        project: &str,
        of: impl Fn(&FileShape) -> Option<T>,
    ) -> Vec<(String, T)> {
        let files = self.project_files.read().await;
        let its = project.parse::<Uuid>().ok();
        let its = its.and_then(|project| files.get(&project));
        let written = self.file_shapes.read().await;
        let its = its.into_iter().flatten();
        let mut its: Vec<_> = its
            .filter_map(|path| Some((path.clone(), of(written.get(path)?)?)))
            .collect();
        its.sort_by(|a, b| a.0.cmp(&b.0));
        its
    }

    pub(super) async fn signals_of(&self, project: &str) -> Vec<FileSignalRecord> {
        let of = |shape: &FileShape| {
            let hash = shape.card.as_ref().map_or(0, |card| card.cc_wl_hash);
            let written = !shape.fingerprint.is_empty();
            written.then(|| (shape.fingerprint.clone(), hash))
        };
        let shapes = self.shapes_of(project, of).await;
        let functions = self.functions.read().await;
        let mut held: HashMap<&str, usize> = HashMap::new();
        for function in functions.values() {
            *held.entry(&function.file_path).or_default() += 1;
        }
        let signals = shapes
            .into_iter()
            .map(|(path, (fingerprint, wl_hash))| FileSignalRecord {
                function_count: held.get(path.as_str()).copied().unwrap_or(0),
                path,
                fingerprint,
                wl_hash,
            });
        signals.collect()
    }

    pub(super) async fn card_of(&self, path: &str, project: &str) -> Option<ContextCard> {
        let cards = self.shapes_of(project, |shape| shape.card.clone()).await;
        let its = cards.into_iter().find(|(file, _)| file == path);
        its.map(|(_, card)| card)
    }

    /// The files whose surroundings are the same, the largest group first.
    pub(super) async fn alike_in(&self, project: &str, least: usize) -> Vec<IsomorphicGroup> {
        let hash = |shape: &FileShape| {
            let hash = shape.card.as_ref().map(|card| card.cc_wl_hash);
            hash.filter(|hash| *hash != 0)
        };
        let mut alike: BTreeMap<u64, Vec<String>> = BTreeMap::new();
        for (path, hash) in self.shapes_of(project, hash).await {
            alike.entry(hash).or_default().push(path);
        }
        let groups = alike
            .into_iter()
            .filter(|(_, members)| members.len() >= least);
        let groups = groups.map(|(wl_hash, members)| IsomorphicGroup {
            wl_hash,
            size: members.len(),
            members,
        });
        let mut groups: Vec<_> = groups.collect();
        groups.sort_by_key(|group| std::cmp::Reverse((group.size, group.wl_hash as i64)));
        groups
    }

    pub(super) async fn has_cards(&self, project: &str) -> bool {
        let fresh =
            |shape: &FileShape| shape.card.as_ref().filter(|c| c.cc_version > 0).map(|_| ());
        self.mock_has_context_cards.load(Ordering::Relaxed)
            || !self.shapes_of(project, fresh).await.is_empty()
    }
}
