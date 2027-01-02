//! The notes of a project as points: those whose embeddings are alike are near one another.
//!
//! Placing them measures each against every other: five thousand take half a minute. It is done apart from the
//! requests, one project at a time, and kept until a note comes, goes or is embedded again. The places are drawn at
//! random: kept, the picture is also the same from one look to the next.

use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use anyhow::{Context, Result};
use uuid::Uuid;

use crate::neo4j::models::NoteEmbeddingPoint;

/// The notes that are placed, at most.
pub const MOST_POINTS: usize = 5_000;
/// Below, there is nothing to learn from how alike they are.
const ENOUGH: usize = 4;

/// Where each note is, and how it was found.
#[derive(Debug, Clone)]
pub struct Places {
    pub at: Arc<Vec<Vec<f64>>>,
    /// `umap`, `circular_fallback` when it could not be used, `none` without a note.
    pub method: &'static str,
}

/// The last places of the notes of each project, in two and in three dimensions, with the mark of these notes.
type Known = HashMap<(Uuid, usize), (u64, Places)>;

#[derive(Default, Clone)]
pub struct Projections {
    known: Arc<Mutex<Known>>,
    /// Each placing takes a core for as long as it lasts: there is one at a time.
    turn: Arc<tokio::sync::Mutex<()>>,
}

impl Projections {
    /// Where to draw these notes. Who goes away while they are placed finds them placed the next time.
    pub async fn place(
        &self,
        project: Uuid,
        dimensions: usize,
        notes: &[NoteEmbeddingPoint],
    ) -> Result<Places> {
        let mut mark = DefaultHasher::new();
        for note in notes {
            note.id.hash(&mut mark);
            let embedding = note.embedding.iter();
            embedding.for_each(|x| x.to_bits().hash(&mut mark));
        }
        let (mark, of) = (mark.finish(), (project, dimensions));
        if let Some(places) = self.known(&of, mark) {
            return Ok(places);
        }
        let embeddings = notes.iter().map(|note| {
            let embedding = note.embedding.iter();
            embedding.map(|x| f64::from(*x)).collect()
        });
        let embeddings: Vec<Vec<f64>> = embeddings.collect();
        let all = self.clone();
        let placed = tokio::spawn(async move {
            let _turn = all.turn.lock().await;
            // Another may have asked for the same ones, and had its turn before.
            if let Some(places) = all.known(&of, mark) {
                return Ok(places);
            }
            let placed = tokio::task::spawn_blocking(move || placed(embeddings, dimensions));
            let places = placed.await.context("the notes could not be placed")?;
            all.all().insert(of, (mark, places.clone()));
            Ok(places)
        });
        placed.await.context("the notes could not be placed")?
    }

    fn all(&self) -> MutexGuard<'_, Known> {
        self.known.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn known(&self, of: &(Uuid, usize), mark: u64) -> Option<Places> {
        let all = self.all();
        let (_, places) = all.get(of).filter(|(same, _)| *same == mark)?;
        Some(places.clone())
    }
}

fn placed(embeddings: Vec<Vec<f64>>, dimensions: usize) -> Places {
    let count = embeddings.len();
    if count == 0 {
        let at = Arc::default();
        return Places { at, method: "none" };
    }
    let all_numbers = embeddings.iter().flatten().all(|x| x.is_finite());
    let found = (count >= ENOUGH && all_numbers).then(|| match dimensions {
        3 => rag_umap::convert_to_3d(embeddings),
        _ => rag_umap::convert_to_2d(embeddings),
    });
    let found = found.and_then(|found| {
        let found = found.inspect_err(|error| tracing::warn!(%error, "UMAP placed nothing"));
        found.ok()
    });
    // A place that is no number breaks the whole answer.
    let found = found.filter(|places| places.iter().flatten().all(|at| at.is_finite()));
    match found {
        Some(at) => Places {
            at: Arc::new(at),
            method: "umap",
        },
        None => Places {
            at: Arc::new(in_a_circle(count, dimensions)),
            method: "circular_fallback",
        },
    }
}

fn in_a_circle(count: usize, dimensions: usize) -> Vec<Vec<f64>> {
    let place = |n: usize| {
        let angle = std::f64::consts::TAU * n as f64 / count as f64;
        let mut at = vec![angle.cos() * 10.0, angle.sin() * 10.0];
        at.resize(dimensions, 0.0);
        at
    };
    (0..count).map(place).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn note(embedding: [f32; 4]) -> NoteEmbeddingPoint {
        serde_json::from_value(serde_json::json!({
            "id": Uuid::new_v4(), "embedding": embedding, "note_type": "tip", "importance": "low",
            "energy": 1.0, "tags": [], "content_preview": "",
        }))
        .unwrap()
    }

    #[tokio::test]
    async fn the_notes_stay_where_they_are_until_one_changes() {
        let projections = Projections::default();
        let project = Uuid::new_v4();
        let mut notes: Vec<_> = (0..6)
            .map(|n| note([n as f32, 1.0, (n * n) as f32, 0.5]))
            .collect();
        let first = projections.place(project, 2, &notes).await.unwrap();
        assert_eq!((first.at.len(), first.at[0].len()), (6, 2));
        assert_eq!(first.method, "umap");
        let again = projections.place(project, 2, &notes).await.unwrap();
        assert!(
            Arc::ptr_eq(&first.at, &again.at),
            "they are not placed again"
        );
        notes[0].embedding[0] = 9.0;
        let after = projections.place(project, 2, &notes).await.unwrap();
        assert!(!Arc::ptr_eq(&first.at, &after.at));
        let elsewhere = projections.place(project, 3, &notes).await.unwrap();
        assert_eq!(elsewhere.at[0].len(), 3);
    }

    #[test]
    fn what_cannot_be_placed_is_put_in_a_circle_and_says_so() {
        let few = placed(vec![vec![1.0, 2.0]; 3], 3);
        assert_eq!((few.at.len(), few.at[0].len()), (3, 3));
        assert_eq!(few.method, "circular_fallback");
        let no_number = placed(vec![vec![f64::NAN; 4]; 5], 2);
        assert_eq!(no_number.method, "circular_fallback");
        assert!(no_number.at.iter().flatten().all(|at| at.is_finite()));
        assert_eq!(placed(Vec::new(), 2).method, "none");
        // Nothing tells these ones apart.
        let same = placed(vec![vec![1.0; 4]; 6], 2);
        assert_eq!(same.at.len(), 6);
        assert!(same.at.iter().flatten().all(|at| at.is_finite()));
    }
}
