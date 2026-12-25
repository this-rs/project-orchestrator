//! What a message talks about: the files and the symbols that it names are linked to its conversation, and the notes that
//! its project has about them are strengthened, with what links these notes to each other.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use tokio::time::Instant;
use uuid::Uuid;

use super::entity_extractor::{extract_entities, EntityType as Named};
use crate::api::handlers::OrchestratorState;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::neo4j::GraphStore;
use crate::neurons::config::AutoReinforcementConfig;
use crate::notes::coactivation::{reinforce_per_project, session_project_id};
use crate::notes::{EntityType, Note};

/// How many messages in a minute strengthen notes: all of them would matter after a conversation that goes fast.
const IN_A_MINUTE: u32 = 5;

/// Those of the minute under way: since when, and how many.
struct Minute(Mutex<Option<(Instant, u32)>>);

static MINUTE: Minute = Minute(Mutex::new(None));

impl Minute {
    /// Whether one more is among those that count.
    fn counts(&self) -> bool {
        let mut minute = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let now = minute.filter(|(since, _)| since.elapsed() < Duration::from_secs(60));
        let (since, before) = now.unwrap_or_else(|| (Instant::now(), 0));
        *minute = Some((since, before + 1));
        before < IN_A_MINUTE
    }
}

fn kind_of(named: Named) -> EntityType {
    match named {
        Named::File => EntityType::File,
        Named::Struct => EntityType::Struct,
        Named::Trait => EntityType::Trait,
        Named::Enum => EntityType::Enum,
        // A name that says nothing of what it is: a function most often.
        Named::Function | Named::Symbol => EntityType::Function,
    }
}

/// Done apart: who speaks does not wait for it, and nothing of what was said is lost when it fails.
pub(crate) fn link(state: &OrchestratorState, session: Uuid, message: &str) {
    let named = extract_entities(message).into_iter();
    let named: Vec<_> = named
        .map(|it| (kind_of(it.entity_type), it.identifier))
        .collect();
    if named.is_empty() {
        return;
    }
    let store = state.orchestrator.neo4j_arc();
    let config = state.orchestrator.auto_reinforcement_config().clone();
    let strengthens = config.enabled && MINUTE.counts();
    tokio::spawn(async move {
        let labels = named.iter().map(|(kind, id)| (label(kind), id.clone()));
        let labels: Vec<_> = labels.collect();
        if let Err(why) = store.add_discussed(session, &labels).await {
            tracing::warn!(%session, %why, "what is discussed was not linked");
        }
        if strengthens {
            if let Err(why) = strengthen(store.as_ref(), session, &named, &config).await {
                tracing::warn!(%session, %why, "the notes about what is discussed were not strengthened");
            }
        }
    });
}

/// As the graph names it.
fn label(kind: &EntityType) -> String {
    format!("{kind:?}")
}

/// The notes of the project of the conversation alone: another one can have a file at the same path.
async fn strengthen(
    store: &dyn GraphStore,
    session: Uuid,
    named: &[(EntityType, String)],
    config: &AutoReinforcementConfig,
) -> anyhow::Result<()> {
    let Some(project) = session_project_id(store, session).await else {
        return Ok(());
    };
    let mut about: HashMap<Uuid, Note> = HashMap::new();
    for (kind, id) in named {
        let notes = store.get_notes_for_entity(kind, id).await?;
        let its = notes
            .into_iter()
            .filter(|note| note.project_id == Some(project));
        about.extend(its.map(|note| (note.id, note)));
    }
    for id in about.keys() {
        store.boost_energy(*id, config.chat_energy_boost).await?;
    }
    let about: Vec<Note> = about.into_values().collect();
    reinforce_per_project(store, &about, config.chat_synapse_boost).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neo4j::mock::MockGraphStore;
    use crate::notes::NoteType;
    use crate::test_helpers::{test_chat_session, test_project};

    async fn about(store: &MockGraphStore, project: Uuid, path: &str) -> Uuid {
        let (kind, text) = (NoteType::Guideline, "n".to_string());
        let mut note = Note::new(Some(project), kind, text, "t".into());
        note.energy = 0.3;
        note.last_activated = None;
        store.create_note(&note).await.unwrap();
        let linked = store.link_note_to_entity(note.id, &EntityType::File, path, None, None);
        linked.await.unwrap();
        note.id
    }

    async fn talks_of(store: &MockGraphStore, session: Uuid, path: &str) {
        let (named, config) = ([(EntityType::File, path.to_string())], Default::default());
        strengthen(store, session, &named, &config).await.unwrap();
    }

    #[tokio::test]
    async fn only_the_notes_of_its_project_are_strengthened() {
        let store = MockGraphStore::new();
        let (mine, other) = (test_project(), Uuid::new_v4());
        store.create_project(&mine).await.unwrap();
        let session = test_chat_session(Some(&mine.slug));
        store.create_chat_session(&session).await.unwrap();
        let path = "src/shared.rs";
        let ours = [
            about(&store, mine.id, path).await,
            about(&store, mine.id, path).await,
        ];
        let theirs = [
            about(&store, other, path).await,
            about(&store, other, path).await,
        ];
        talks_of(&store, session.id, path).await;
        for id in ours {
            let note = store.get_note(id).await.unwrap().unwrap();
            assert!(note.last_activated.is_some() && note.energy > 0.3);
            assert_eq!(store.get_synapses(id).await.unwrap().len(), 1);
        }
        // Another project has a file at the same path: neither its notes nor what links them move.
        for id in theirs {
            let note = store.get_note(id).await.unwrap().unwrap();
            assert!(note.last_activated.is_none() && note.energy < 0.31);
            assert!(store.get_synapses(id).await.unwrap().is_empty());
        }
    }

    #[tokio::test]
    async fn a_conversation_without_a_project_strengthens_nothing() {
        let store = MockGraphStore::new();
        let session = test_chat_session(None);
        store.create_chat_session(&session).await.unwrap();
        let note = about(&store, Uuid::new_v4(), "src/x.rs").await;
        talks_of(&store, session.id, "src/x.rs").await;
        let note = store.get_note(note).await.unwrap().unwrap();
        assert!(note.last_activated.is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn five_messages_a_minute_strengthen_notes() {
        let minute = Minute(Mutex::new(None));
        for _ in 0..IN_A_MINUTE {
            assert!(minute.counts());
        }
        assert!(!minute.counts());
        tokio::time::advance(Duration::from_secs(60)).await;
        assert!(minute.counts());
    }
}
