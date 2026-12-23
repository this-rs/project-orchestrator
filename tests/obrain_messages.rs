//! What is said in the conversations, on obrain: kept, read in its order, found, also after a restart.
#![cfg(feature = "obrain-backend")]

mod common;

use std::sync::Arc;

use common::knowledge::a_session;
use common::on_obrain::{again, open};
use nexus_claude::memory::{
    ConversationDocument, GetMessagesOptions, MemoryProvider, MessageDocument,
    MessageSearchOptions, MessageSort, QueryContext,
};
use project_orchestrator::chat::{ChatConfig, ChatManager};
use project_orchestrator::meilisearch::SearchStore;
use project_orchestrator::neo4j::models::ChatSessionNode;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::obrain::{Interruption, ObrainGraphStore};

/// In a conversation, at this second and in this turn, a person or its assistant says.
fn said(
    id: &str,
    conversation: &str,
    (at, turn): (i64, usize),
    who: &str,
    what: &str,
) -> MessageDocument {
    MessageDocument::new(id, conversation, who, what, turn, at)
}

/// Two conversations, one of two turns: each question has its answer within the second.
fn all() -> Vec<MessageDocument> {
    vec![
        said(
            "d",
            "boat",
            (20, 1),
            "assistant",
            "Close the valve, then pump.",
        ),
        said("b", "boat", (10, 0), "assistant", "Look at the hull.").with_summary("a leak"),
        said("c", "boat", (20, 1), "user", "The valve is stuck"),
        said("a", "boat", (10, 0), "user", "Why is there water?"),
        said(
            "e",
            "bread",
            (15, 0),
            "user",
            "How much water for the bread?",
        ),
    ]
}

async fn read(
    s: &ObrainGraphStore,
    conversation: &str,
    options: GetMessagesOptions,
) -> Vec<String> {
    let search = s.recherche();
    let page = search.get_conversation_messages(conversation, Some(options));
    let messages = page.await.unwrap().messages;
    messages.into_iter().map(|m| m.id).collect()
}

async fn found(s: &ObrainGraphStore, what: &str, options: MessageSearchOptions) -> Vec<String> {
    let hits = s.recherche().search_messages(what, &options).await.unwrap();
    assert!(hits.iter().all(|h| (0.0..=1.0).contains(&h.ranking_score)));
    hits.into_iter().map(|h| h.document.id).collect()
}

async fn as_it_was_said(s: &ObrainGraphStore) {
    let recent = GetMessagesOptions::new;
    assert_eq!(read(s, "boat", recent()).await, ["d", "c", "b", "a"]);
    let first = || recent().sort_by(MessageSort::CreatedAt).newest_first(false);
    assert_eq!(read(s, "boat", first()).await, ["a", "b", "c", "d"]);
    assert_eq!(
        read(s, "boat", first().offset(1).limit(2)).await,
        ["b", "c"]
    );
    assert!(read(s, "none", first()).await.is_empty());

    let search = s.recherche();
    let page = search.get_conversation_messages("boat", Some(first().limit(3)));
    let page = page.await.unwrap();
    assert_eq!((page.total_count, page.has_more), (4, true));
    let mut said = all();
    said.sort_by(|a, b| a.id.cmp(&b.id));
    assert_eq!(page.messages, said[..3]);
    let page = search.get_conversation_messages("boat", Some(first().offset(3)));
    assert!(!page.await.unwrap().has_more);
    for (conversation, count) in [("boat", 4), ("bread", 1), ("none", 0)] {
        let counted = search.count_conversation_messages(conversation).await;
        assert_eq!(counted.unwrap(), count, "{conversation}");
    }

    let anywhere = MessageSearchOptions::new;
    let mut wet = found(s, "water", anywhere()).await;
    wet.sort();
    assert_eq!(wet, ["a", "e"]);
    assert_eq!(
        found(s, "water", anywhere().conversation_id("bread")).await,
        ["e"]
    );
    assert_eq!(found(s, "leak", anywhere()).await, ["b"], "its summary");
    assert_eq!(
        found(s, "stuck valve", anywhere()).await,
        ["c", "d"],
        "the closest first"
    );
    assert_eq!(found(s, "stuck valve", anywhere().offset(1)).await, ["d"]);
    assert_eq!(found(s, "stuck valve", anywhere().limit(1)).await, ["c"]);
    assert!(
        found(s, "assistant", anywhere()).await.is_empty(),
        "who said it is not what was said"
    );
}

#[tokio::test]
async fn what_is_said_is_read_in_its_order_and_found() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("base");
    let mut store = open(&path).await;
    let messages = store.recherche();
    messages.store_messages(&all()[1..]).await.unwrap();
    messages.store_message(&all()[0]).await.unwrap();
    messages.store_messages(&[]).await.unwrap();
    as_it_was_said(&store).await;
    store = again(&store, &path).await;
    as_it_was_said(&store).await;

    // Said again otherwise, elsewhere: one message, where it is now.
    let moved = said("c", "bread", (30, 1), "user", "The oven is stuck");
    store.recherche().store_message(&moved).await.unwrap();
    for _ in 0..2 {
        assert_eq!(
            read(&store, "boat", GetMessagesOptions::new()).await,
            ["d", "b", "a"]
        );
        assert_eq!(
            read(&store, "bread", GetMessagesOptions::new()).await,
            ["c", "e"]
        );
        let options = MessageSearchOptions::new().conversation_id("boat");
        assert!(found(&store, "stuck", options).await.is_empty());
        store = again(&store, &path).await;
    }

    // An answer that came after the next question: later than it, and of an earlier turn.
    let late = said("f", "bread", (40, 0), "assistant", "One glass.");
    store.recherche().store_message(&late).await.unwrap();
    for (order, expected) in [
        (MessageSort::CreatedAt, ["e", "c", "f"]),
        (MessageSort::TurnIndex, ["e", "f", "c"]),
    ] {
        let first = GetMessagesOptions::new().sort_by(order).newest_first(false);
        assert_eq!(read(&store, "bread", first).await, expected);
    }
}

/// The messages of a turn are stored together: a stop leaves them all, or none.
#[tokio::test]
async fn a_turn_is_kept_whole_or_not_at_all() {
    for write in 1.. {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("base");
        let store = open(&path).await;
        store.interrompre_au_prochain(Interruption::AvantEcriture(write));
        let done = store.recherche().store_messages(&all()).await.is_ok();
        let store = again(&store, &path).await;
        let kept = read(&store, "boat", GetMessagesOptions::new()).await.len();
        assert_eq!(kept, if done { 4 } else { 0 }, "write {write}");
        if done {
            assert!(write > 5, "{write}");
            break;
        }
    }
}

/// The context of a question: what was said in its directory, ranked by the SDK.
#[tokio::test]
async fn the_context_of_a_question_comes_from_its_directory() {
    let store = ObrainGraphStore::open_temporary().unwrap();
    let search = store.recherche();
    let here: Vec<_> = all()
        .into_iter()
        .map(|m| {
            if m.id == "a" {
                m.with_cwd("/boat")
            } else {
                m.with_cwd("/kitchen")
            }
        })
        .collect();
    search.store_messages(&here).await.unwrap();
    let question = QueryContext::new("water").with_cwd("/boat");
    let context = search.retrieve_context(&question, 5).await.unwrap();
    let context: Vec<_> = context.into_iter().map(|c| c.document.id).collect();
    assert_eq!(context, ["a"]);
}

/// Nothing in PO describes a conversation there: it is said, not lost.
#[tokio::test]
async fn the_description_of_a_conversation_is_refused_by_its_name() {
    let search = ObrainGraphStore::open_temporary().unwrap().recherche();
    let boat = ConversationDocument::new("boat", "", "", 0);
    let refused = search.update_conversation(&boat).await.unwrap_err();
    assert!(
        refused.to_string().contains("update_conversation"),
        "{refused}"
    );
    let refused = search.list_conversations(5, 0).await.unwrap_err();
    assert!(
        refused.to_string().contains("list_conversations"),
        "{refused}"
    );
}

/// The chat reads and searches there, without any Meilisearch.
#[tokio::test]
async fn the_chat_finds_what_was_said_in_its_sessions() {
    let store = Arc::new(ObrainGraphStore::open_temporary().unwrap());
    let search: Arc<dyn SearchStore> = Arc::new(store.recherche());
    store.recherche().store_messages(&all()).await.unwrap();
    let nowhere = ChatConfig {
        meilisearch_url: "http://127.0.0.1:1".into(),
        ..ChatConfig::default()
    };
    let session = |conversation: &str, project: &str| ChatSessionNode {
        conversation_id: Some(conversation.into()),
        ..a_session(Some(project), &format!("about {conversation}"), 0)
    };
    let (boat, bread) = (session("boat", "sea"), session("bread", "land"));
    for session in [&boat, &bread] {
        store.create_chat_session(session).await.unwrap();
    }
    let chat = ChatManager::new(store.clone(), search, nowhere).await;

    let hits = chat.search_messages("water", 5, None).await.unwrap();
    assert_eq!(hits.len(), 2);
    let hits = chat
        .search_messages("water", 5, Some("land"))
        .await
        .unwrap();
    let hits: Vec<_> = hits
        .into_iter()
        .map(|h| (h.session_id, h.session_title))
        .collect();
    assert_eq!(
        hits,
        [(bread.id.to_string(), Some("about bread".to_string()))]
    );

    let boat = boat.id.to_string();
    let page = chat.get_session_messages(&boat, Some(2), Some(1));
    let page = page.await.unwrap();
    assert_eq!((page.total_count, page.has_more), (4, true));
    let texts: Vec<_> = page
        .events
        .iter()
        .map(|e| (e.event_type.as_str(), e.data.contains("hull")))
        .collect();
    assert_eq!(texts, [("assistant_text", true), ("user_message", false)]);
}
