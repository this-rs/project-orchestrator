//! The documents that are searched, when they come back from another store (`storage::migrator`): into
//! indexes that hold nothing yet.

use anyhow::{bail, ensure, Context, Result};
use meilisearch_sdk::client::Client;
use meilisearch_sdk::errors::{Error, ErrorCode};
use meilisearch_sdk::tasks::Task;
use nexus_claude::memory::MemoryConfig;
use serde::Serialize;
use std::time::Duration;

use super::indexes::index_names;
use super::MeiliClient;

/// An index, by what it holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Index {
    Code,
    Decisions,
    Notes,
    /// What is said in the conversations: the SDK makes this one.
    Messages,
}

impl Index {
    pub const ALL: [Self; 4] = [Self::Code, Self::Decisions, Self::Notes, Self::Messages];

    pub(crate) fn name(self) -> String {
        match self {
            Self::Code => index_names::CODE.to_string(),
            Self::Decisions => index_names::DECISIONS.to_string(),
            Self::Notes => index_names::NOTES.to_string(),
            Self::Messages => MemoryConfig::default().messages_index,
        }
    }
}

pub struct Indexes {
    client: Client,
}

impl Indexes {
    /// The indexes of this Meilisearch, whatever they hold.
    pub fn at(url: &str, key: &str) -> Result<Self> {
        let client = Client::new(url, Some(key)).context("Failed to create Meilisearch client")?;
        Ok(Self { client })
    }

    /// The same, made as PO makes them. One that holds something is refused.
    pub async fn empty_at(url: &str, key: &str) -> Result<Self> {
        MeiliClient::new(url, key).await?;
        let indexes = Self::at(url, key)?;
        for index in Index::ALL {
            let held = indexes.held(index).await?;
            ensure!(
                held == 0,
                "the Meilisearch {url} holds {held} documents in {}: what comes back goes into an empty one",
                index.name()
            );
        }
        Ok(indexes)
    }

    /// How many documents an index holds.
    pub async fn held(&self, index: Index) -> Result<usize> {
        let name = index.name();
        match self.client.index(&name).get_stats().await {
            Ok(stats) => Ok(stats.number_of_documents),
            Err(Error::Meilisearch(e)) if e.error_code == ErrorCode::IndexNotFound => Ok(0),
            Err(e) => Err(e).with_context(|| format!("reading {name} in Meilisearch")),
        }
    }

    /// The creation instant survives document and settings updates. Read the
    /// existing index directly, without creating it if it has disappeared.
    pub(crate) async fn created_at(&self, index: Index) -> Result<chrono::DateTime<chrono::Utc>> {
        let name = index.name();
        let seen =
            self.client.get_index(&name).await.with_context(|| {
                format!("reading the creation date of Meilisearch index {name}")
            })?;
        ensure!(
            seen.uid == name,
            "Meilisearch index {name} returned a different uid"
        );
        let date = seen
            .created_at
            .with_context(|| format!("Meilisearch index {name} has no creation date"))?;
        chrono::DateTime::from_timestamp(date.unix_timestamp(), date.nanosecond())
            .with_context(|| format!("invalid creation date for Meilisearch index {name}"))
    }

    /// Adds these documents, and waits until they are there.
    pub async fn add<D: Serialize + Send + Sync>(
        &self,
        index: Index,
        documents: &[D],
    ) -> Result<()> {
        let name = index.name();
        let writing = || format!("writing {name} in Meilisearch");
        let task = self
            .client
            .index(&name)
            .add_documents(documents, Some("id"))
            .await;
        let task = task.with_context(writing)?;
        let done = task.wait_for_completion(&self.client, None, Some(Duration::from_secs(120)));
        match done.await.with_context(writing)? {
            Task::Succeeded { .. } => Ok(()),
            Task::Failed { content } => Err(content.error).with_context(writing),
            _ => bail!("{}: no answer within two minutes", writing()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    use wiremock::matchers::{body_json, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    async fn answering(server: &MockServer, verb: &str, at: &str, status: u16, body: Value) {
        let mock = Mock::given(method(verb)).and(path(at));
        let mock = match verb {
            "POST" => mock
                .and(query_param("primaryKey", "id"))
                .and(body_json(json!([{"id": "a"}]))),
            _ => mock,
        };
        let answer = ResponseTemplate::new(status).set_body_json(body);
        mock.respond_with(answer).mount(server).await;
    }

    async fn adding(status: &str, error: Value) -> Result<()> {
        let server = MockServer::start().await;
        let at = "2026-12-23T10:00:00Z";
        let kind = "documentAdditionOrUpdate";
        let queued = json!({"taskUid": 7, "indexUid": "notes", "status": "enqueued", "type": kind,
            "enqueuedAt": at});
        let task = json!({"uid": 7, "indexUid": "notes", "status": status, "type": kind,
            "details": {"receivedDocuments": 1, "indexedDocuments": 1}, "error": error,
            "canceledBy": null, "duration": "PT0.1S", "enqueuedAt": at, "startedAt": at, "finishedAt": at});
        answering(&server, "POST", "/indexes/notes/documents", 202, queued).await;
        answering(&server, "GET", "/tasks/7", 200, task).await;
        let client = Client::new(server.uri(), None::<&str>).unwrap();
        let documents = [json!({"id": "a"})];
        Indexes { client }.add(Index::Notes, &documents).await
    }

    #[tokio::test]
    async fn documents_that_meilisearch_does_not_take_are_an_error() {
        adding("succeeded", Value::Null).await.unwrap();
        let full = json!({"message": "no space left", "code": "no_space_left_on_device", "type": "system",
            "link": ""});
        let refused = format!("{:#}", adding("failed", full).await.unwrap_err());
        assert!(
            refused.contains("writing notes") && refused.contains("no space left"),
            "{refused}"
        );
    }

    #[tokio::test]
    async fn what_an_index_holds_is_counted_or_nothing_when_it_is_not_there() {
        let server = MockServer::start().await;
        let stats = json!({"numberOfDocuments": 12, "isIndexing": false, "fieldDistribution": {},
            "numberOfEmbeddings": 0, "numberOfEmbeddedDocuments": 0, "rawDocumentDbSize": 0,
            "avgDocumentSize": 0});
        answering(&server, "GET", "/indexes/code/stats", 200, stats).await;
        let absent = json!({"message": "no", "code": "index_not_found", "type": "invalid_request", "link": ""});
        answering(&server, "GET", "/indexes/nexus_messages/stats", 404, absent).await;
        let client = Client::new(server.uri(), None::<&str>).unwrap();
        let indexes = Indexes { client };
        assert_eq!(indexes.held(Index::Code).await.unwrap(), 12);
        assert_eq!(indexes.held(Index::Messages).await.unwrap(), 0);
    }
}
