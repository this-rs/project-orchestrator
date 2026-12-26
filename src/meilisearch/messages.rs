//! What is said in the conversations, as the SDK keeps it: in an index of its own, beside those of PO.
//! Read page after page, to be copied into another store.

use anyhow::{Context, Result};
use meilisearch_sdk::client::Client;
use meilisearch_sdk::documents::DocumentsQuery;
use meilisearch_sdk::errors::{Error, ErrorCode};
use nexus_claude::memory::{MemoryConfig, MessageDocument};

pub struct KeptMessages {
    client: Client,
    index: String,
}

impl KeptMessages {
    pub fn new(url: &str, key: &str) -> Result<Self> {
        Ok(Self {
            client: Client::new(url, Some(key)).context("Failed to create Meilisearch client")?,
            index: MemoryConfig::default().messages_index,
        })
    }

    /// The messages from this one on, and how many there are in all. None when nothing was ever said: the
    /// index comes with the first message.
    pub async fn page(&self, from: usize, at_most: usize) -> Result<(Vec<MessageDocument>, usize)> {
        let index = self.client.index(&self.index);
        let mut query = DocumentsQuery::new(&index);
        query.with_offset(from).with_limit(at_most);
        match index.get_documents_with(&query).await {
            Ok(page) => Ok((page.results, page.total as usize)),
            Err(Error::Meilisearch(e)) if e.error_code == ErrorCode::IndexNotFound => {
                Ok((Vec::new(), 0))
            }
            Err(e) => Err(e).with_context(|| format!("reading {} in Meilisearch", self.index)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use wiremock::matchers::{header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    async fn answering(status: u16, body: serde_json::Value) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/indexes/nexus_messages/documents"))
            .and(query_param("offset", "2"))
            .and(query_param("limit", "50"))
            .and(header("authorization", "Bearer key"))
            .respond_with(ResponseTemplate::new(status).set_body_json(body))
            .mount(&server)
            .await;
        server
    }

    #[tokio::test]
    async fn a_page_and_the_number_of_messages() {
        let said = json!({"id": "m", "conversation_id": "c", "role": "user", "content": "hello",
                          "turn_index": 3, "created_at": 7, "files_touched": ["a.rs"]});
        let page = json!({"results": [said], "offset": 2, "limit": 50, "total": 3});
        let server = answering(200, page).await;
        let kept = KeptMessages::new(&server.uri(), "key").unwrap();
        let (messages, total) = kept.page(2, 50).await.unwrap();
        assert_eq!(total, 3);
        assert_eq!(json!(messages), json!([said]));
    }

    #[tokio::test]
    async fn nothing_was_said_or_it_cannot_be_read() {
        let error = |code: &str, kind: &str| json!({"message": "no", "code": code, "type": kind, "link": ""});
        let server = answering(404, error("index_not_found", "invalid_request")).await;
        let kept = KeptMessages::new(&server.uri(), "key").unwrap();
        assert!(matches!(&kept.page(2, 50).await.unwrap(), (none, 0) if none.is_empty()));

        let server = answering(403, error("invalid_api_key", "auth")).await;
        let kept = KeptMessages::new(&server.uri(), "key").unwrap();
        let refused = kept.page(2, 50).await.unwrap_err();
        assert!(
            format!("{refused:#}").contains("nexus_messages"),
            "{refused:#}"
        );
    }
}
