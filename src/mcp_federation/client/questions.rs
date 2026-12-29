//! What a tool server was asked, and has not answered yet.
//!
//! On a line that stays open (a program, a stream of events) the server answers when it wants, in the order it wants,
//! and speaks of its own accord in between. Each answer goes to who asked, by the number of the question: one that
//! comes too late, when nobody waits for it any more, is not taken for the answer to the next question.

use super::{parse_response, JsonRpcClientResponse};
use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, PoisonError};
use tokio::sync::oneshot;
use tracing::{debug, trace};

#[derive(Debug, Default)]
pub(super) struct Questions(Mutex<Asked>);

#[derive(Debug, Default)]
struct Asked {
    waiting: HashMap<u64, oneshot::Sender<Result<Value>>>,
    /// Why nobody answers any more.
    over: Option<String>,
}

/// A question whose answer is waited for. Dropped, it is forgotten.
pub(super) struct Question<'a> {
    all: &'a Questions,
    id: u64,
    answer: oneshot::Receiver<Result<Value>>,
}

impl Questions {
    fn asked(&self) -> MutexGuard<'_, Asked> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Takes note of a question. Before it is sent: the answer may come at once.
    pub(super) fn ask(&self, id: u64) -> Result<Question<'_>> {
        let (tells, answer) = oneshot::channel();
        let mut asked = self.asked();
        if let Some(why) = &asked.over {
            return Err(anyhow!("{why}"));
        }
        asked.waiting.insert(id, tells);
        Ok(Question {
            all: self,
            id,
            answer,
        })
    }

    /// Hears one message. When the server asks something itself, gives what to answer it.
    pub(super) fn hear(&self, message: &str) -> Option<Value> {
        let Ok(heard) = serde_json::from_str::<JsonRpcClientResponse>(message) else {
            // A program that greets, or counts what it downloads, before it speaks the protocol.
            trace!(bytes = message.len(), "Not a message of the protocol");
            return None;
        };
        if let Some(method) = &heard.method {
            let id = heard.id?;
            debug!(method, "The MCP server asks something itself");
            // It is told of nothing else that it could ask (see `initialize_params`).
            return Some(match method.as_str() {
                "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
                _ => json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32601, "message": "Method not found" },
                }),
            });
        }
        let id = heard.id.as_ref().and_then(Value::as_u64)?;
        let waits = self.asked().waiting.remove(&id);
        match waits {
            Some(waits) => {
                let _ = waits.send(parse_response(heard));
            }
            None => debug!(id, "An answer that nobody waits for any more"),
        }
        None
    }

    /// Nobody answers any more: those who wait are told why, and so are those who will ask.
    pub(super) fn close(&self, why: String) {
        let mut asked = self.asked();
        for (_, waits) in asked.waiting.drain() {
            let _ = waits.send(Err(anyhow!("{why}")));
        }
        asked.over.get_or_insert(why);
    }

    pub(super) fn are_over(&self) -> bool {
        self.asked().over.is_some()
    }
}

impl Question<'_> {
    pub(super) async fn answered(mut self) -> Result<Value> {
        let answer = (&mut self.answer).await;
        answer.map_err(|_| anyhow!("the question was dropped"))?
    }
}

impl Drop for Question<'_> {
    fn drop(&mut self) {
        self.all.asked().waiting.remove(&self.id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    #[tokio::test]
    async fn each_answer_goes_to_who_asked() {
        let questions = Questions::default();
        let (first, second) = (questions.ask(1).unwrap(), questions.ask(2).unwrap());
        questions.hear(r#"{"jsonrpc":"2.0","id":2,"result":"two"}"#);
        questions.hear(r#"{"jsonrpc":"2.0","method":"notifications/message","params":{}}"#);
        questions.hear("Need to install the following packages:");
        questions.hear(r#"{"jsonrpc":"2.0","id":1,"result":"one"}"#);
        assert_eq!(first.answered().await.unwrap(), "one");
        assert_eq!(second.answered().await.unwrap(), "two");
    }

    #[tokio::test]
    async fn an_answer_that_comes_too_late_is_nobody_s() {
        let questions = Questions::default();
        drop(questions.ask(1).unwrap());
        let next = questions.ask(2).unwrap();
        questions.hear(r#"{"jsonrpc":"2.0","id":1,"result":"late"}"#);
        questions.hear(r#"{"jsonrpc":"2.0","id":2,"result":"mine"}"#);
        assert_eq!(next.answered().await.unwrap(), "mine");
        assert!(questions.asked().waiting.is_empty());
    }

    #[tokio::test]
    async fn once_over_everyone_is_told_why() {
        let questions = Questions::default();
        let waits = questions.ask(1).unwrap();
        questions.close("it stopped".to_string());
        questions.close("something else".to_string());
        assert_eq!(
            waits.answered().await.unwrap_err().to_string(),
            "it stopped"
        );
        assert_eq!(questions.ask(2).err().unwrap().to_string(), "it stopped");
    }

    #[test]
    fn what_the_server_asks_is_answered() {
        let questions = Questions::default();
        let pong = questions.hear(r#"{"jsonrpc":"2.0","id":"a","method":"ping"}"#);
        assert_eq!(pong.unwrap(), json!({"jsonrpc":"2.0","id":"a","result":{}}));
        let refused = questions.hear(r#"{"jsonrpc":"2.0","id":7,"method":"roots/list"}"#);
        assert_eq!(refused.unwrap()["error"]["code"], -32601);
    }
}
