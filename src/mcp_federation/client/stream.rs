//! A tool server of the first protocol (2024-11-05, « HTTP+SSE »): it answers on a stream that stays open, and it is
//! asked at the address that this stream says first.

use super::events::Events;
use super::questions::Questions;
use super::{apply_headers, make_request, InitializeResult, JsonRpcRequest, McpClient, McpToolDef};
use anyhow::{anyhow, bail, Context, Result};
use reqwest::header::{ACCEPT, CONTENT_TYPE};
use reqwest::Url;
use serde::Serialize;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::Mutex;
use tokio::task::JoinSet;
use tracing::debug;

/// MCP client over SSE (legacy).
#[derive(Debug)]
pub struct SseMcpClient {
    /// The address given: that of the stream, or the one it is under (`…/sse`).
    url: String,
    headers: HashMap<String, String>,
    http: reqwest::Client,
    line: Mutex<Option<Line>>,
}

/// An open stream, which is a session of its own.
#[derive(Debug, Clone)]
struct Line {
    /// Where the server is asked.
    ask_at: Url,
    questions: Arc<Questions>,
    /// Who listens to the stream: it stops with the line.
    _listens: Arc<JoinSet<()>>,
}

/// Whether this answer is a stream of events.
pub(super) fn is_a_stream(answer: &reqwest::Response) -> bool {
    let kind = answer.headers().get(CONTENT_TYPE);
    let kind = kind.and_then(|kind| kind.to_str().ok()).unwrap_or_default();
    kind.to_ascii_lowercase().contains("text/event-stream")
}

impl SseMcpClient {
    pub fn new(url: &str, headers: HashMap<String, String>) -> Self {
        Self {
            url: url.trim_end_matches('/').to_string(),
            headers,
            http: reqwest::Client::new(),
            line: Mutex::new(None),
        }
    }

    /// The stream: at the address given, or under it. People give the one or the other.
    async fn stream(&self) -> Result<reqwest::Response> {
        let mut refused = None;
        let under = format!("{}/sse", self.url);
        let its_own = self.url.ends_with("/sse");
        for url in std::iter::once(&self.url).chain((!its_own).then_some(&under)) {
            let asks = self.http.get(url).header(ACCEPT, "text/event-stream");
            let answer = apply_headers(asks, &self.headers).send().await?;
            if answer.status().is_success() && is_a_stream(&answer) {
                return Ok(answer);
            }
            // The address given says more than the one that was guessed.
            refused.get_or_insert(answer.status());
        }
        let status = refused.map(|status| status.to_string());
        bail!(
            "no stream of events at {} (HTTP {})",
            self.url,
            status.unwrap_or_default()
        )
    }

    /// Opens the stream, and listens to it.
    async fn open(&self) -> Result<Line> {
        let answer = self.stream().await?;
        let from = answer.url().clone();
        let mut events = Events::of(answer);
        let ask_at = loop {
            let event = events.next().await?;
            let event = event.context("the stream closed before it said where to ask")?;
            if event.name == "endpoint" {
                break from.join(event.data.trim())?;
            }
        };
        // What it is asked carries the key it was given: it is not sent elsewhere.
        if ask_at.origin() != from.origin() {
            bail!("the server at {from} says to ask at another one, {ask_at}");
        }
        debug!(%ask_at, "The stream of the MCP server is open");
        let questions = Arc::new(Questions::default());
        let mut listens = JoinSet::new();
        listens.spawn({
            let (questions, ask_at) = (questions.clone(), ask_at.clone());
            let (http, headers) = (self.http.clone(), self.headers.clone());
            async move {
                let why = loop {
                    match events.next().await {
                        Ok(Some(event)) => {
                            if let Some(answer) = questions.hear(&event.data) {
                                let tells = http.post(ask_at.clone()).json(&answer);
                                let _ = apply_headers(tells, &headers).send().await;
                            }
                        }
                        Ok(None) => break "the server closed the stream".to_string(),
                        Err(why) => break format!("{why:#}"),
                    }
                };
                questions.close(why);
            }
        });
        Ok(Line {
            ask_at,
            questions,
            _listens: Arc::new(listens),
        })
    }

    async fn send(&self, line: &Line, message: &impl Serialize) -> Result<()> {
        let asks = self.http.post(line.ask_at.clone()).json(message);
        let answer = apply_headers(asks, &self.headers).send().await?;
        let status = answer.status();
        let said = answer.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("HTTP {status} from MCP server: {said}");
        }
        // It answers on the stream, where this one says « Accepted »; some answer here.
        line.questions.hear(&said);
        Ok(())
    }

    async fn ask_on(&self, line: &Line, request: JsonRpcRequest) -> Result<Value> {
        let question = line.questions.ask(request.id)?;
        self.send(line, &request).await?;
        question.answered().await
    }

    /// Opens a line and has the server introduce itself, which it asks of each.
    async fn introduced(&self) -> Result<(Line, InitializeResult)> {
        let line = self.open().await?;
        let params = crate::mcp_federation::initialize_params();
        let itself = self.ask_on(&line, make_request("initialize", Some(params)));
        let itself = serde_json::from_value(itself.await?)?;
        Ok((line, itself))
    }

    /// The line to the server. A stream does not live for ever, a relay closes one that says nothing: another is opened
    /// for the next question.
    async fn line(&self) -> Result<Line> {
        let mut held = self.line.lock().await;
        if let Some(line) = held.as_ref().filter(|line| !line.questions.are_over()) {
            return Ok(line.clone());
        }
        let (line, _) = self.introduced().await?;
        self.send(&line, &super::initialized()).await?;
        Ok(held.insert(line).clone())
    }

    async fn ask(&self, request: JsonRpcRequest) -> Result<Value> {
        let method = request.method.clone();
        let line = self.line().await?;
        let answer = self.ask_on(&line, request).await;
        answer.map_err(|why| anyhow!("{method}: {why:#}"))
    }
}

#[async_trait::async_trait]
impl McpClient for SseMcpClient {
    async fn initialize(&self) -> Result<InitializeResult> {
        let (line, itself) = self.introduced().await?;
        *self.line.lock().await = Some(line);
        Ok(itself)
    }

    async fn initialized_notification(&self) -> Result<()> {
        let line = self.line.lock().await.clone();
        let line = line.context("not introduced yet")?;
        self.send(&line, &super::initialized()).await
    }

    async fn tools_list(&self) -> Result<Vec<McpToolDef>> {
        super::every_tool(|request| self.ask(request)).await
    }

    async fn call_tool(&self, name: &str, arguments: Option<Value>) -> Result<Value> {
        self.ask(super::call_of(name, arguments)).await
    }

    async fn ping(&self) -> Result<()> {
        self.ask(make_request("ping", None)).await.map(drop)
    }

    /// The session of the server ends with the stream.
    async fn shutdown(&self) -> Result<()> {
        self.line.lock().await.take();
        Ok(())
    }

    fn transport_name(&self) -> &'static str {
        "sse"
    }
}

#[cfg(test)]
mod tests {
    use super::super::StreamableHttpMcpClient;
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use axum::body::Body;
    use axum::extract::{Query, State};
    use axum::http::{HeaderMap, StatusCode};
    use axum::response::{IntoResponse, Response};
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use serde_json::json;
    use tokio::sync::mpsc::{unbounded_channel, UnboundedSender};

    /// A server of the first protocol, the way its kits make them: « Accepted » to what it is asked, the answer on the
    /// stream, and on this one also what it logs and what it asks itself.
    #[derive(Clone, Default)]
    struct Served {
        streams: Arc<std::sync::Mutex<Vec<Option<UnboundedSender<String>>>>>,
        told: Arc<std::sync::Mutex<Vec<Value>>>,
        asks_at: Option<&'static str>,
    }

    fn has_the_key(headers: &HeaderMap) -> bool {
        headers.get("x-key").is_some_and(|key| key == "a-key")
    }

    async fn open(State(served): State<Served>, headers: HeaderMap) -> Response {
        if !has_the_key(&headers) {
            return StatusCode::UNAUTHORIZED.into_response();
        }
        let (says, said) = unbounded_channel();
        let mut streams = served.streams.lock().unwrap();
        let number = streams.len();
        let at = served.asks_at.unwrap_or("");
        let _ = says.send(format!(
            "event: endpoint\ndata: {at}/messages?session={number}\n\n"
        ));
        streams.push(Some(says));
        let said = futures::stream::unfold(said, |mut said| async move {
            let next = said.recv().await?;
            Some((Ok::<_, std::convert::Infallible>(next), said))
        });
        (
            [(CONTENT_TYPE, "text/event-stream")],
            Body::from_stream(said),
        )
            .into_response()
    }

    async fn asked(
        State(served): State<Served>,
        Query(at): Query<HashMap<String, usize>>,
        headers: HeaderMap,
        Json(message): Json<Value>,
    ) -> StatusCode {
        if !has_the_key(&headers) {
            return StatusCode::UNAUTHORIZED;
        }
        served.told.lock().unwrap().push(message.clone());
        let Some(id) = message
            .get("id")
            .filter(|_| message.get("method").is_some())
        else {
            return StatusCode::ACCEPTED;
        };
        let session = at["session"];
        let mut streams = served.streams.lock().unwrap();
        let result = match (message["method"].as_str().unwrap(), &message["params"]) {
            ("initialize", _) => {
                json!({"protocolVersion": "2024-11-05", "serverInfo": {"name": "first"}})
            }
            ("tools/list", params) if params["cursor"] == "two" => {
                json!({"tools": [{"name": "b"}]})
            }
            ("tools/list", _) => json!({"tools": [{"name": "a"}], "nextCursor": "two"}),
            (_, params) if params["name"] == "leave" => {
                streams[session] = None;
                return StatusCode::ACCEPTED;
            }
            _ => json!({ "session": session }),
        };
        let says = streams[session].as_ref().unwrap();
        for message in [
            json!({"jsonrpc": "2.0", "method": "notifications/message", "params": {"data": "hm"}}),
            json!({"jsonrpc": "2.0", "id": "of the server", "method": "ping"}),
            json!({"jsonrpc": "2.0", "id": id, "result": result}),
        ] {
            let _ = says.send(format!("event: message\ndata: {message}\n\n"));
        }
        StatusCode::ACCEPTED
    }

    async fn serve(served: Served) -> String {
        let app = Router::new()
            .route("/sse", get(open))
            .route("/messages", post(asked))
            .with_state(served);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        at
    }

    fn key() -> HashMap<String, String> {
        HashMap::from([("X-Key".to_string(), "a-key".to_string())])
    }

    async fn speaks(client: &dyn McpClient) {
        let itself = client.initialize().await.unwrap();
        assert_eq!(itself.server_info.unwrap().name, "first");
        client.initialized_notification().await.unwrap();
        let tools = client.tools_list().await.unwrap();
        let names: Vec<_> = tools.iter().map(|tool| tool.name.as_str()).collect();
        assert_eq!(names, ["a", "b"]);
        let answer = client.call_tool("a", Some(json!({"x": 1}))).await.unwrap();
        assert_eq!(answer["session"], 0);
        client.ping().await.unwrap();
        client.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn it_is_reached_by_the_address_of_its_stream_or_the_one_above() {
        for under in ["", "/", "/sse"] {
            let served = Served::default();
            let at = serve(served.clone()).await + under;
            speaks(&SseMcpClient::new(&at, key())).await;
            let pong = json!({"jsonrpc": "2.0", "id": "of the server", "result": {}});
            assert!(served.told.lock().unwrap().contains(&pong));
        }
    }

    /// Somebody who does not know that this server is an old one is not asked to know.
    #[tokio::test]
    async fn it_is_reached_as_a_server_of_today() {
        for under in ["", "/sse"] {
            let at = serve(Served::default()).await + under;
            speaks(&StreamableHttpMcpClient::new(&at, key())).await;
        }
    }

    #[tokio::test]
    async fn a_stream_that_closed_is_opened_again() {
        let served = Served::default();
        let client = SseMcpClient::new(&serve(served.clone()).await, key());
        client.initialize().await.unwrap();
        // Not asked again by itself: nobody knows whether it was done.
        let left = client.call_tool("leave", None).await.unwrap_err();
        assert_eq!(left.to_string(), "tools/call: the server closed the stream");
        let next = client.call_tool("a", None).await.unwrap();
        assert_eq!(next["session"], 1);
        assert_eq!(served.streams.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn what_it_was_given_is_not_sent_elsewhere() {
        let served = Served {
            asks_at: Some("http://elsewhere.example"),
            ..Served::default()
        };
        let client = SseMcpClient::new(&serve(served).await, key());
        let refused = client.initialize().await.unwrap_err().to_string();
        assert!(refused.contains("elsewhere.example"), "{refused}");
    }

    #[tokio::test]
    async fn an_address_where_nothing_is_says_so() {
        let at = serve(Served::default()).await + "/nothing";
        let client = StreamableHttpMcpClient::new(&at, key());
        let why = client.initialize().await.unwrap_err().to_string();
        assert_eq!(
            why,
            format!(
                "HTTP 404 Not Found from MCP server (method: initialize), \
                 and no stream of events at {at} (HTTP 404 Not Found)"
            )
        );
        // Without its key, the first refusal is not hidden by the second.
        let client = SseMcpClient::new(&(serve(Served::default()).await + "/sse"), HashMap::new());
        let why = client.initialize().await.unwrap_err().to_string();
        assert!(why.ends_with("(HTTP 401 Unauthorized)"), "{why}");
    }
}
