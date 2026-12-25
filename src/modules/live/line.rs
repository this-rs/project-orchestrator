//! One socket: who asks for it, and what passes until one of the two ends it.

use std::future::Future;
use std::pin::pin;
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::ws::{CloseFrame, Message, Utf8Bytes, WebSocket, WebSocketUpgrade};
use axum::extract::{FromRequestParts, Query};
use axum::http::request::Parts;
use axum::http::HeaderMap;
use axum::response::Response;
use futures::stream::{unfold, SplitStream};
use futures::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::time::{interval_at, Instant, Interval, MissedTickBehavior};

use super::beat::{beats, Beat, BoundedSink, Liveness, Writer};
use super::Source;
use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::Claims;
use crate::auth::session;
use crate::listener::{stop_requested, MaybeStop};
use crate::modules::Result;

/// How long `ready` is waited for.
const READY: Duration = Duration::from_secs(5);

/// How long the end takes at most.
const GOODBYE: Duration = Duration::from_secs(1);

/// A socket that somebody asks for. It comes first among what a handler takes: who they are is known before anything else
/// is looked at, and who is refused learns nothing of what exists here.
pub(super) struct Opening {
    pub who: Claims,
    socket: WebSocketUpgrade,
    beat: Beat,
    stop: MaybeStop,
}

#[derive(Deserialize)]
struct Ticket {
    ticket: Option<String>,
}

impl FromRequestParts<OrchestratorState> for Opening {
    type Rejection = AppError;

    async fn from_request_parts(parts: &mut Parts, state: &OrchestratorState) -> Result<Self> {
        let socket = WebSocketUpgrade::from_request_parts(parts, state).await;
        let other = |why| AppError::BadRequest(format!("This opens a WebSocket: {why}"));
        let socket = socket.map_err(other)?;
        let asked = Query::<Ticket>::try_from_uri(&parts.uri).ok();
        let ticket = asked.and_then(|asked| asked.0.ticket);
        let who = caller(state, &parts.headers, ticket.as_deref()).await?;
        let Ok(stop) = MaybeStop::from_request_parts(parts, state).await;
        Ok(Self {
            who,
            socket,
            beat: Beat::of(&parts.headers),
            stop,
        })
    }
}

/// By the cookie of the screens, else by a ticket. A cookie that is good for nothing hides no ticket.
async fn caller(
    state: &OrchestratorState,
    headers: &HeaderMap,
    ticket: Option<&str>,
) -> Result<Claims> {
    let Some(auth) = state.auth_config.as_ref() else {
        return Ok(Claims::anonymous());
    };
    let held = session::holder(state.orchestrator.neo4j(), auth, headers).await;
    if let Ok(Some(who)) = &held {
        return Ok(who.claims(auth));
    }
    let nobody = |why: &str| AppError::Unauthorized(why.to_string());
    match ticket {
        Some(ticket) => {
            let who = state.tickets.take(ticket);
            who.ok_or_else(|| nobody("This ticket was used, or it is too old"))
        }
        None => Err(held
            .err()
            .unwrap_or_else(|| nobody("No session cookie, and no ticket"))),
    }
}

impl Opening {
    /// Opens it, and hands it over once the other side listens and was told who it is.
    pub fn opens<T>(
        self,
        features: Option<Vec<&'static str>>,
        talks: impl FnOnce(Line) -> T + Send + 'static,
    ) -> Response
    where
        T: Future<Output = ()> + Send + 'static,
    {
        let hello = auth_ok(&self.who, features.as_deref());
        self.socket.on_upgrade(move |socket| async move {
            let mut line = Line::new(socket, self.beat, self.stop);
            if line.listens().await && line.says(&hello).await {
                talks(line).await;
            }
        })
    }
}

/// The first frame. `features` names what this server can do more than the first ones did; it is left out when there is
/// nothing, and its absence means that.
pub fn auth_ok(who: &Claims, features: Option<&[&str]>) -> Value {
    let user = json!({"id": who.sub, "email": who.email, "name": who.name});
    let mut hello = json!({"type": "auth_ok", "user": user});
    if let Some(features) = features {
        hello["features"] = json!(features);
    }
    hello
}

/// `ready`, as a text, as JSON, or in an object: the clients never agreed.
fn is_ready(text: &str) -> bool {
    text.trim().trim_matches('"') == "ready" || text.contains("\"ready\"")
}

/// What comes from the other side, or from the clock.
pub(super) enum Sign {
    Says(Utf8Bytes),
    /// It sends a ping back.
    Answers(Bytes),
    /// It is time for the next one.
    Beat,
    Nothing,
    /// It left, or this server closes.
    Gone,
}

/// A socket that is open.
pub(super) struct Line {
    writer: Writer,
    reader: SplitStream<WebSocket>,
    clock: Interval,
    alive: Liveness,
    stop: MaybeStop,
}

impl Line {
    fn new(socket: WebSocket, beat: Beat, stop: MaybeStop) -> Self {
        let (writer, reader) = socket.split();
        let mut clock = interval_at(Instant::now() + beat.every, beat.every);
        clock.set_missed_tick_behavior(MissedTickBehavior::Delay);
        Self {
            writer: BoundedSink::new(writer),
            reader,
            clock,
            alive: Liveness::new(beat.patience),
            stop,
        }
    }

    /// The next sign. What has come is read before the clock: an answer that waited while something was written is not late.
    /// Nothing is lost when one stops waiting for it.
    pub async fn sign(&mut self) -> Sign {
        tokio::select! {
            biased;
            // An open socket is a task of its own: it would outlive the server that closes.
            () = stop_requested(self.stop.0.as_ref()) => Sign::Gone,
            came = self.reader.next() => match came {
                Some(Ok(Message::Text(text))) => Sign::Says(text),
                Some(Ok(Message::Pong(ping))) => Sign::Answers(ping),
                Some(Ok(Message::Close(_)) | Err(_)) | None => Sign::Gone,
                Some(Ok(_)) => Sign::Nothing,
            },
            _ = self.clock.tick() => Sign::Beat,
        }
    }

    /// What a sign asks of any socket. `false` when it is over.
    pub async fn holds(&mut self, sign: Sign) -> bool {
        match sign {
            Sign::Gone => return false,
            Sign::Beat => return beats(&mut self.alive, &mut self.writer).await,
            Sign::Answers(ping) => {
                self.alive.answered(&ping, Instant::now());
            }
            Sign::Says(_) | Sign::Nothing => {}
        }
        true
    }

    /// The desktop application hears nothing of what comes before it says `ready`. The first clients do not say it: they are
    /// not waited for long.
    async fn listens(&mut self) -> bool {
        let ready = async {
            loop {
                let sign = self.sign().await;
                if matches!(&sign, Sign::Says(text) if is_ready(text)) {
                    return true;
                }
                if !self.holds(sign).await {
                    return false;
                }
            }
        };
        tokio::time::timeout(READY, ready).await.unwrap_or(true)
    }

    /// `false` when nobody reads it any more.
    pub async fn says(&mut self, said: &impl Serialize) -> bool {
        self.sends(frame(said)).await
    }

    async fn sends(&mut self, frame: String) -> bool {
        self.writer.send(Message::Text(frame.into())).await.is_ok()
    }

    /// Says all that comes, whatever the other side says, until that ends or it leaves.
    pub async fn tells(mut self, source: impl Source) {
        // What is waited for goes on being so while the line answers: the source is free to read the base.
        let next = |mut source| async move {
            let frame = Source::next(&mut source).await?;
            Some((frame, source))
        };
        let mut all = pin!(unfold(source, next));
        loop {
            let holds = tokio::select! {
                biased;
                sign = self.sign() => self.holds(sign).await,
                next = all.next() => match next {
                    Some(frame) => self.sends(frame).await,
                    None => return self.closes(true).await,
                },
            };
            if !holds {
                return self.closes(false).await;
            }
        }
    }

    /// Says that it is over, so that the client does not take it for a failure: there is nothing more to say, or this server
    /// closes. A client that closed first is answered.
    pub async fn closes(mut self, all_was_said: bool) {
        let (code, why) = match all_was_said {
            true => (1000, "all was said"),
            false => (1001, "going away"),
        };
        let reason = why.into();
        let last = Message::Close(Some(CloseFrame { code, reason }));
        let goodbye = async {
            // It fails when the other side has closed already: the answer to that leaves with the next read.
            let _ = self.writer.send(last).await;
            // Who answers no ping would not answer this either.
            if self.alive.silent(Instant::now()).is_some() {
                return;
            }
            // Until the other side has said it too. A connection that is dropped before what it sent is read is broken: it
            // would not hear the last word.
            while let Some(Ok(_)) = self.reader.next().await {}
        };
        let _ = tokio::time::timeout(GOODBYE, goodbye).await;
    }
}

/// As it is written. What a socket says is plain data, which JSON always writes.
pub(super) fn frame(said: &impl Serialize) -> String {
    serde_json::to_string(said).expect("a frame is plain data")
}
