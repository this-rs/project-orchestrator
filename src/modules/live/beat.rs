//! Whether the other side of a socket is still there, and writes that end.
//!
//! A ping leaves every 30 s, with its number, and the other side sends it back. One that stays silent for 60 s is gone: a
//! machine that was switched off, a tab that sleeps, a router that forgot the connection. The kernel alone would know it once
//! its buffer is full, in minutes or never, and the socket would be held until then.
//!
//! - Only an answer to a ping that left counts. It counts for those before it, and those that follow it have their whole time
//!   from then on. One that is empty, made up or that came already moves nothing, and neither does what the other side says
//!   besides.
//! - Who stops reading fills the buffer, and a write that waited for it would never come back to the pings: a write has a
//!   time to end too ([`BoundedSink`]).

use std::collections::VecDeque;
use std::future::Future;
use std::io::{self, ErrorKind};
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::extract::ws::{Message, WebSocket};
use axum::http::HeaderMap;
use futures::stream::SplitSink;
use futures::{Sink, SinkExt};
use tokio::time::{Instant, Sleep};

/// When a ping leaves, and how long it is waited for: two pings, so that one answer that is lost or late cuts nobody.
#[derive(Clone, Copy, Debug)]
pub(super) struct Beat {
    pub every: Duration,
    pub patience: Duration,
}

impl Beat {
    /// The tests ask for a shorter one with their request.
    pub fn of(headers: &HeaderMap) -> Self {
        let asked = |name: &str| {
            let sent = headers.get(name).filter(|_| cfg!(test))?;
            let ms = sent.to_str().ok()?.parse().ok()?;
            Some(Duration::from_millis(ms))
        };
        Self {
            every: asked("x-test-ws-ping-ms").unwrap_or(Duration::from_secs(30)),
            patience: asked("x-test-ws-pong-ms").unwrap_or(Duration::from_secs(60)),
        }
    }
}

/// How long a write that moves nothing is waited for.
#[cfg(not(test))]
const WRITE_LIMIT: Duration = Duration::from_secs(60);
#[cfg(test)]
const WRITE_LIMIT: Duration = Duration::from_millis(600);

/// What a slow client has to read in a second: a message has more time when it is longer.
const SLOWEST: usize = 8 * 1024;

/// And never more than that: a client that is blocked in front of 100 MiB would hold its socket for three hours.
pub(super) const LONGEST_WRITE: Duration = Duration::from_secs(300);

fn length(message: &Message) -> usize {
    match message {
        Message::Text(text) => text.len(),
        Message::Binary(bytes) | Message::Ping(bytes) | Message::Pong(bytes) => bytes.len(),
        Message::Close(_) => 0,
    }
}

/// The other side answers no more.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Silent {
    /// For how long it has been waited for.
    pub waited: Duration,
    pub unanswered: usize,
}

/// The pings of one connection that wait for their answer.
#[derive(Debug)]
pub(super) struct Liveness {
    patience: Duration,
    next: u64,
    waiting: VecDeque<(u64, Instant)>,
    /// When the last answer came.
    heard: Option<Instant>,
}

impl Liveness {
    pub fn new(patience: Duration) -> Self {
        Self {
            patience,
            next: 0,
            waiting: VecDeque::new(),
            heard: None,
        }
    }

    /// Whether a ping has waited too long.
    pub fn silent(&self, now: Instant) -> Option<Silent> {
        let (_, sent) = self.waiting.front()?;
        let since = self.heard.map_or(*sent, |heard| heard.max(*sent));
        let waited = now.saturating_duration_since(since);
        let unanswered = self.waiting.len();
        (waited >= self.patience).then_some(Silent { waited, unanswered })
    }

    /// The next ping, unless one has waited too long.
    pub fn ping(&mut self, now: Instant) -> Result<Vec<u8>, Silent> {
        if let Some(silent) = self.silent(now) {
            return Err(silent);
        }
        let number = self.next;
        self.next += 1;
        self.waiting.push_back((number, now));
        Ok(number.to_be_bytes().to_vec())
    }

    /// Whether this answers one that waits, and those before it.
    pub fn answered(&mut self, sent_back: &[u8], now: Instant) -> bool {
        let Ok(number) = <[u8; 8]>::try_from(sent_back).map(u64::from_be_bytes) else {
            return false;
        };
        let waits = self.waiting.iter().any(|(ping, _)| *ping == number);
        if waits {
            self.waiting.retain(|(ping, _)| *ping > number);
            self.heard = Some(now);
        }
        waits
    }

    #[cfg(test)]
    pub fn unanswered(&self) -> usize {
        self.waiting.len()
    }
}

/// Writes within `limit`, or not at all.
async fn send_within<S>(sink: &mut S, message: Message, limit: Duration) -> bool
where
    S: Sink<Message> + Unpin,
{
    let sent = tokio::time::timeout(limit, sink.send(message)).await;
    matches!(sent, Ok(Ok(())))
}

/// The next ping leaves. `false` when the other side is gone.
pub(super) async fn beats<S>(alive: &mut Liveness, sink: &mut S) -> bool
where
    S: Sink<Message> + Unpin,
{
    match alive.ping(Instant::now()) {
        Ok(ping) => send_within(sink, Message::Ping(ping.into()), WRITE_LIMIT).await,
        Err(Silent { waited, unanswered }) => {
            tracing::info!(?waited, unanswered, "WebSocket: nobody answers any more");
            false
        }
    }
}

/// What a socket is written through.
pub(super) type Writer = BoundedSink<SplitSink<WebSocket, Message>>;

/// How many sockets have waited to be written: a test that wants a server blocked in its write waits for this to move.
#[cfg(test)]
pub(super) static BLOCKED_WRITES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// A sink whose writes end. One that moves nothing fails after `limit`, and the time that its message takes at the
/// [slowest pace](SLOWEST), and at the latest after [`LONGEST_WRITE`]; the clock starts again with each step.
///
/// The bound is here, and not around each write, so that no socket can forget it.
pub(super) struct BoundedSink<S> {
    inner: S,
    limit: Duration,
    stall: Option<Pin<Box<Sleep>>>,
    /// The message that is being written: a longer one has more time.
    length: usize,
    /// One write failed: what comes next fails at once.
    broken: bool,
    /// Whether it counts in [`BLOCKED_WRITES`], and whether it did: once, however often it blocks.
    #[cfg(test)]
    counts: (bool, bool),
}

impl<S> BoundedSink<S> {
    pub fn new(inner: S) -> Self {
        Self {
            #[cfg(test)]
            counts: (true, false),
            ..Self::within(inner, WRITE_LIMIT)
        }
    }

    pub fn within(inner: S, limit: Duration) -> Self {
        Self {
            inner,
            limit,
            stall: None,
            length: 0,
            broken: false,
            #[cfg(test)]
            counts: (false, false),
        }
    }

    #[cfg(test)]
    pub fn has_counted(&self) -> bool {
        self.counts.1
    }
}

fn broken(kind: ErrorKind, why: &'static str) -> axum::Error {
    axum::Error::new(io::Error::new(kind, why))
}

impl<S> BoundedSink<S>
where
    S: Sink<Message, Error = axum::Error> + Unpin,
{
    fn step(
        &mut self,
        cx: &mut Context<'_>,
        step: impl FnOnce(Pin<&mut S>, &mut Context<'_>) -> Poll<Result<(), axum::Error>>,
    ) -> Poll<Result<(), axum::Error>> {
        self.usable()?;
        if let Poll::Ready(done) = step(Pin::new(&mut self.inner), cx) {
            self.stall = None;
            self.broken = done.is_err();
            return Poll::Ready(done);
        }
        #[cfg(test)]
        if self.counts == (true, false) {
            self.counts.1 = true;
            BLOCKED_WRITES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        let more = Duration::from_secs((self.length / SLOWEST) as u64);
        let limit = (self.limit + more).min(LONGEST_WRITE.max(self.limit));
        let stall = || Box::pin(tokio::time::sleep(limit));
        let stall = self.stall.get_or_insert_with(stall);
        std::task::ready!(stall.as_mut().poll(cx));
        self.broken = true;
        let why = "WebSocket: the other side reads no more";
        Poll::Ready(Err(broken(ErrorKind::TimedOut, why)))
    }

    fn usable(&self) -> Result<(), axum::Error> {
        let why = "WebSocket: a write has failed already";
        match self.broken {
            true => Err(broken(ErrorKind::BrokenPipe, why)),
            false => Ok(()),
        }
    }
}

impl<S> Sink<Message> for BoundedSink<S>
where
    S: Sink<Message, Error = axum::Error> + Unpin,
{
    type Error = axum::Error;

    fn poll_ready(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.get_mut().step(cx, |sink, cx| sink.poll_ready(cx))
    }

    fn start_send(self: Pin<&mut Self>, message: Message) -> Result<(), Self::Error> {
        let sink = self.get_mut();
        sink.usable()?;
        sink.length = length(&message);
        let started = Pin::new(&mut sink.inner).start_send(message);
        sink.broken = started.is_err();
        started
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.get_mut().step(cx, |sink, cx| sink.poll_flush(cx))
    }

    fn poll_close(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.get_mut().step(cx, |sink, cx| sink.poll_close(cx))
    }
}
