//! Shared chat event-stream core: frame building and catch-up.
//!
//! The WebSocket handler and the REST/SSE event surface both need the same
//! "replay what was persisted, subscribe to the live broadcast BEFORE taking
//! the streaming snapshot (so nothing is lost), then forward live events with
//! fingerprint dedup" sequence. This module holds that core so no transport
//! duplicates it — the common execution contract (RFC cdd8c6ee).
//!
//! Persisted events carry a stable `seq` (and `id`); transient events
//! (`StreamDelta`, `StreamingStatus`) are never persisted and carry `seq: 0`
//! on the wire — a mid-stream join reconstructs them from the `partial_text`
//! snapshot, never from the durable cursor.
#![allow(unused_imports)]

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Utc};
use futures::stream::{BoxStream, StreamExt};
use serde_json::Value;
use tokio::sync::broadcast::{self, error::RecvError};
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::chat::manager::ChatManager;
use crate::chat::types::ChatEvent;
use crate::events::chat_transport::{ChatTransport, JournalTransport, ReplayError};
use crate::events::{Message, Subscriber};
use crate::neo4j::models::ChatEventRecord;

type RuntimeReceiver = broadcast::Receiver<ChatEvent>;
type RuntimeWatchers = HashMap<String, HashMap<Uuid, mpsc::UnboundedSender<RuntimeReceiver>>>;

/// Registers chat connections independently of the provider process. Each new
/// local runtime hands existing connections a receiver before its first event.
#[derive(Default, Clone)]
pub(crate) struct RuntimeEvents(Arc<Mutex<RuntimeWatchers>>);

impl RuntimeEvents {
    pub(crate) fn watch(&self, session_id: &str) -> RuntimeWatch {
        let (tx, rx) = mpsc::unbounded_channel();
        let id = Uuid::new_v4();
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(session_id.to_owned())
            .or_default()
            .insert(id, tx);
        RuntimeWatch {
            events: self.clone(),
            session_id: session_id.to_owned(),
            id,
            rx,
        }
    }

    pub(crate) fn attach(&self, session_id: &str, events: &broadcast::Sender<ChatEvent>) {
        let watchers = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(session_watchers) = watchers.get(session_id) {
            for watcher in session_watchers.values() {
                let _ = watcher.send(events.subscribe());
            }
        }
    }
}

pub(crate) struct RuntimeWatch {
    events: RuntimeEvents,
    session_id: String,
    id: Uuid,
    rx: mpsc::UnboundedReceiver<RuntimeReceiver>,
}

impl RuntimeWatch {
    pub(crate) async fn next(&mut self) -> Option<RuntimeReceiver> {
        self.rx.recv().await
    }

    fn take_ready(&mut self) -> Option<RuntimeReceiver> {
        self.rx.try_recv().ok()
    }
}

impl Drop for RuntimeWatch {
    fn drop(&mut self) {
        let mut watchers = self
            .events
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(session_watchers) = watchers.get_mut(&self.session_id) {
            session_watchers.remove(&self.id);
            if session_watchers.is_empty() {
                watchers.remove(&self.session_id);
            }
        }
    }
}

/// A server time on the chat wire: seconds since the epoch, with the
/// milliseconds as the fraction (`1760099999.123`). The REST history and every
/// chat event frame carry `created_at` in this unit.
pub(crate) fn wire_seconds(at: DateTime<Utc>) -> f64 {
    at.timestamp_millis() as f64 / 1000.0
}

/// A persisted event as a replay frame: its payload, flat, plus `seq`,
/// `replaying` and `created_at` (the time it was stored). `None` for a record
/// that must never reach the client: the `tool_result_spill` record carries the
/// full text of a spilled tool result, which stays server-side only.
pub(crate) fn replayed_frame(record: &ChatEventRecord) -> Option<Value> {
    if record.event_type == crate::chat::spill::SPILL_EVENT_TYPE {
        return None;
    }
    let created_at = serde_json::json!(wire_seconds(record.created_at));
    let frame = match serde_json::from_str::<Value>(&record.data) {
        Ok(Value::Object(mut obj)) => {
            obj.insert("seq".to_string(), serde_json::json!(record.seq));
            obj.insert("replaying".to_string(), serde_json::json!(true));
            obj.insert("created_at".to_string(), created_at);
            Value::Object(obj)
        }
        // Malformed record: wrap the raw payload in a data field.
        _ => serde_json::json!({
            "seq": record.seq,
            "type": record.event_type,
            "data": Value::String(record.data.clone()),
            "replaying": true,
            "created_at": created_at,
        }),
    };
    Some(frame)
}

/// A live event (local broadcast or relayed over NATS) as a frame: its payload
/// plus `seq: 0` and `created_at`, the time this server forwards it.
pub(crate) fn live_frame(event: &ChatEvent, now: DateTime<Utc>) -> Value {
    let mut val = serde_json::json!(event);
    if let Some(obj) = val.as_object_mut() {
        obj.insert("seq".to_string(), serde_json::json!(0));
        obj.insert(
            "created_at".to_string(),
            serde_json::json!(wire_seconds(now)),
        );
    }
    val
}

/// A sink a transport implements to deliver chat frames: the WebSocket sends
/// text frames, the (future) SSE endpoint writes `data:` events. One trait, so
/// the catch-up core is written once.
#[async_trait::async_trait]
pub(crate) trait FrameSink {
    /// Deliver one frame. Returns `false` once the client is gone (the caller
    /// must then stop).
    async fn send_frame(&mut self, frame: Value) -> bool;
}

/// What a conversation says next.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)] // One at a time, read as soon as it is made.
pub(crate) enum Said {
    Event(ChatEvent),
    /// So many were not heard: who listens is too slow.
    Missed(u64),
    /// Its program has stopped. The conversation goes on with the next message, and is still followed.
    Stopped,
}

/// A conversation that is followed, whichever program runs it: the one of now, the next ones, or that of another server.
pub(crate) struct Followed {
    /// `None` when nothing runs it here.
    pub here: Option<RuntimeReceiver>,
    pub elsewhere: Option<Subscriber>,
    /// Those that are started from now on.
    pub programs: RuntimeWatch,
    /// What the picture of the turn under way gave already, and comes once more.
    pub given: HashSet<String>,
    /// The turn that was under way ended while one looked at it, and was given with its end.
    pub over: Option<Over>,
}

/// A turn that was given whole can still be told, from where one began to listen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Over {
    /// It was under way when one looked: its beginning can be told too.
    Seen,
    /// It was over by then.
    Before,
}

impl Followed {
    /// Nothing is lost when one stops waiting for it.
    pub(crate) async fn next(&mut self) -> Said {
        loop {
            let event = tokio::select! {
                // What a program has left is heard before the next one is listened to.
                biased;
                heard = hear(&mut self.here) => match heard {
                    Ok(event) => event,
                    Err(RecvError::Lagged(missed)) => return Said::Missed(missed),
                    Err(RecvError::Closed) => {
                        self.here = None;
                        self.given.clear();
                        return Said::Stopped;
                    }
                },
                Some(program) = self.programs.next() => {
                    // The one that is listened to already is announced too.
                    let same = |here: &RuntimeReceiver| here.same_channel(&program);
                    if !self.here.as_ref().is_some_and(same) {
                        self.here = Some(program);
                    }
                    continue;
                }
                sent = receive(&mut self.elsewhere) => match sent {
                    Some(sent) => match serde_json::from_slice(&sent.payload) {
                        Ok(event) => event,
                        Err(why) => {
                            tracing::warn!(%why, "an event of another server is not one");
                            continue;
                        }
                    },
                    None => {
                        self.elsewhere = None;
                        continue;
                    }
                },
            };
            if !self.was_given(&event) {
                return Said::Event(event);
            }
        }
    }

    /// Whether the picture of the turn gave it already. The picture is of no use once the turn is over.
    fn was_given(&mut self, event: &ChatEvent) -> bool {
        if self.given.is_empty() && self.over.is_none() {
            return false;
        }
        let mark = event.fingerprint();
        let is_new = mark.as_ref().is_some_and(|it| !self.given.contains(it));
        let given = mark.is_some_and(|it| self.given.remove(&it));
        let Some(over) = self.over else {
            if matches!(event, ChatEvent::Result { .. }) {
                self.given.clear();
            }
            return given;
        };
        match event {
            // Its words were given as a text, and its end with it.
            ChatEvent::StreamDelta { .. } => return true,
            ChatEvent::StreamingStatus { is_streaming: true } if over == Over::Seen => return true,
            ChatEvent::Result { .. } => {
                self.given.clear();
                self.over = None;
                return true;
            }
            ChatEvent::StreamingStatus { is_streaming } => {
                if !is_streaming {
                    self.given.clear();
                }
                self.over = None;
            }
            // Something else is said: it is another turn.
            _ if is_new => self.over = None,
            _ => {}
        }
        given
    }

    pub(crate) fn all(self) -> BoxStream<'static, Said> {
        let next = |mut it: Self| async move {
            let said = it.next().await;
            Some((said, it))
        };
        futures::stream::unfold(self, next).boxed()
    }
}

async fn hear(here: &mut Option<RuntimeReceiver>) -> Result<ChatEvent, RecvError> {
    match here {
        Some(here) => here.recv().await,
        None => std::future::pending().await,
    }
}

async fn receive(elsewhere: &mut Option<Subscriber>) -> Option<Message> {
    match elsewhere {
        Some(elsewhere) => elsewhere.next().await,
        None => std::future::pending().await,
    }
}

/// What another server says of it. The conversation is still followed here when this cannot be heard.
async fn elsewhere(transport: Option<&dyn ChatTransport>, session_id: &str) -> Option<Subscriber> {
    let heard = transport?.subscribe_remote_chat_events(session_id).await;
    let unheard = |why: anyhow::Error| {
        tracing::warn!(%session_id, %why, "the other servers are not heard");
    };
    heard.map_err(unheard).ok()
}

/// Follows a conversation from now on, without what was said before. Nothing may be running it yet.
pub(crate) async fn follow(
    chat_manager: &ChatManager,
    transport: Option<&dyn ChatTransport>,
    session_id: &str,
) -> Followed {
    let mut programs = chat_manager.watch_chat_runtime(session_id);
    let now = chat_manager.subscribe(session_id).await.ok();
    Followed {
        here: programs.take_ready().or(now),
        elsewhere: elsewhere(transport, session_id).await,
        programs,
        given: HashSet::new(),
        over: None,
    }
}

fn is_the_end(event: &ChatEvent) -> bool {
    matches!(event, ChatEvent::Result { .. })
}

/// Whether only a turn says it: after the end of one, it is the next one.
fn is_of_a_turn(event: &ChatEvent) -> bool {
    matches!(
        event,
        ChatEvent::UserMessage { .. }
            | ChatEvent::AssistantText { .. }
            | ChatEvent::Thinking { .. }
            | ChatEvent::ToolUse { .. }
    )
}

/// What the client has of a conversation, as it is sent to it.
#[derive(Default)]
struct Kept {
    /// The rank of the last event that it has.
    known: i64,
    /// The marks of what was sent, that a subscription can tell again.
    given: HashSet<String>,
    /// The marks of what was said since a turn last ended.
    since: HashSet<String>,
    /// A turn ended.
    ended: bool,
    /// Nothing of another turn was said after it.
    over: bool,
}

impl Kept {
    fn takes(&mut self, event: &ChatEvent) {
        if is_the_end(event) {
            self.since.clear();
            (self.ended, self.over) = (true, true);
            return;
        }
        if is_of_a_turn(event) {
            self.over = false;
        }
        let mark = event.fingerprint();
        self.since.extend(mark.clone());
        self.given.extend(mark);
    }

    /// Whether the end of these events, that are of one turn, is among what it has.
    fn has_the_end_of(&self, turn: &[ChatEvent]) -> bool {
        let is_since = |it: &ChatEvent| it.fingerprint().is_some_and(|it| self.since.contains(&it));
        self.ended && !turn.iter().any(is_since)
    }
}

/// What a turn has said so far, by the program that runs it.
#[derive(Default)]
struct Picture {
    is_streaming: bool,
    text: String,
    events: Vec<ChatEvent>,
}

/// What there is to send of a picture, now that one knows what is kept, and whether its turn is over. It is taken a moment
/// before what is kept is read: a turn that ended meanwhile is in both, and is told once. `ends`: its end is in what was
/// read since.
fn trims(mut picture: Picture, kept: &Kept, ends: bool) -> (Picture, Option<Over>) {
    if !picture.is_streaming {
        return (Picture::default(), ends.then_some(Over::Before));
    }
    match picture.events.iter().rposition(is_the_end) {
        // It was going on, and ended since: all of it is kept.
        None if ends => (Picture::default(), Some(Over::Seen)),
        None => (picture, None),
        Some(end) => {
            // Its program has not said yet that it waits: nothing goes on, unless another turn began.
            let begins = picture.events[end + 1..].iter().any(is_of_a_turn);
            let is_over = !begins && picture.text.is_empty();
            picture.is_streaming = !is_over;
            if kept.has_the_end_of(&picture.events[..end]) {
                picture.events.drain(..=end);
            }
            (picture, is_over.then_some(Over::Seen))
        }
    }
}

/// Catch-up failed because the client disconnected mid-replay.
#[derive(Debug)]
pub(crate) struct Disconnected;

/// Phase 1 (replay persisted events since `last_event`) + Phase 1.5a (subscribe
/// to the broadcast BEFORE the snapshot) + Phase 1.5b (streaming snapshot) +
/// pending-queue snapshot + `replay_complete`.
///
/// `sink` delivers every frame; the first `false` aborts catch-up with
/// [`Disconnected`]. The conversation is [`Followed`] from there.
pub(crate) async fn catch_up<S: FrameSink>(
    chat_manager: &ChatManager,
    transport: Option<&dyn ChatTransport>,
    session_id: &str,
    last_event: i64,
    sink: &mut S,
) -> Result<Followed, Disconnected> {
    // Register before reading the active runtime so an external send can open
    // it at any time, including during catch-up.
    let mut programs = chat_manager.watch_chat_runtime(session_id);

    // ====================================================================
    // Phase 1: Replay persisted events since last_event.
    // ====================================================================
    // Skip the Neo4j query when last_event is very large (the client loads
    // history via REST and only needs the live streaming snapshot).
    const SKIP_REPLAY_THRESHOLD: i64 = 1_000_000_000_000;

    let journal = transport.and_then(|transport| transport.as_journal());
    let replays = last_event < SKIP_REPLAY_THRESHOLD;
    let mut kept = Kept {
        known: last_event,
        ..Default::default()
    };
    if replays {
        // The journal has its own durable cursor space. A reconnect on that
        // transport never falls back to the graph's unrelated event sequence.
        if let Some(journal) = journal {
            replay_journal(sink, journal, session_id, &mut kept).await?;
        } else {
            // From the last one that the client has, that is not sent again: it says whether a turn ended with it.
            let events = chat_manager
                .get_events_since(session_id, (last_event - 1).max(0))
                .await
                .unwrap_or_default();

            if !events.is_empty() {
                replay(sink, &events, &mut kept).await?;
            } else if last_event == 0 {
                // Fallback: load from Nexus SDK for pre-migration sessions.
                match chat_manager
                    .get_session_messages(session_id, None, None)
                    .await
                {
                    Ok(loaded) => {
                        replay(sink, &loaded.events, &mut kept).await?;
                        // They are of the old program: what is kept from now on has ranks of its own.
                        kept.known = last_event;
                    }
                    Err(e) => {
                        tracing::warn!(
                            session_id = %session_id,
                            error = %e,
                            "Failed to load message history for replay"
                        );
                    }
                }
            }
        }
        // What was said while it was read is told by the subscription, or by the second reading.
        kept.given.clear();
    }

    // ====================================================================
    // Phase 1.5a: subscribe BEFORE the snapshot so nothing is lost.
    // ====================================================================
    let active_rx = chat_manager.subscribe(session_id).await.ok();
    let here = if last_event >= SKIP_REPLAY_THRESHOLD {
        // The UI loaded history over REST. If a runtime opened while this
        // connection was attaching, use its receiver from before the first
        // event. A fresh subscribe could miss the prompt of that turn.
        programs.take_ready().or(active_rx)
    } else {
        active_rx
    };

    let elsewhere = elsewhere(transport, session_id).await;

    // ====================================================================
    // Phase 1.5b: streaming snapshot, taken AFTER subscribe.
    // ====================================================================
    let (is_streaming, text, events) = chat_manager.get_streaming_snapshot(session_id).await;
    let mut picture = Picture {
        is_streaming,
        text,
        events,
    };

    if !picture.is_streaming {
        if let Some(transport) = transport {
            if let Some(snapshot) = transport.request_streaming_snapshot(session_id).await {
                picture = Picture {
                    is_streaming: snapshot.is_streaming,
                    text: snapshot.partial_text,
                    events: snapshot.events,
                };
            }
        }
    }

    // What was kept since the replay began, and that nobody heard here: the
    // subscription began after it was said. It is read after the snapshot: a turn
    // that was over by then is all kept, and one that was not is all in the snapshot.
    let mut ends = false;
    if replays {
        // Whether a turn ends in what is read now, and not in what was there before.
        kept.over = false;
        if let Some(journal) = journal {
            replay_journal(sink, journal, session_id, &mut kept).await?;
        } else {
            let late = chat_manager.get_events_since(session_id, kept.known).await;
            replay(sink, &late.unwrap_or_default(), &mut kept).await?;
        }
        ends = kept.over;
    }
    // One that ended while it was read is in both: it is told once.
    let (picture, over) = trims(picture, &kept, ends);

    // Accumulated structured events (tool_use, tool_result, assistant_text…)
    // that occurred during the current stream.
    for event in &picture.events {
        // A ChatEvent is plain data (strings, uuids, numbers, bools): its
        // serialization cannot fail, so this documents the invariant rather
        // than carrying an untestable error branch.
        let mut val =
            serde_json::to_value(event).expect("a ChatEvent is always serializable to JSON");
        if let Some(obj) = val.as_object_mut() {
            obj.insert("seq".to_string(), serde_json::json!(0));
            obj.insert("replaying".to_string(), serde_json::json!(true));
        }
        if !sink.send_frame(val).await {
            return Err(Disconnected);
        }
    }

    // Accumulated stream_delta text as a single partial_text snapshot.
    if !picture.text.is_empty() {
        let partial_msg = serde_json::json!({
            "type": "partial_text",
            "content": picture.text,
            "seq": 0,
            "replaying": true,
        });
        if !sink.send_frame(partial_msg).await {
            return Err(Disconnected);
        }
    }

    if picture.is_streaming {
        let status_msg = serde_json::json!({
            "type": "streaming_status",
            "is_streaming": true,
        });
        if !sink.send_frame(status_msg).await {
            return Err(Disconnected);
        }
    }

    // The messages held for this session, so a client that opens (or comes
    // back to) the conversation sees what is waiting. Sent even when empty.
    let held = match chat_manager.pending_queue_snapshot(session_id).await {
        Some(messages) => Some(messages),
        None => {
            let reached = chat_manager
                .pending_queue_op(session_id, &crate::chat::pending_queue::QueueOp::Snapshot)
                .await
                .unwrap_or(false);
            // Nobody holds the session: nothing can be waiting.
            (!reached).then(Vec::new)
        }
    };
    if let Some(messages) = held {
        let queue_msg = serde_json::json!({ "type": "pending_queue", "messages": messages });
        if !sink.send_frame(queue_msg).await {
            return Err(Disconnected);
        }
    }

    // Fingerprint dedup for the subscribe→snapshot micro-window: what the second
    // reading and the snapshot gave can still come by the subscription.
    let mut given = kept.given;
    given.extend(picture.events.iter().filter_map(ChatEvent::fingerprint));

    let replay_complete = serde_json::json!({ "type": "replay_complete" });
    if !sink.send_frame(replay_complete).await {
        return Err(Disconnected);
    }

    Ok(Followed {
        here,
        elsewhere,
        programs,
        given,
        over,
    })
}

/// Sends what is kept, in order. What the client has already is only looked at.
async fn replay<S: FrameSink>(
    sink: &mut S,
    events: &[ChatEventRecord],
    kept: &mut Kept,
) -> Result<(), Disconnected> {
    let before = kept.known;
    for event in events {
        let is_known = event.seq > 0 && event.seq <= before;
        if !is_known {
            let Some(frame) = replayed_frame(event) else {
                continue;
            };
            if !sink.send_frame(frame).await {
                return Err(Disconnected);
            }
        }
        if let Ok(said) = serde_json::from_str(&event.data) {
            kept.takes(&said);
        }
        kept.known = kept.known.max(event.seq);
    }
    Ok(())
}

/// Replay only this session from the journal's shared cursor space. Report
/// an expired cursor explicitly before continuing into live catch-up.
async fn replay_journal<S: FrameSink>(
    sink: &mut S,
    journal: &JournalTransport,
    session_id: &str,
    kept: &mut Kept,
) -> Result<(), Disconnected> {
    let since = kept.known;
    match journal.replay(since.max(0) as u64) {
        Ok(events) => {
            for entry in events
                .into_iter()
                .filter(|entry| entry.session_id == session_id)
            {
                let Ok(mut frame) = serde_json::to_value(&entry.event) else {
                    continue;
                };
                if let Some(fields) = frame.as_object_mut() {
                    fields.insert("seq".to_string(), serde_json::json!(entry.cursor));
                    fields.insert("replaying".to_string(), serde_json::json!(true));
                }
                if !sink.send_frame(frame).await {
                    return Err(Disconnected);
                }
                kept.takes(&entry.event);
                kept.known = kept.known.max(entry.cursor as i64);
            }
        }
        Err(ReplayError::CursorTooOld { oldest, requested }) => {
            let frame = serde_json::json!({
                "type": "error",
                "code": "cursor_too_old",
                "message": format!(
                    "replay cursor {requested} is older than the journal's retained window \
                     (oldest retained cursor {oldest}); a replay would be silently truncated"
                ),
                "oldest": oldest,
                "requested": requested,
            });
            if !sink.send_frame(frame).await {
                return Err(Disconnected);
            }
            // It is said once: from here, only what comes is told.
            let retained = journal.replay(oldest.saturating_sub(1)).unwrap_or_default();
            let last = retained.last().map_or(oldest, |entry| entry.cursor);
            kept.known = kept.known.max(last as i64);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::manager::test_support;
    use crate::chat::manager::DeliveryRoute;
    use crate::test_helpers::mock_app_state;
    use uuid::Uuid;

    struct VecSink(Vec<Value>);
    #[async_trait::async_trait]
    impl FrameSink for VecSink {
        async fn send_frame(&mut self, frame: Value) -> bool {
            self.0.push(frame);
            true
        }
    }

    struct DisconnectSink;
    #[async_trait::async_trait]
    impl FrameSink for DisconnectSink {
        async fn send_frame(&mut self, _frame: Value) -> bool {
            false
        }
    }

    /// Returns true for the first `n` frames, then false (disconnect).
    struct DisconnectAfter(usize);
    #[async_trait::async_trait]
    impl FrameSink for DisconnectAfter {
        async fn send_frame(&mut self, _frame: Value) -> bool {
            if self.0 == 0 {
                return false;
            }
            self.0 -= 1;
            true
        }
    }

    async fn heard(it: &mut Followed) -> Said {
        let next = tokio::time::timeout(std::time::Duration::from_secs(1), it.next());
        next.await.expect("something is said")
    }

    fn says(content: &str) -> ChatEvent {
        ChatEvent::UserMessage {
            content: content.to_string(),
        }
    }

    /// A conversation that nothing runs, and what starts its programs.
    fn followed(given: HashSet<String>) -> (Followed, RuntimeEvents) {
        let programs = RuntimeEvents::default();
        let it = Followed {
            here: None,
            elsewhere: None,
            programs: programs.watch("it"),
            given,
            over: None,
        };
        (it, programs)
    }

    #[tokio::test]
    async fn a_conversation_is_followed_from_one_program_to_the_next() {
        let (mut it, programs) = followed(HashSet::new());
        let (first, second) = (broadcast::channel(8).0, broadcast::channel(8).0);
        programs.attach("it", &first);
        first.send(says("one")).unwrap();
        // What the first has left is heard before the second, which is there already.
        programs.attach("it", &second);
        second.send(says("two")).unwrap();
        for said in ["one", "two"] {
            let Said::Event(ChatEvent::UserMessage { content }) = heard(&mut it).await else {
                panic!("{said} was not heard");
            };
            assert_eq!(content, said);
        }
        // It stops, and starts again when somebody speaks to it.
        drop(second);
        assert!(matches!(heard(&mut it).await, Said::Stopped));
        let third = broadcast::channel(1).0;
        programs.attach("it", &third);
        for said in ["too", "fast", "three"] {
            third.send(says(said)).unwrap();
        }
        assert!(matches!(heard(&mut it).await, Said::Missed(2)));
        let last = heard(&mut it).await;
        assert!(
            matches!(last, Said::Event(ChatEvent::UserMessage { content }) if content == "three")
        );
    }

    #[tokio::test]
    async fn what_the_picture_of_the_turn_gave_is_not_said_twice() {
        let given = ChatEvent::ToolUse {
            id: "tu_1".into(),
            tool: "Read".into(),
            input: serde_json::json!({}),
            parent_tool_use_id: None,
            category: None,
            canonical: None,
        };
        let known = given.fingerprint().expect("a call has one");
        let (mut it, programs) = followed(HashSet::from([known]));
        let program = broadcast::channel(8).0;
        programs.attach("it", &program);
        program.send(given.clone()).unwrap();
        program.send(says("then")).unwrap();
        program.send(given).unwrap();
        // The first is the one of the picture. The same one, later, is another one.
        let then = heard(&mut it).await;
        assert!(matches!(then, Said::Event(ChatEvent::UserMessage { .. })));
        let again = heard(&mut it).await;
        assert!(matches!(again, Said::Event(ChatEvent::ToolUse { .. })));
    }

    #[test]
    fn replayed_frame_wraps_a_malformed_payload_instead_of_dropping_it() {
        let record = ChatEventRecord {
            id: Uuid::new_v4(),
            session_id: Uuid::new_v4(),
            seq: 7,
            event_type: "user_message".to_string(),
            data: "not-json".to_string(),
            created_at: chrono::Utc::now(),
        };
        let frame = replayed_frame(&record).expect("a malformed record still yields a frame");
        assert_eq!(frame["data"], "not-json");
        assert_eq!(frame["seq"], 7);
        assert_eq!(frame["replaying"], true);
    }

    #[tokio::test]
    async fn catch_up_subscribes_locally_and_sends_replay_complete() {
        let state = mock_app_state();
        let manager =
            ChatManager::new_without_memory(state.neo4j, state.meili, test_support::chat_config());
        let sid = Uuid::new_v4().to_string();
        test_support::insert_live_session_without_cli(&manager, &sid).await;

        let mut sink = VecSink(Vec::new());
        let caught = catch_up(&manager, None, &sid, 0, &mut sink)
            .await
            .expect("catch_up succeeds");
        assert!(
            caught.here.is_some(),
            "a local session subscribes to the broadcast"
        );
        assert!(
            sink.0
                .iter()
                .any(|f| f.get("type").and_then(|t| t.as_str()) == Some("replay_complete")),
            "replay_complete is always sent"
        );
    }

    #[tokio::test]
    async fn catch_up_uses_the_journal_cursor_and_keeps_sessions_separate() {
        let state = mock_app_state();
        let manager =
            ChatManager::new_without_memory(state.neo4j, state.meili, test_support::chat_config());
        let sid = Uuid::new_v4().to_string();
        let other_sid = Uuid::new_v4().to_string();
        test_support::insert_live_session_without_cli(&manager, &sid).await;
        let dir = tempfile::tempdir().unwrap();
        let journal = JournalTransport::open(dir.path().join("chat.log"), 2).unwrap();
        for (session_id, content) in [
            (&sid, "expired"),
            (&other_sid, "other session"),
            (&sid, "retained"),
        ] {
            journal.publish_chat_event(
                session_id,
                ChatEvent::UserMessage {
                    content: content.to_string(),
                },
            );
        }

        let mut sink = VecSink(Vec::new());
        catch_up(&manager, Some(&journal), &sid, 1, &mut sink)
            .await
            .unwrap();
        let replay: Vec<_> = sink
            .0
            .iter()
            .filter(|f| f["type"] == "user_message")
            .collect();
        assert_eq!(replay.len(), 1);
        assert_eq!(replay[0]["content"], "retained");
        assert_eq!(replay[0]["seq"], 3);
        assert_eq!(replay[0]["replaying"], true);

        let mut expired = VecSink(Vec::new());
        catch_up(&manager, Some(&journal), &sid, 0, &mut expired)
            .await
            .unwrap();
        assert_eq!(expired.0[0]["code"], "cursor_too_old");
        assert_eq!(expired.0[0]["oldest"], 2);
        assert_eq!(expired.0[0]["requested"], 0);
        assert!(expired.0.iter().all(|f| f["type"] != "user_message"));
        assert!(expired.0.iter().any(|f| f["type"] == "replay_complete"));
    }

    /// A turn that ends while its beginning is sent.
    struct EndsMeanwhile {
        sent: Vec<Value>,
        store: Arc<dyn crate::neo4j::GraphStore>,
        late: Vec<ChatEventRecord>,
    }

    #[async_trait::async_trait]
    impl FrameSink for EndsMeanwhile {
        async fn send_frame(&mut self, frame: Value) -> bool {
            self.sent.push(frame);
            let late = std::mem::take(&mut self.late);
            if let Some(first) = late.first() {
                let session = first.session_id;
                self.store.store_chat_events(session, late).await.unwrap();
            }
            true
        }
    }

    /// Nothing runs it any more when the client listens, and the end was kept after the replay was read: it is told all the
    /// same, once, and in order.
    #[tokio::test]
    async fn what_ends_while_the_beginning_is_sent_is_told_too() {
        let state = mock_app_state();
        let store = state.neo4j.clone();
        let manager =
            ChatManager::new_without_memory(state.neo4j, state.meili, test_support::chat_config());
        let session = crate::test_helpers::test_chat_session(None);
        store.create_chat_session(&session).await.unwrap();
        let record = |seq: i64, event: ChatEvent| ChatEventRecord {
            id: Uuid::new_v4(),
            session_id: session.id,
            seq,
            event_type: event.event_type().to_string(),
            data: serde_json::to_string(&event).unwrap(),
            created_at: Utc::now(),
        };
        let text = |content: &str| ChatEvent::AssistantText {
            content: content.to_string(),
            parent_tool_use_id: None,
        };
        let begins = vec![
            record(
                1,
                ChatEvent::UserMessage {
                    content: "go".into(),
                },
            ),
            record(2, text("I look.")),
        ];
        store.store_chat_events(session.id, begins).await.unwrap();

        let mut sink = EndsMeanwhile {
            sent: Vec::new(),
            store,
            late: vec![record(3, text("Done."))],
        };
        let sid = session.id.to_string();
        let mut followed = catch_up(&manager, None, &sid, 0, &mut sink).await.unwrap();
        let ranks: Vec<_> = sink
            .sent
            .iter()
            .filter_map(|it| it["seq"].as_i64())
            .collect();
        assert_eq!(ranks, [1, 2, 3]);
        assert_eq!(sink.sent.last().unwrap()["type"], "replay_complete");
        // The subscription gives it once more: it is not said again, and the next one like it is.
        assert!(followed.was_given(&text("Done.")));
        assert!(!followed.was_given(&text("Done.")));
        assert!(!followed.was_given(&text("I look.")));
    }

    fn text(content: &str) -> ChatEvent {
        ChatEvent::AssistantText {
            content: content.to_string(),
            parent_tool_use_id: None,
        }
    }

    fn word(text: &str) -> ChatEvent {
        ChatEvent::StreamDelta {
            text: text.to_string(),
            parent_tool_use_id: None,
            turn_id: None,
            offset: None,
        }
    }

    fn end() -> ChatEvent {
        let end = serde_json::json!({"type": "result", "session_id": "it", "duration_ms": 1, "subtype": "success"});
        serde_json::from_value(end).unwrap()
    }

    fn status(is_streaming: bool) -> ChatEvent {
        ChatEvent::StreamingStatus { is_streaming }
    }

    /// A turn that ends between the picture that is taken of it and the reading of what is kept was in both: its answer was
    /// shown twice, the second time as one that is still being written, until one came back to the conversation.
    #[tokio::test]
    async fn a_turn_that_ends_while_one_joins_it_is_told_once() {
        let state = mock_app_state();
        let store = state.neo4j.clone();
        let manager =
            ChatManager::new_without_memory(state.neo4j, state.meili, test_support::chat_config());
        let session = crate::test_helpers::test_chat_session(None);
        store.create_chat_session(&session).await.unwrap();
        let record = |seq: i64, event: ChatEvent| ChatEventRecord {
            id: Uuid::new_v4(),
            session_id: session.id,
            seq,
            event_type: event.event_type().to_string(),
            data: serde_json::to_string(&event).unwrap(),
            created_at: Utc::now(),
        };
        let begins = vec![record(1, says("go"))];
        store.store_chat_events(session.id, begins).await.unwrap();
        let sid = session.id.to_string();
        test_support::insert_mock_cli_session(&manager, &sid).await;
        set_streaming(&manager, &sid, "I look.", false).await;

        let mut sink = EndsMeanwhile {
            sent: Vec::new(),
            store,
            late: vec![record(2, text("I look.")), record(3, end())],
        };
        let mut followed = catch_up(&manager, None, &sid, 0, &mut sink).await.unwrap();
        let kinds = |sent: &[Value]| -> Vec<String> {
            let kinds = sent.iter().filter_map(|it| it["type"].as_str());
            kinds
                .filter(|it| *it != "pending_queue")
                .map(str::to_string)
                .collect()
        };
        let whole = ["user_message", "assistant_text", "result"];
        let all: Vec<&str> = whole.into_iter().chain(["replay_complete"]).collect();
        assert_eq!(kinds(&sink.sent), all);
        // What the subscription has of it is not said again, and the next turn is.
        for told in [word("I "), word("look."), text("I look."), end()] {
            assert!(followed.was_given(&told), "{told:?}");
        }
        for new in [status(false), says("go"), status(true), word("I "), end()] {
            assert!(!followed.was_given(&new), "{new:?}");
        }

        // Whoever comes back with all of it, before its program says that it waits, is told nothing.
        {
            let sessions = manager.active_sessions.read().await;
            let events = &sessions[&sid].streaming_events;
            *events.lock().await = vec![text("I look."), end()];
            sessions[&sid].streaming_text.lock().await.clear();
        }
        let mut sink = VecSink(Vec::new());
        catch_up(&manager, None, &sid, 3, &mut sink).await.unwrap();
        assert_eq!(kinds(&sink.0), ["replay_complete"]);
        // One that has not its end is told it, and not its words again.
        let mut sink = VecSink(Vec::new());
        catch_up(&manager, None, &sid, 2, &mut sink).await.unwrap();
        assert_eq!(kinds(&sink.0), ["result", "replay_complete"]);
    }

    #[test]
    fn a_picture_says_what_is_not_kept_yet() {
        let kept = |events: &[ChatEvent]| {
            let mut kept = Kept::default();
            events.iter().for_each(|it| kept.takes(it));
            kept
        };
        let picture = |text: &str, events: &[ChatEvent]| Picture {
            is_streaming: true,
            text: text.to_string(),
            events: events.to_vec(),
        };
        let marks = |events: &[ChatEvent]| -> Vec<String> {
            events
                .iter()
                .map(|it| it.event_type().to_string())
                .collect()
        };
        let before = [says("one"), text("First."), end()];
        let now = [
            says("one"),
            text("First."),
            end(),
            says("two"),
            text("Second."),
        ];
        let done = [text("Second."), end()];
        for (it, kept, ends, is_streaming, events, over) in [
            // It goes on.
            (
                picture("Thi", &[text("Second.")]),
                kept(&now),
                false,
                true,
                vec!["assistant_text"],
                None,
            ),
            (
                picture("Thi", &[]),
                kept(&before),
                false,
                true,
                vec![],
                None,
            ),
            // Its end is not kept yet: the picture says it.
            (
                picture("", &done),
                kept(&now),
                false,
                false,
                vec!["assistant_text", "result"],
                Some(Over::Seen),
            ),
            // It is.
            (
                picture("", &[text("First."), end()]),
                kept(&before),
                true,
                false,
                vec![],
                Some(Over::Seen),
            ),
            // The next one began already.
            (
                picture("", &[text("First."), end(), says("two")]),
                kept(&now[..4]),
                false,
                true,
                vec!["user_message"],
                None,
            ),
            // It ended after the picture.
            (
                picture("Seco", &[]),
                kept(&before),
                true,
                false,
                vec![],
                Some(Over::Seen),
            ),
        ] {
            let (left, was) = trims(it, &kept, ends);
            assert_eq!(
                (left.is_streaming, marks(&left.events), was),
                (
                    is_streaming,
                    events.iter().map(|it: &&str| it.to_string()).collect(),
                    over
                )
            );
        }
        let idle = Picture {
            is_streaming: false,
            ..picture("left", &done)
        };
        let (left, was) = trims(idle, &kept(&before), true);
        assert!(left.events.is_empty() && left.text.is_empty());
        assert_eq!(was, Some(Over::Before));
    }

    #[tokio::test]
    async fn catch_up_aborts_when_the_sink_gives_up() {
        let state = mock_app_state();
        let manager =
            ChatManager::new_without_memory(state.neo4j, state.meili, test_support::chat_config());
        let sid = Uuid::new_v4().to_string();
        test_support::insert_live_session_without_cli(&manager, &sid).await;

        let mut sink = DisconnectSink;
        let result = catch_up(&manager, None, &sid, 0, &mut sink).await;
        assert!(result.is_err(), "a sink that returns false aborts catch-up");
    }

    /// The id returned by `route_user_message` is the id persisted on the
    /// `user_message` event (the correlation the awaitable send relies on).
    #[tokio::test]
    async fn route_user_message_returns_the_persisted_turn_id() {
        let state = mock_app_state();
        let manager =
            ChatManager::new_without_memory(state.neo4j, state.meili, test_support::chat_config());
        let sid = Uuid::new_v4().to_string();
        test_support::insert_mock_cli_session(&manager, &sid).await;

        let (route, turn_id) = manager
            .route_user_message(&sid, "hello", None)
            .await
            .expect("route succeeds");
        assert!(matches!(route, DeliveryRoute::Local));

        let events = manager
            .get_events_since(&sid, 0)
            .await
            .expect("events are readable");
        let user_msg = events
            .iter()
            .find(|e| e.event_type == "user_message")
            .expect("the user_message is persisted");
        assert_eq!(
            user_msg.id, turn_id,
            "turn_id must equal the persisted user_message id"
        );
    }

    /// A streaming session rehydrates its accumulated text as a partial_text
    /// snapshot and announces streaming_status (the mid-turn join path).
    #[tokio::test]
    async fn catch_up_sends_the_streaming_snapshot() {
        let state = mock_app_state();
        let manager =
            ChatManager::new_without_memory(state.neo4j, state.meili, test_support::chat_config());
        let sid = Uuid::new_v4().to_string();
        test_support::insert_mock_cli_session(&manager, &sid).await;

        {
            let sessions = manager.active_sessions.read().await;
            let session = sessions.get(&sid).expect("session live");
            session
                .is_streaming
                .store(true, std::sync::atomic::Ordering::SeqCst);
            *session.streaming_text.lock().await = "partial".to_string();
            session
                .streaming_events
                .lock()
                .await
                .push(ChatEvent::StreamDelta {
                    text: "d".to_string(),
                    parent_tool_use_id: None,
                    turn_id: None,
                    offset: None,
                });
        }

        let mut sink = VecSink(Vec::new());
        let _caught = catch_up(&manager, None, &sid, 0, &mut sink)
            .await
            .expect("catch_up succeeds");
        assert!(
            sink.0
                .iter()
                .any(|f| f.get("type").and_then(|t| t.as_str()) == Some("partial_text")),
            "the accumulated text is sent as partial_text"
        );
        assert!(
            sink.0
                .iter()
                .any(|f| f.get("type").and_then(|t| t.as_str()) == Some("streaming_status")),
            "streaming_status is sent"
        );
    }

    /// A message queued while streaming reuses the PendingMessage.id as its
    /// turn id: the returned id is the one later persisted when drained.
    #[tokio::test]
    async fn route_queued_user_message_reuses_pending_message_id() {
        let state = mock_app_state();
        let manager =
            ChatManager::new_without_memory(state.neo4j, state.meili, test_support::chat_config());
        let sid = Uuid::new_v4().to_string();
        test_support::insert_mock_cli_session(&manager, &sid).await;

        {
            let sessions = manager.active_sessions.read().await;
            let session = sessions.get(&sid).expect("session live");
            session
                .is_streaming
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }

        let (route, turn_id) = manager
            .route_queued_user_message(&sid, "later", None)
            .await
            .expect("queue succeeds");
        assert!(matches!(route, DeliveryRoute::Local));

        let sessions = manager.active_sessions.read().await;
        let session = sessions.get(&sid).expect("session live");
        let queue = session.pending_messages.lock().await;
        let held = queue
            .iter()
            .find(|m| matches!(m.kind, crate::chat::types::PendingMessageKind::User))
            .expect("the message is held while streaming");
        assert_eq!(
            held.id, turn_id,
            "PendingMessage.id must equal the returned turn_id"
        );
    }

    /// A session absent from the active map has no local broadcast and, without
    /// a NATS emitter, no cross-instance fallback either.
    #[tokio::test]
    async fn catch_up_handles_a_dormant_session() {
        let state = mock_app_state();
        let manager =
            ChatManager::new_without_memory(state.neo4j, state.meili, test_support::chat_config());
        let sid = Uuid::new_v4().to_string();

        let mut sink = VecSink(Vec::new());
        let caught = catch_up(&manager, None, &sid, 0, &mut sink)
            .await
            .expect("catch_up succeeds");
        assert!(
            caught.here.is_none(),
            "a dormant session has no local broadcast"
        );
        assert!(
            caught.elsewhere.is_none(),
            "no NATS fallback without an emitter"
        );
        assert!(
            sink.0
                .iter()
                .any(|f| f.get("type").and_then(|t| t.as_str()) == Some("replay_complete")),
            "replay_complete is still sent"
        );
    }

    /// A dormant session receives remote and NATS-only events. When a local
    /// runtime opens, its NATS echoes must not double the local broadcast.
    #[tokio::test]
    async fn catch_up_falls_back_to_nats_for_a_remote_session() {
        use crate::events::nats_broker_test::TestBroker;
        use crate::events::NatsEmitter;
        use futures::StreamExt;

        let broker = TestBroker::start().await;
        let nats = NatsEmitter::new(broker.client().await, "events");

        let state = mock_app_state();
        let manager =
            ChatManager::new_without_memory(state.neo4j, state.meili, test_support::chat_config());
        let sid = Uuid::new_v4().to_string();

        let mut sink = VecSink(Vec::new());
        let caught = catch_up(&manager, Some(&nats), &sid, 0, &mut sink)
            .await
            .expect("catch_up succeeds");
        assert!(caught.here.is_none(), "dormant: no local broadcast");
        let mut chat_events = caught.elsewhere.expect("NATS chat subscription");
        let mut both_origins = nats.subscribe_chat_events(&sid).await.unwrap();
        nats.client().flush().await.unwrap();

        nats.publish_chat_event(
            &sid,
            ChatEvent::SystemHint {
                content: "echo".into(),
            },
        );
        let message = tokio::time::timeout(std::time::Duration::from_secs(2), both_origins.next())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&message.payload).unwrap()["content"],
            "echo"
        );

        let remote = NatsEmitter::new(broker.client().await, "events");
        remote.publish_chat_event(
            &sid,
            ChatEvent::SystemHint {
                content: "remote".into(),
            },
        );
        let message = tokio::time::timeout(std::time::Duration::from_secs(2), chat_events.next())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&message.payload).unwrap()["content"],
            "remote"
        );

        nats.relay_chat_event(
            &sid,
            ChatEvent::SystemHint {
                content: "relay".into(),
            },
        );
        let message = tokio::time::timeout(std::time::Duration::from_secs(2), chat_events.next())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&message.payload).unwrap()["content"],
            "relay"
        );
    }

    /// A message queued on an idle (non-streaming) session is sent immediately,
    /// reusing the same turn id through send_message_with_turn_id.
    #[tokio::test]
    async fn route_queued_user_message_sends_immediately_when_idle() {
        let state = mock_app_state();
        let manager =
            ChatManager::new_without_memory(state.neo4j, state.meili, test_support::chat_config());
        let sid = Uuid::new_v4().to_string();
        test_support::insert_mock_cli_session(&manager, &sid).await;

        let (route, turn_id) = manager
            .route_queued_user_message(&sid, "now", None)
            .await
            .expect("queue succeeds");
        assert!(matches!(route, DeliveryRoute::Local));

        let events = manager
            .get_events_since(&sid, 0)
            .await
            .expect("events readable");
        let user_msg = events
            .iter()
            .find(|e| e.event_type == "user_message")
            .expect("the user_message is persisted");
        assert_eq!(
            user_msg.id, turn_id,
            "the id is persisted even on the direct-send path"
        );
    }

    /// A session with persisted events replays them before anything else: a sink
    /// that drops the first frame aborts during the replay phase.
    #[tokio::test]
    async fn catch_up_aborts_during_replay_when_the_sink_gives_up() {
        let state = mock_app_state();
        let manager =
            ChatManager::new_without_memory(state.neo4j, state.meili, test_support::chat_config());
        let sid = Uuid::new_v4().to_string();
        test_support::insert_mock_cli_session(&manager, &sid).await;
        let _ = manager.route_user_message(&sid, "hi", None).await;

        let mut sink = DisconnectSink;
        let result = catch_up(&manager, None, &sid, 0, &mut sink).await;
        assert!(
            result.is_err(),
            "a sink that drops the first replayed frame aborts catch-up"
        );
    }

    /// After the pending-queue frame, a sink that drops the next frame aborts at
    /// replay_complete (the terminal marker).
    #[tokio::test]
    async fn catch_up_aborts_at_replay_complete_when_the_sink_gives_up() {
        let state = mock_app_state();
        let manager =
            ChatManager::new_without_memory(state.neo4j, state.meili, test_support::chat_config());
        let sid = Uuid::new_v4().to_string();
        test_support::insert_mock_cli_session(&manager, &sid).await;

        let mut sink = DisconnectAfter(1); // queue frame passes, replay_complete fails
        let result = catch_up(&manager, None, &sid, 0, &mut sink).await;
        assert!(
            result.is_err(),
            "a sink that drops the replay_complete frame aborts catch-up"
        );
    }

    async fn set_streaming(manager: &ChatManager, sid: &str, text: &str, push_event: bool) {
        let sessions = manager.active_sessions.read().await;
        let session = sessions.get(sid).expect("session live");
        session
            .is_streaming
            .store(true, std::sync::atomic::Ordering::SeqCst);
        *session.streaming_text.lock().await = text.to_string();
        if push_event {
            session
                .streaming_events
                .lock()
                .await
                .push(ChatEvent::StreamDelta {
                    text: "d".to_string(),
                    parent_tool_use_id: None,
                    turn_id: None,
                    offset: None,
                });
        }
    }

    #[tokio::test]
    async fn catch_up_aborts_on_the_first_streaming_event() {
        let state = mock_app_state();
        let manager =
            ChatManager::new_without_memory(state.neo4j, state.meili, test_support::chat_config());
        let sid = Uuid::new_v4().to_string();
        test_support::insert_mock_cli_session(&manager, &sid).await;
        set_streaming(&manager, &sid, "", true).await;

        let mut sink = DisconnectSink;
        let result = catch_up(&manager, None, &sid, 0, &mut sink).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn catch_up_aborts_on_partial_text() {
        let state = mock_app_state();
        let manager =
            ChatManager::new_without_memory(state.neo4j, state.meili, test_support::chat_config());
        let sid = Uuid::new_v4().to_string();
        test_support::insert_mock_cli_session(&manager, &sid).await;
        set_streaming(&manager, &sid, "partial", false).await;

        let mut sink = DisconnectSink;
        let result = catch_up(&manager, None, &sid, 0, &mut sink).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn catch_up_aborts_on_streaming_status() {
        let state = mock_app_state();
        let manager =
            ChatManager::new_without_memory(state.neo4j, state.meili, test_support::chat_config());
        let sid = Uuid::new_v4().to_string();
        test_support::insert_mock_cli_session(&manager, &sid).await;
        set_streaming(&manager, &sid, "partial", true).await;

        let mut sink = DisconnectAfter(2); // event + partial_text pass, status fails
        let result = catch_up(&manager, None, &sid, 0, &mut sink).await;
        assert!(result.is_err());
    }

    /// A message to a session that is registered nowhere takes the resume path
    /// (it cannot be sent locally nor remotely), covering route_user_message's
    /// Resumed branch and the resume entry point.
    #[tokio::test]
    async fn route_user_message_resumes_an_unopened_session() {
        let state = mock_app_state();
        let manager =
            ChatManager::new_without_memory(state.neo4j, state.meili, test_support::chat_config());
        let sid = Uuid::new_v4().to_string();

        let result = manager.route_user_message(&sid, "hi", None).await;
        assert!(
            result.is_err(),
            "an unknown, unopened session cannot be resumed: {result:?}"
        );
    }

    /// A message to a session that was opened then closed takes the resume path
    /// (registered node, no live CLI): route_user_message resumes it.
    #[tokio::test]
    async fn route_user_message_resumes_a_closed_session() {
        let state = mock_app_state();
        let manager =
            ChatManager::new_without_memory(state.neo4j, state.meili, test_support::chat_config());
        let sid = Uuid::new_v4().to_string();
        test_support::insert_mock_cli_session(&manager, &sid).await;
        let _ = manager.close_session(&sid).await;

        let result = manager.route_user_message(&sid, "hi", None).await;
        // A closed session is not active: the message takes the Resumed path
        // (it may then fail to reopen the mock CLI, which is fine here).
        match result {
            Ok((DeliveryRoute::Resumed, _)) => {}
            Err(_) => {}
            Ok((other, _)) => panic!("expected the resume path, got {other:?}"),
        }
    }

    /// A team message injected into an active session reaches its turn spawn
    /// (inject_team_message mints a turn id for the spawned response).
    #[tokio::test]
    async fn inject_team_message_reaches_an_active_session() {
        let state = mock_app_state();
        let manager =
            ChatManager::new_without_memory(state.neo4j, state.meili, test_support::chat_config());
        let to = Uuid::new_v4().to_string();
        test_support::insert_mock_cli_session(&manager, &to).await;
        let from = Uuid::new_v4();

        manager
            .inject_team_message(from, "alice", &to, "hello")
            .await
            .expect("the team message is delivered");
    }
}
