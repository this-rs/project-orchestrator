//! NATS-based event emitter for inter-process event synchronization
//!
//! Publishes CrudEvents to NATS subjects for cross-instance communication.
//! Also handles chat event pub/sub and interrupt signaling via NATS.
//!
//! Fire-and-forget publishing: errors are logged but never block the caller.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use super::types::{CrudEvent, EventEmitter, TransportState};
use crate::chat::types::ChatEvent;
use serde::{Deserialize, Serialize};
use tracing::{debug, warn};
use uuid::Uuid;

use super::chat_transport::{ChatTransport, RelayFailure, StreamingSnapshot};
use super::transport::{Message, Subject, Subscriber};
use futures::StreamExt;

const CHAT_ORIGIN_HEADER: &str = "PO-Chat-Origin";

// ============================================================================
// RPC types for cross-instance chat session routing
// ============================================================================

/// Request payload for cross-instance chat message routing via NATS request/reply.
///
/// Sent by an instance that does NOT own the session to the instance that does.
/// The owning instance processes the message locally and replies with `ChatRpcResponse`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRpcRequest {
    /// The user message content to send
    pub message: String,
    /// Message type: "user_message", "permission_response", "input_response"
    pub message_type: String,
    /// Stable turn id (the id of the persisted `user_message` event). Absent
    /// for an older caller: the receiving instance then mints its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<Uuid>,
}

/// Response payload for cross-instance chat message routing via NATS request/reply.
///
/// Returned by the owning instance after processing (or rejecting) the proxied message.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRpcResponse {
    /// Whether the message was accepted and processing started
    pub success: bool,
    /// Error description if `success` is false
    pub error: Option<String>,
}

/// How long a `cancel_task` asked of another instance waits for the owner's
/// answer. Longer than the 2 s of a message RPC: stopping a task waits for the
/// provider (the native harness calls `TaskStop` of `nexus-tools`, Claude Code
/// may wait for the task's process to be identified).
pub const CANCEL_TASK_RPC_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// NATS event emitter that publishes CrudEvents to NATS subjects.
///
/// Used by both the HTTP server and the MCP server to broadcast mutations
/// to all connected instances (dev, desktop, etc.) via NATS pub/sub.
///
/// Fire-and-forget: publishing never blocks, never panics.
/// If NATS is disconnected, events are silently dropped with a warning log.
#[derive(Clone)]
pub struct NatsEmitter {
    client: async_nats::Client,
    subject_prefix: String,
    chat_origin: String,
    /// How long a cancel relayed to the owner of a session waits for its answer.
    cancel_rpc_timeout: std::time::Duration,
}

fn transport_message(msg: async_nats::Message) -> Message {
    Message {
        payload: msg.payload.to_vec(),
        reply: msg.reply.map(|r| Subject::from(r.into_string())),
    }
}

impl NatsEmitter {
    /// Create a new NatsEmitter with the given NATS client and subject prefix.
    ///
    /// Events will be published to `{prefix}.crud` (e.g. "events.crud").
    pub fn new(client: async_nats::Client, subject_prefix: impl Into<String>) -> Self {
        Self {
            client,
            subject_prefix: subject_prefix.into(),
            chat_origin: Uuid::new_v4().to_string(),
            cancel_rpc_timeout: CANCEL_TASK_RPC_TIMEOUT,
        }
    }

    /// The same emitter, a relayed cancel waiting at most `timeout` for the owner
    /// (tests: a silent owner without waiting the default 10 s).
    pub fn with_cancel_rpc_timeout(mut self, timeout: std::time::Duration) -> Self {
        self.cancel_rpc_timeout = timeout;
        self
    }

    /// Whether the client is currently connected to the server.
    pub fn transport_state(&self) -> TransportState {
        match self.client.connection_state() {
            async_nats::connection::State::Connected => TransportState::Connected,
            _ => TransportState::Disconnected,
        }
    }

    /// Get a reference to the underlying NATS client.
    ///
    /// Useful for creating subscribers or publishing to other subjects
    /// (e.g. chat events, interrupts).
    pub fn client(&self) -> &async_nats::Client {
        &self.client
    }

    /// Publish one payload on a reply subject (a reply inbox received on a
    /// subscription). The subject is opaque to the caller: the conversion to
    /// the transport's own subject type happens here.
    pub async fn publish(
        &self,
        subject: &Subject,
        payload: Vec<u8>,
    ) -> Result<(), async_nats::PublishError> {
        let subject = async_nats::Subject::from(subject.as_str());
        self.client.publish(subject, payload.into()).await
    }

    /// Flush the transport, so a publish already queued reaches the server.
    pub async fn flush(&self) -> Result<(), async_nats::client::FlushError> {
        self.client.flush().await
    }

    /// Get the subject prefix (e.g. "events").
    pub fn subject_prefix(&self) -> &str {
        &self.subject_prefix
    }

    /// Build the CRUD events subject (e.g. "events.crud").
    fn crud_subject(&self) -> String {
        format!("{}.crud", self.subject_prefix)
    }

    /// Build the graph events subject (e.g. "events.graph").
    fn graph_subject(&self) -> String {
        format!("{}.graph", self.subject_prefix)
    }

    // ========================================================================
    // Chat event pub/sub
    // ========================================================================

    /// Build the chat events subject for a session (e.g. "events.chat.{session_id}").
    pub fn chat_subject(&self, session_id: &str) -> String {
        format!("{}.chat.{}", self.subject_prefix, session_id)
    }

    /// Build the interrupt subject for a session (e.g. "events.chat.{session_id}.interrupt").
    pub fn interrupt_subject(&self, session_id: &str) -> String {
        format!("{}.chat.{}.interrupt", self.subject_prefix, session_id)
    }

    /// Build the cancel-tools subject for a session
    /// (e.g. "events.chat.{session_id}.cancel_tools").
    ///
    /// Distinct from `interrupt_subject` because the two have different
    /// semantics: interrupt ends the LLM turn, cancel_tools just kills
    /// the running tool subprocess(es) and lets the agent continue
    /// (T2 of plan 28e9afe3 — see decision d2bf0e7b on T1).
    pub fn cancel_tools_subject(&self, session_id: &str) -> String {
        format!("{}.chat.{}.cancel_tools", self.subject_prefix, session_id)
    }

    /// Publish a ChatEvent that was also emitted on the local runtime's channel.
    ///
    /// Fire-and-forget: errors are logged but never block the caller.
    pub fn publish_chat_event(&self, session_id: &str, event: ChatEvent) {
        self.publish_chat(session_id, event, Some(self.chat_origin.as_str()));
    }

    /// Publish directly to NATS when no local runtime broadcast carries the event.
    pub(crate) fn relay_chat_event(&self, session_id: &str, event: ChatEvent) {
        self.publish_chat(session_id, event, None);
    }

    fn publish_chat(&self, session_id: &str, event: ChatEvent, local_origin: Option<&str>) {
        let client = self.client.clone();
        let subject = self.chat_subject(session_id);
        let mut headers = async_nats::HeaderMap::new();
        if let Some(origin) = local_origin {
            headers.insert(CHAT_ORIGIN_HEADER, origin);
        }

        tokio::spawn(async move {
            match serde_json::to_vec(&event) {
                Ok(payload) => {
                    if let Err(e) = client
                        .publish_with_headers(subject.clone(), headers, payload.into())
                        .await
                    {
                        warn!(
                            subject = %subject,
                            event_type = %event.event_type(),
                            "Failed to publish ChatEvent to NATS: {}",
                            e
                        );
                    } else {
                        debug!(
                            subject = %subject,
                            event_type = %event.event_type(),
                            "ChatEvent published to NATS"
                        );
                    }
                }
                Err(e) => {
                    warn!(
                        event_type = %event.event_type(),
                        "Failed to serialize ChatEvent for NATS: {}",
                        e
                    );
                }
            }
        });
    }

    /// Publish an interrupt signal for a chat session.
    ///
    /// The payload is a simple JSON `{"interrupt": true}` message.
    /// Fire-and-forget: errors are logged but never block the caller.
    pub fn publish_interrupt(&self, session_id: &str) {
        let client = self.client.clone();
        let subject = self.interrupt_subject(session_id);

        tokio::spawn(async move {
            let payload = b"{\"interrupt\":true}";
            if let Err(e) = client
                .publish(subject.clone(), payload.to_vec().into())
                .await
            {
                warn!(
                    subject = %subject,
                    "Failed to publish interrupt to NATS: {}",
                    e
                );
            } else {
                debug!(
                    subject = %subject,
                    "Interrupt published to NATS"
                );
            }
        });
    }

    /// Publish a cancel-tools signal for a chat session (T2 of plan
    /// 28e9afe3). The instance owning the session reacts by calling
    /// `ChatManager::cancel_running_tools` — SIGINT to descendants only,
    /// no turn-ending behaviour. Distinct from `publish_interrupt`.
    ///
    /// Fire-and-forget: errors are logged but never block the caller.
    pub fn publish_cancel_tools(&self, session_id: &str) {
        let client = self.client.clone();
        let subject = self.cancel_tools_subject(session_id);

        tokio::spawn(async move {
            let payload = b"{\"cancel_tools\":true}";
            if let Err(e) = client
                .publish(subject.clone(), payload.to_vec().into())
                .await
            {
                warn!(
                    subject = %subject,
                    "Failed to publish cancel_tools to NATS: {}",
                    e
                );
            } else {
                debug!(
                    subject = %subject,
                    "cancel_tools published to NATS"
                );
            }
        });
    }

    /// Subscribe to chat events for a session from NATS.
    ///
    /// Returns a NATS subscriber that yields messages on `events.chat.{session_id}`.
    /// Each message payload is a JSON-serialized `ChatEvent`.
    pub async fn subscribe_chat_events(&self, session_id: &str) -> anyhow::Result<Subscriber> {
        self.subscribe_chat_events_from(session_id, None).await
    }

    /// Follow other instances while the same client receives local broadcasts.
    pub(crate) async fn subscribe_remote_chat_events(
        &self,
        session_id: &str,
    ) -> anyhow::Result<Subscriber> {
        self.subscribe_chat_events_from(session_id, Some(self.chat_origin.clone()))
            .await
    }

    async fn subscribe_chat_events_from(
        &self,
        session_id: &str,
        exclude_origin: Option<String>,
    ) -> anyhow::Result<Subscriber> {
        let subject = self.chat_subject(session_id);
        let subscriber = self.client.subscribe(subject.clone()).await.map_err(|e| {
            anyhow::anyhow!("Failed to subscribe to NATS chat events {}: {}", subject, e)
        })?;
        debug!(subject = %subject, "Subscribed to NATS chat events");
        Ok(Subscriber::from_stream(subscriber.filter_map(move |msg| {
            let from_this_instance = exclude_origin.as_deref().is_some_and(|origin| {
                msg.headers
                    .as_ref()
                    .and_then(|headers| headers.get(CHAT_ORIGIN_HEADER))
                    .is_some_and(|header| header.as_str() == origin)
            });
            std::future::ready((!from_this_instance).then(|| transport_message(msg)))
        })))
    }

    // ========================================================================
    // Streaming snapshot request/reply (for cross-instance mid-stream join)
    // ========================================================================

    /// Build the snapshot request subject for a session (e.g. "events.chat.{session_id}.snapshot").
    pub fn snapshot_subject(&self, session_id: &str) -> String {
        format!("{}.chat.{}.snapshot", self.subject_prefix, session_id)
    }

    /// Request a streaming snapshot from the instance that owns the session.
    ///
    /// Uses NATS request/reply: sends a request on `events.chat.{session_id}.snapshot`
    /// and waits for the owning instance to reply with the snapshot payload.
    /// Returns `None` if no reply within timeout or deserialization fails.
    pub async fn request_streaming_snapshot(&self, session_id: &str) -> Option<StreamingSnapshot> {
        let subject = self.snapshot_subject(session_id);
        match tokio::time::timeout(
            std::time::Duration::from_secs(2),
            self.client.request(subject.clone(), "snapshot".into()),
        )
        .await
        {
            Ok(Ok(reply)) => match serde_json::from_slice::<StreamingSnapshot>(&reply.payload) {
                Ok(snapshot) => {
                    debug!(
                        subject = %subject,
                        is_streaming = snapshot.is_streaming,
                        text_len = snapshot.partial_text.len(),
                        events_count = snapshot.events.len(),
                        "Received streaming snapshot from remote instance"
                    );
                    Some(snapshot)
                }
                Err(e) => {
                    warn!(
                        subject = %subject,
                        "Failed to deserialize streaming snapshot: {}",
                        e
                    );
                    None
                }
            },
            Ok(Err(e)) => {
                debug!(
                    subject = %subject,
                    "No snapshot reply (session may not be active remotely): {}",
                    e
                );
                None
            }
            Err(_) => {
                debug!(
                    subject = %subject,
                    "Snapshot request timed out (session may not be active remotely)"
                );
                None
            }
        }
    }

    /// Subscribe to snapshot requests for a session.
    ///
    /// The owning instance subscribes and replies with the current streaming state.
    pub async fn subscribe_snapshot_requests(
        &self,
        session_id: &str,
    ) -> anyhow::Result<Subscriber> {
        let subject = self.snapshot_subject(session_id);
        let subscriber = self.client.subscribe(subject.clone()).await.map_err(|e| {
            anyhow::anyhow!(
                "Failed to subscribe to NATS snapshot requests {}: {}",
                subject,
                e
            )
        })?;
        debug!(subject = %subject, "Subscribed to NATS snapshot requests");
        Ok(Subscriber::from_stream(subscriber.map(transport_message)))
    }

    /// Subscribe to interrupt signals for a session from NATS.
    ///
    /// Returns a NATS subscriber that yields messages on `events.chat.{session_id}.interrupt`.
    pub async fn subscribe_interrupt(&self, session_id: &str) -> anyhow::Result<Subscriber> {
        let subject = self.interrupt_subject(session_id);
        let subscriber = self.client.subscribe(subject.clone()).await.map_err(|e| {
            anyhow::anyhow!("Failed to subscribe to NATS interrupt {}: {}", subject, e)
        })?;
        debug!(subject = %subject, "Subscribed to NATS interrupt");
        Ok(Subscriber::from_stream(subscriber.map(transport_message)))
    }

    /// Subscribe to cancel-tools signals for a session from NATS (T2 of
    /// plan 28e9afe3). Subject: `events.chat.{session_id}.cancel_tools`.
    pub async fn subscribe_cancel_tools(&self, session_id: &str) -> anyhow::Result<Subscriber> {
        let subject = self.cancel_tools_subject(session_id);
        let subscriber = self.client.subscribe(subject.clone()).await.map_err(|e| {
            anyhow::anyhow!(
                "Failed to subscribe to NATS cancel_tools {}: {}",
                subject,
                e
            )
        })?;
        debug!(subject = %subject, "Subscribed to NATS cancel_tools");
        Ok(Subscriber::from_stream(subscriber.map(transport_message)))
    }

    // ========================================================================
    // cancel_task: request/reply (the owner answers what it did, or why not)
    // ========================================================================

    /// Build the cancel-task subject for a session
    /// (e.g. "events.chat.{session_id}.cancel_task").
    pub fn cancel_task_subject(&self, session_id: &str) -> String {
        format!("{}.chat.{}.cancel_task", self.subject_prefix, session_id)
    }

    /// Asks the instance that owns a session to cancel (request on `subject`,
    /// `payload` as JSON, answers on a private inbox) and returns its raw answer, or
    /// why there is none: nobody subscribes ([`RelayFailure::NoResponders`], what NATS
    /// answers at once), no answer within the emitter's cancel timeout
    /// ([`RelayFailure::TimedOut`]), or the transport failed.
    ///
    /// Several instances may answer (one that just lost the session, the one that
    /// holds it now): an answer `is_provisional` says is only kept if no other
    /// answer comes within `grace` after it (capped by the cancel timeout;
    /// `Duration::MAX`: until it) — a real answer always wins over it.
    pub async fn request_cancel(
        &self,
        subject: String,
        payload: serde_json::Value,
        is_provisional: &(dyn Fn(&[u8]) -> bool + Sync),
        grace: std::time::Duration,
    ) -> Result<Vec<u8>, RelayFailure> {
        let transport = |e: &dyn std::fmt::Display| RelayFailure::Transport(e.to_string());
        let inbox = self.client.new_inbox();
        let mut answers = self
            .client
            .subscribe(inbox.clone())
            .await
            .map_err(|e| transport(&e))?;
        let body = serde_json::to_vec(&payload).unwrap_or_default();
        self.client
            .publish_with_reply(subject.clone(), inbox, body.into())
            .await
            .map_err(|e| transport(&e))?;
        self.client.flush().await.map_err(|e| transport(&e))?;
        let deadline = tokio::time::Instant::now() + self.cancel_rpc_timeout;
        let mut until = deadline;
        let mut provisional: Option<Vec<u8>> = None;
        loop {
            match tokio::time::timeout_at(until, answers.next()).await {
                Ok(Some(msg)) => {
                    if msg.status == Some(async_nats::StatusCode::NO_RESPONDERS) {
                        if provisional.is_none() {
                            debug!(subject = %subject, "cancel request: no responders");
                            return Err(RelayFailure::NoResponders);
                        }
                        continue;
                    }
                    let bytes = msg.payload.to_vec();
                    if is_provisional(&bytes) {
                        if provisional.is_none() {
                            provisional = Some(bytes);
                            // `grace` may be `Duration::MAX` (until the deadline).
                            until = tokio::time::Instant::now()
                                .checked_add(grace)
                                .map_or(deadline, |end| deadline.min(end));
                        }
                        continue;
                    }
                    return Ok(bytes);
                }
                Ok(None) => return Err(RelayFailure::Transport("inbox closed".to_string())),
                Err(_) => {
                    return provisional.ok_or_else(|| {
                        debug!(subject = %subject, "cancel request timed out");
                        RelayFailure::TimedOut
                    })
                }
            }
        }
    }

    /// Subscribe to cancel-task requests for a session (the owning instance
    /// answers each on its reply subject).
    pub async fn subscribe_cancel_task(&self, session_id: &str) -> anyhow::Result<Subscriber> {
        let subject = self.cancel_task_subject(session_id);
        let subscriber = self.client.subscribe(subject.clone()).await.map_err(|e| {
            anyhow::anyhow!("Failed to subscribe to NATS cancel_task {}: {}", subject, e)
        })?;
        debug!(subject = %subject, "Subscribed to NATS cancel_task");
        Ok(Subscriber::from_stream(subscriber.map(transport_message)))
    }

    // ========================================================================
    // RPC: cross-instance chat message routing
    // ========================================================================

    /// Build the RPC send subject for a session (e.g. "rpc.chat.{session_id}.send").
    ///
    /// Used for cross-instance message proxying via NATS request/reply.
    pub fn rpc_send_subject(&self, session_id: &str) -> String {
        format!("rpc.chat.{}.send", session_id)
    }

    /// Request a remote instance to send a message to a session it owns.
    ///
    /// Uses NATS request/reply: sends a `ChatRpcRequest` on `rpc.chat.{session_id}.send`
    /// and waits for the owning instance to reply with `ChatRpcResponse`.
    /// Returns `None` if no reply within timeout (2s) or deserialization fails.
    ///
    /// Fire-and-forget safe: never panics, never blocks longer than the timeout.
    pub async fn request_send_message(
        &self,
        session_id: &str,
        message: &str,
        message_type: &str,
        turn_id: Option<Uuid>,
    ) -> Option<ChatRpcResponse> {
        let subject = self.rpc_send_subject(session_id);
        let request = ChatRpcRequest {
            message: message.to_string(),
            message_type: message_type.to_string(),
            turn_id,
        };

        let payload = match serde_json::to_vec(&request) {
            Ok(p) => p,
            Err(e) => {
                warn!(
                    subject = %subject,
                    "Failed to serialize ChatRpcRequest: {}", e
                );
                return None;
            }
        };

        match tokio::time::timeout(
            std::time::Duration::from_secs(2),
            self.client.request(subject.clone(), payload.into()),
        )
        .await
        {
            Ok(Ok(reply)) => match serde_json::from_slice::<ChatRpcResponse>(&reply.payload) {
                Ok(response) => {
                    debug!(
                        subject = %subject,
                        success = response.success,
                        "Received ChatRpcResponse from remote instance"
                    );
                    Some(response)
                }
                Err(e) => {
                    warn!(
                        subject = %subject,
                        "Failed to deserialize ChatRpcResponse: {}", e
                    );
                    None
                }
            },
            Ok(Err(e)) => {
                debug!(
                    subject = %subject,
                    "No RPC reply (session may not be active remotely): {}", e
                );
                None
            }
            Err(_) => {
                debug!(
                    subject = %subject,
                    "RPC request timed out (no instance owns this session)"
                );
                None
            }
        }
    }

    /// Subscribe to RPC send requests for a session.
    ///
    /// The owning instance subscribes and processes incoming messages,
    /// then replies with `ChatRpcResponse`.
    pub async fn subscribe_rpc_send(&self, session_id: &str) -> anyhow::Result<Subscriber> {
        let subject = self.rpc_send_subject(session_id);
        let subscriber = self.client.subscribe(subject.clone()).await.map_err(|e| {
            anyhow::anyhow!("Failed to subscribe to NATS RPC send {}: {}", subject, e)
        })?;
        debug!(subject = %subject, "Subscribed to NATS RPC send requests");
        Ok(Subscriber::from_stream(subscriber.map(transport_message)))
    }

    /// Subscribe to CRUD events from NATS.
    ///
    /// Returns a NATS subscriber that yields messages on `events.crud`.
    /// Each message payload is a JSON-serialized `CrudEvent`.
    pub async fn subscribe_crud_events(&self) -> anyhow::Result<Subscriber> {
        let subject = self.crud_subject();
        let subscriber = self.client.subscribe(subject.clone()).await.map_err(|e| {
            anyhow::anyhow!("Failed to subscribe to NATS CRUD events {}: {}", subject, e)
        })?;
        debug!(subject = %subject, "Subscribed to NATS CRUD events");
        Ok(Subscriber::from_stream(subscriber.map(transport_message)))
    }

    /// Publish a graph event to NATS (fire-and-forget, like CRUD `emit`).
    pub fn publish_graph_event(&self, event: &crate::events::GraphEvent) {
        let client = self.client.clone();
        let subject = self.graph_subject();
        let event = event.clone();
        tokio::spawn(async move {
            match serde_json::to_vec(&event) {
                Ok(payload) => {
                    if let Err(e) = client.publish(subject.clone(), payload.into()).await {
                        warn!(subject = %subject, "Failed to publish graph event: {}", e);
                    }
                }
                Err(e) => warn!("Failed to serialize graph event: {}", e),
            }
        });
    }

    /// Subscribe to NATS graph events (e.g. "events.graph").
    pub async fn subscribe_graph_events(&self) -> anyhow::Result<Subscriber> {
        let subject = self.graph_subject();
        let subscriber = self.client.subscribe(subject.clone()).await.map_err(|e| {
            anyhow::anyhow!(
                "Failed to subscribe to NATS graph events {}: {}",
                subject,
                e
            )
        })?;
        debug!(subject = %subject, "Subscribed to NATS graph events");
        Ok(Subscriber::from_stream(subscriber.map(transport_message)))
    }
}

impl EventEmitter for NatsEmitter {
    fn emit(&self, event: CrudEvent) {
        let client = self.client.clone();
        let subject = self.crud_subject();

        tokio::spawn(async move {
            match serde_json::to_vec(&event) {
                Ok(payload) => {
                    if let Err(e) = client.publish(subject.clone(), payload.into()).await {
                        warn!(
                            subject = %subject,
                            entity_type = ?event.entity_type,
                            action = ?event.action,
                            "Failed to publish event to NATS: {}",
                            e
                        );
                    } else {
                        debug!(
                            subject = %subject,
                            entity_type = ?event.entity_type,
                            action = ?event.action,
                            entity_id = %event.entity_id,
                            "CrudEvent published to NATS"
                        );
                    }
                }
                Err(e) => {
                    warn!(
                        entity_type = ?event.entity_type,
                        action = ?event.action,
                        "Failed to serialize CrudEvent for NATS: {}",
                        e
                    );
                }
            }
        });
    }
}

/// Connect to a NATS server.
///
/// Returns a connected `async_nats::Client` ready for publishing and subscribing.
pub async fn connect_nats(url: &str) -> anyhow::Result<async_nats::Client> {
    let client = async_nats::connect(url)
        .await
        .map_err(|e| anyhow::anyhow!("Failed to connect to NATS at {}: {}", url, e))?;
    tracing::info!("Connected to NATS at {}", url);
    Ok(client)
}

// ============================================================================
// ChatTransport adapter over the existing NATS emitter
// ============================================================================

/// The chat transport is NATS when NATS is configured: every operation
/// delegates to the existing `NatsEmitter` method, so the wire behaviour is
/// byte-for-byte what it was before the trait existed.
#[async_trait::async_trait]
impl ChatTransport for NatsEmitter {
    fn publish_chat_event(&self, session_id: &str, event: ChatEvent) {
        NatsEmitter::publish_chat_event(self, session_id, event);
    }

    async fn subscribe_chat_events(&self, session_id: &str) -> anyhow::Result<Subscriber> {
        NatsEmitter::subscribe_chat_events(self, session_id).await
    }

    fn relay_chat_event(&self, session_id: &str, event: ChatEvent) {
        NatsEmitter::relay_chat_event(self, session_id, event);
    }

    async fn subscribe_remote_chat_events(&self, session_id: &str) -> anyhow::Result<Subscriber> {
        NatsEmitter::subscribe_remote_chat_events(self, session_id).await
    }

    fn publish_chat_interrupt(&self, session_id: &str) {
        NatsEmitter::publish_interrupt(self, session_id);
    }

    async fn subscribe_chat_interrupt(&self, session_id: &str) -> anyhow::Result<Subscriber> {
        NatsEmitter::subscribe_interrupt(self, session_id).await
    }

    fn publish_cancel_tools(&self, session_id: &str) {
        NatsEmitter::publish_cancel_tools(self, session_id);
    }

    async fn subscribe_cancel_tools(&self, session_id: &str) -> anyhow::Result<Subscriber> {
        NatsEmitter::subscribe_cancel_tools(self, session_id).await
    }

    async fn request_streaming_snapshot(&self, session_id: &str) -> Option<StreamingSnapshot> {
        NatsEmitter::request_streaming_snapshot(self, session_id).await
    }

    async fn subscribe_snapshot_requests(&self, session_id: &str) -> anyhow::Result<Subscriber> {
        NatsEmitter::subscribe_snapshot_requests(self, session_id).await
    }

    async fn publish(&self, subject: &Subject, payload: Vec<u8>) -> anyhow::Result<()> {
        NatsEmitter::publish(self, subject, payload)
            .await
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    async fn flush(&self) -> anyhow::Result<()> {
        NatsEmitter::flush(self)
            .await
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn transport_state(&self) -> TransportState {
        NatsEmitter::transport_state(self)
    }

    fn cancel_tools_subject(&self, session_id: &str) -> String {
        NatsEmitter::cancel_tools_subject(self, session_id)
    }

    fn cancel_task_subject(&self, session_id: &str) -> String {
        NatsEmitter::cancel_task_subject(self, session_id)
    }

    async fn subscribe_cancel_task(&self, session_id: &str) -> anyhow::Result<Subscriber> {
        NatsEmitter::subscribe_cancel_task(self, session_id).await
    }

    async fn subscribe_rpc_send(&self, session_id: &str) -> anyhow::Result<Subscriber> {
        NatsEmitter::subscribe_rpc_send(self, session_id).await
    }
    async fn request_send_message(
        &self,
        session_id: &str,
        message: &str,
        message_type: &str,
        turn_id: Option<Uuid>,
    ) -> Option<ChatRpcResponse> {
        NatsEmitter::request_send_message(self, session_id, message, message_type, turn_id).await
    }

    fn request_cancel<'a>(
        &'a self,
        subject: String,
        payload: serde_json::Value,
        is_provisional: &'a (dyn Fn(&[u8]) -> bool + Sync),
        grace: std::time::Duration,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<Vec<u8>, RelayFailure>> + Send + 'a>,
    > {
        Box::pin(async move {
            NatsEmitter::request_cancel(self, subject, payload, is_provisional, grace).await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::{CrudAction, EntityType};
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    // ========================================================================
    // Subject construction
    // ========================================================================

    #[test]
    fn test_crud_subject() {
        let subject_prefix = "events";
        let subject = format!("{}.crud", subject_prefix);
        assert_eq!(subject, "events.crud");
    }

    #[test]
    fn test_subject_prefix_custom() {
        let prefix = "myapp.events";
        let subject = format!("{}.crud", prefix);
        assert_eq!(subject, "myapp.events.crud");
    }

    #[test]
    fn test_chat_subject() {
        let prefix = "events";
        let session_id = "abc-123";
        let subject = format!("{}.chat.{}", prefix, session_id);
        assert_eq!(subject, "events.chat.abc-123");
    }

    #[test]
    fn test_interrupt_subject() {
        let prefix = "events";
        let session_id = "abc-123";
        let subject = format!("{}.chat.{}.interrupt", prefix, session_id);
        assert_eq!(subject, "events.chat.abc-123.interrupt");
    }

    #[test]
    fn test_cancel_tools_subject() {
        // T2 of plan 28e9afe3 — distinct subject from interrupt because
        // the two have different semantics (cancel_tools preserves the
        // turn, interrupt ends it).
        let prefix = "events";
        let session_id = "abc-123";
        let subject = format!("{}.chat.{}.cancel_tools", prefix, session_id);
        assert_eq!(subject, "events.chat.abc-123.cancel_tools");
        assert_ne!(
            subject,
            format!("{}.chat.{}.interrupt", prefix, session_id),
            "cancel_tools subject must NOT collide with interrupt subject"
        );
    }

    #[test]
    fn test_chat_subject_with_custom_prefix() {
        let prefix = "po.dev";
        let session_id = "sess-456";
        let subject = format!("{}.chat.{}", prefix, session_id);
        assert_eq!(subject, "po.dev.chat.sess-456");

        let interrupt = format!("{}.chat.{}.interrupt", prefix, session_id);
        assert_eq!(interrupt, "po.dev.chat.sess-456.interrupt");
    }

    // ========================================================================
    // Serialization
    // ========================================================================

    #[test]
    fn test_crud_event_serialization_for_nats() {
        let event = CrudEvent::new(EntityType::Plan, CrudAction::Created, "plan-123")
            .with_payload(serde_json::json!({"title": "Test Plan"}))
            .with_project_id("proj-456");

        let payload = serde_json::to_vec(&event).unwrap();
        let deserialized: CrudEvent = serde_json::from_slice(&payload).unwrap();

        assert_eq!(deserialized.entity_type, EntityType::Plan);
        assert_eq!(deserialized.action, CrudAction::Created);
        assert_eq!(deserialized.entity_id, "plan-123");
        assert_eq!(deserialized.project_id.as_deref(), Some("proj-456"));
    }

    #[test]
    fn test_chat_event_serialization_for_nats() {
        // Verify all ChatEvent variants serialize/deserialize correctly for NATS
        let events = vec![
            ChatEvent::UserMessage {
                content: "Hello".into(),
            },
            ChatEvent::AssistantText {
                content: "Hi there!".into(),
                parent_tool_use_id: None,
            },
            ChatEvent::Thinking {
                content: "Let me think...".into(),
                parent_tool_use_id: None,
            },
            ChatEvent::ToolUse {
                id: "tu_1".into(),
                tool: "create_plan".into(),
                input: serde_json::json!({"title": "Plan"}),
                parent_tool_use_id: None,
                category: None,
                canonical: None,
            },
            ChatEvent::ToolResult {
                id: "tu_1".into(),
                result: serde_json::json!({"id": "abc"}),
                is_error: false,
                parent_tool_use_id: None,
            },
            ChatEvent::ToolUseInputResolved {
                id: "tu_1".into(),
                input: serde_json::json!({"title": "Resolved"}),
                parent_tool_use_id: None,
            },
            ChatEvent::PermissionRequest {
                id: "pr_1".into(),
                tool: "bash".into(),
                input: serde_json::json!({"command": "ls"}),
                parent_tool_use_id: None,
                category: None,
                canonical: None,
                tool_use_id: None,
                always: None,
                consent: None,
            },
            ChatEvent::Result {
                session_id: "sess-1".into(),
                duration_ms: 5000,
                cost_usd: Some(0.15),
                subtype: "success".into(),
                is_error: false,
                num_turns: None,
                result_text: None,
                cost: None,
                usage: None,
                model: None,
                stop_reason: None,
                error_code: None,
                error_message: None,
            },
            ChatEvent::StreamDelta {
                text: "tok".into(),
                parent_tool_use_id: None,
                turn_id: None,
                offset: None,
            },
            ChatEvent::StreamingStatus { is_streaming: true },
            ChatEvent::Error {
                message: "fail".into(),
                parent_tool_use_id: None,
                code: None,
                reason: None,
                index: None,
                request_id: None,
                image_diagnostic: None,
            },
        ];

        for event in &events {
            let payload = serde_json::to_vec(event).unwrap();
            let deserialized: ChatEvent = serde_json::from_slice(&payload).unwrap();
            assert_eq!(event.event_type(), deserialized.event_type());
        }
    }

    // ========================================================================
    // RPC subject construction + serialization
    // ========================================================================

    #[test]
    fn test_rpc_send_subject() {
        let prefix = "events";
        let session_id = "abc-123";
        let subject = format!("rpc.chat.{}.send", session_id);
        assert_eq!(subject, "rpc.chat.abc-123.send");

        // Verify it doesn't use the prefix (RPC subjects are global)
        let subject2 = format!("rpc.chat.{}.send", "sess-456");
        assert_eq!(subject2, "rpc.chat.sess-456.send");

        // Ensure prefix is NOT included (RPC uses a separate namespace)
        assert!(!subject.contains(prefix));
    }

    #[test]
    fn test_rpc_request_serialization() {
        let request = ChatRpcRequest {
            message: "Hello world".to_string(),
            message_type: "user_message".to_string(),
            turn_id: None,
        };

        let payload = serde_json::to_vec(&request).unwrap();
        let deserialized: ChatRpcRequest = serde_json::from_slice(&payload).unwrap();

        assert_eq!(deserialized.message, "Hello world");
        assert_eq!(deserialized.message_type, "user_message");
    }

    #[test]
    fn test_rpc_response_serialization_success() {
        let response = ChatRpcResponse {
            success: true,
            error: None,
        };

        let payload = serde_json::to_vec(&response).unwrap();
        let deserialized: ChatRpcResponse = serde_json::from_slice(&payload).unwrap();

        assert!(deserialized.success);
        assert!(deserialized.error.is_none());
    }

    #[test]
    fn test_rpc_response_serialization_error() {
        let response = ChatRpcResponse {
            success: false,
            error: Some("Session not active on this instance".to_string()),
        };

        let payload = serde_json::to_vec(&response).unwrap();
        let deserialized: ChatRpcResponse = serde_json::from_slice(&payload).unwrap();

        assert!(!deserialized.success);
        assert_eq!(
            deserialized.error.as_deref(),
            Some("Session not active on this instance")
        );
    }

    #[test]
    fn test_rpc_request_all_message_types() {
        // Verify all expected message_type values roundtrip correctly
        for msg_type in &["user_message", "permission_response", "input_response"] {
            let request = ChatRpcRequest {
                message: "test".to_string(),
                message_type: msg_type.to_string(),
                turn_id: None,
            };
            let payload = serde_json::to_vec(&request).unwrap();
            let deserialized: ChatRpcRequest = serde_json::from_slice(&payload).unwrap();
            assert_eq!(deserialized.message_type, *msg_type);
        }
    }

    // ========================================================================
    // Other
    // ========================================================================

    #[test]
    fn test_interrupt_payload() {
        // Verify the interrupt payload is valid JSON
        let payload = b"{\"interrupt\":true}";
        let parsed: serde_json::Value = serde_json::from_slice(payload).unwrap();
        assert_eq!(parsed["interrupt"], true);
    }
}
