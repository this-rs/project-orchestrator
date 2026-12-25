//! # Event System — Real-time CRUD & Graph Notifications
//!
//! This module provides the complete event infrastructure for the Project Orchestrator.
//! Events are emitted **after every successful mutation** and broadcast to WebSocket
//! clients for real-time UI updates and to NATS for cross-instance sync.
//!
//! ## Architecture
//!
//! ```text
//! Handler (mutation) ──► HybridEmitter ──┬──► EventBus (local broadcast) ──► WebSocket clients
//!                                        └──► NatsEmitter (inter-process) ──► Other PO instances
//! ```
//!
//! ## Components
//!
//! - [`CrudEvent`] — typed event emitted after every entity mutation
//! - [`GraphEvent`] — fine-grained graph mutation event for visualization
//! - [`EventBus`] — `tokio::sync::broadcast` channel for local distribution
//! - [`NatsEmitter`] — NATS JetStream publisher for cross-instance sync
//! - [`HybridEmitter`] — combines local + NATS, implements [`EventEmitter`]
//! - [`EventEmitter`] trait — polymorphic dispatch with convenience methods
//!
//! ## Coverage Matrix — EntityType × CrudAction
//!
//! | EntityType        | Created | Updated | Deleted | Linked | Unlinked | Synced | StatusChanged | Handler(s)                    |
//! |-------------------|---------|---------|---------|--------|----------|--------|---------------|-------------------------------|
//! | Project           | ✅      | ✅      | ✅      | —      | —        | ✅     | —             | modules/projects.rs, orchestrator/indexing.rs, orchestrator/runner.rs |
//! | Plan              | ✅      | ✅      | ✅      | ✅     | ✅       | —      | ✅            | modules/plans.rs, runner/runner.rs |
//! | Task              | ✅      | ✅      | ✅      | ✅     | ✅       | —      | ✅            | modules/tasks.rs, modules/plan_runs.rs, runner/runner.rs |
//! | DayPlan           | —       | ✅      | —       | ✅     | ✅       | —      | —             | modules/day_plan.rs           |
//! | Step              | ✅      | ✅      | ✅      | —      | —        | —      | ✅            | modules/tasks.rs              |
//! | Decision          | ✅      | ✅      | ✅      | —      | —        | —      | —             | modules/decisions.rs          |
//! | Constraint        | ✅      | ✅      | ✅      | —      | —        | —      | —             | modules/constraints.rs        |
//! | Commit            | ✅      | —       | —       | ✅     | —        | —      | —             | modules/commits.rs            |
//! | Release           | ✅      | ✅      | ✅      | ✅     | ✅       | —      | ✅            | modules/releases.rs           |
//! | Milestone         | ✅      | ✅      | ✅      | ✅     | ✅       | —      | ✅            | modules/milestones.rs         |
//! | Environment       | ✅      | ✅      | ✅      | —      | —        | —      | —             | modules/environments.rs       |
//! | Deployment        | ✅      | ✅      | —       | —      | —        | —      | ✅            | modules/environments.rs       |
//! | Workspace         | ✅      | ✅      | ✅      | ✅     | ✅       | —      | —             | modules/workspaces.rs         |
//! | WorkspaceMilestone| ✅      | ✅      | ✅      | ✅     | ✅       | —      | —             | modules/workspace_milestones.rs |
//! | Resource          | ✅      | ✅      | ✅      | ✅     | —        | —      | —             | modules/resources.rs          |
//! | Component         | ✅      | ✅      | ✅      | ✅     | ✅       | —      | —             | modules/components.rs         |
//! | Note              | ✅      | ✅      | ✅      | ✅     | ✅       | —      | —             | notes/manager.rs              |
//! | ChatSession       | ✅      | —       | ✅      | —      | —        | —      | —             | chat_handlers.rs              |
//! | ProtocolRun       | ✅      | ✅      | ✅      | —      | —        | —      | —             | modules/protocol_runs.rs, modules/rfcs.rs, notes/manager.rs |
//! | Runner            | ✅      | ✅      | —       | —      | —        | —      | ✅            | runner/runner.rs, modules/plan_runs.rs |
//! | Alert             | ✅      | —       | —       | —      | —        | —      | —             | (system-generated)            |
//! | Persona           | ✅      | ✅      | ✅      | ✅     | ✅       | —      | ✅            | modules/personas.rs           |
//! | Skill             | ✅      | ✅      | ✅      | ✅     | ✅       | —      | ✅            | modules/skills.rs, modules/protocols.rs |
//! | Protocol          | ✅      | ✅      | ✅      | ✅     | ✅       | —      | —             | modules/protocols.rs, modules/skills.rs |
//! | FeatureGraph      | ✅      | —       | ✅      | —      | —        | —      | —             | modules/feature_graphs.rs     |
//! | Episode           | ✅      | —       | —       | —      | —        | —      | —             | episode_handlers.rs           |
//! | AnalysisProfile   | ✅      | —       | ✅      | —      | —        | —      | —             | modules/analysis_profiles.rs  |
//! | Trigger           | ✅      | ✅      | ✅      | —      | —        | —      | —             | modules/event_triggers.rs, modules/triggers.rs |
//! | TopologyRule      | ✅      | —       | ✅      | —      | —        | —      | —             | modules/topology.rs           |
//!
//! ## GraphEvent Coverage
//!
//! | GraphEventType    | Layer      | Emitted by                                          |
//! |-------------------|------------|------------------------------------------------------|
//! | NodeCreated       | Knowledge  | note creation, decision creation                     |
//! | NodeUpdated       | Neural     | energy/staleness updates, reinforcement              |
//! | EdgeCreated       | Neural     | synapse creation (spreading activation)              |
//! | EdgeCreated       | Knowledge  | AFFECTS, LINKED_TO creation                          |
//! | EdgeCreated       | Fabric     | CO_CHANGED computation                               |
//! | EdgeRemoved       | Neural     | synapse pruning (decay)                              |
//! | EdgeRemoved       | Knowledge  | AFFECTS, LINKED_TO removal                           |
//! | Reinforcement     | Neural     | reinforce_neurons (energy boost)                     |
//! | Activation        | Neural     | spreading activation search                          |
//! | CommunityChanged  | Skills     | Louvain recomputation                                |
//! | BatchCreated      | Code       | project sync completion (bulk IMPORTS/CALLS)          |
//! | ScoresUpdated     | Fabric     | update_fabric_scores, bootstrap_knowledge_fabric     |
#[allow(unused_imports)]
use crate::neo4j::traits::*;

pub mod activity;
pub mod attention;
pub mod builtin_triggers;
mod bus;
pub mod chat_transport;
pub mod graph;
mod hybrid;
pub mod ingestion;
pub mod nats;
#[cfg(test)]
pub(crate) mod nats_broker_test;
mod notifier;
pub mod reactions;
pub mod reactor;
pub mod transport;
pub mod trigger;
pub mod trigger_routing;
mod types;

pub use activity::{
    ActivityCategory, ActivityEvent, ActivityHub, ACTIVITY_BROADCAST_CAPACITY,
    ACTIVITY_BUFFER_CAPACITY,
};
pub use bus::EventBus;
pub use chat_transport::{
    build_chat_transport, select_transport, ChatTransport, InMemoryChatTransport, JournalEvent,
    JournalTransport, RelayFailure, ReplayError, StreamingSnapshot, TransportKind,
    DEFAULT_JOURNAL_PATH, DEFAULT_MAX_EVENTS, DEFAULT_TRANSPORT,
};
pub use graph::{ActivationTarget, GraphEvent, GraphEventType, GraphLayer};
pub use hybrid::HybridEmitter;
pub use ingestion::{
    IngestionCounters, IngestionPhase, IngestionProgress, IngestionReporter, IngestionSummary,
    IngestionSynced, INGESTION_PROGRESS_INTERVAL,
};
pub use nats::{connect_nats, ChatRpcRequest, ChatRpcResponse, NatsEmitter};
#[allow(deprecated)]
pub use notifier::EventNotifier;
pub use reactions::register_builtin_reactions;
pub use reactor::{EventReactor, ReactorBuilder, ReactorCounters, ReactorStats};
pub use transport::{Message, Subject, Subscriber};
pub use trigger::EventTrigger;
pub use trigger_routing::{RoutingContext, RoutingDecision, TriggerRouter};
pub use types::TransportState;
pub use types::{CrudAction, CrudEvent, EntityType, EventEmitter, RelatedEntity};
