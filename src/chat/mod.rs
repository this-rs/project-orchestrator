//! Chat module — conversational interface via Claude Code CLI (Nexus SDK)
//!
//! Provides WebSocket streaming chat with bidirectional communication,
//! event persistence with replay, session management, and auto-resume capabilities.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

pub mod attachment;
pub mod attention;
pub mod cli_auth;
pub mod cli_version;
pub mod compaction_context;
pub mod composer;
pub mod config;
pub mod content_policy;
pub mod continuity;
pub mod control_pump;
pub(crate) mod drain;
pub mod renewal;
pub mod renewal_store;

pub mod activation_registry;
#[cfg(test)]
mod agent_e2e_tests;
pub(crate) mod agent_hooks;
pub mod agent_runtime;
pub mod anchor;
pub mod anchor_resolver;
pub(crate) mod auto_review;
#[cfg(all(test, unix))]
mod auto_sub_live_tests;
#[cfg(all(test, unix))]
mod cancel_e2e_tests;
pub mod cancel_relay;
pub(crate) mod cancelled_parents;
pub mod cost;
pub mod deferred_tools;
pub mod delegation_limits;
pub(crate) mod discussed;
pub mod effort;
#[cfg(test)]
mod effort_tests;
#[cfg(test)]
mod engine_parity_tests;
pub mod enrichment;
pub mod entity_extractor;
pub mod envelope;
/// T9: offline transverse evaluation (labeled fixtures, three arms, leak gate).
#[cfg(test)]
mod eval_transverse;
pub mod event_stream;
pub mod feedback;
pub(crate) mod hook_ledger;
pub mod lasting_rules;
pub mod manager;
pub(crate) mod manual_compaction;
pub mod message_attachments;
pub mod mirror;
pub mod model_catalog;
pub mod neutral_place;
pub mod observation_detector;
pub(crate) mod oob_listener;
pub mod path_detect;
pub mod pending_queue;
pub mod place_confirmation;
pub(crate) mod post_stream;
pub(crate) mod post_tool_hook;
pub mod posture;
pub mod process_env;
pub mod prompt;
pub mod prompt_sections;
pub mod provenance;
pub mod provider;
#[cfg(test)]
mod refs_wiring_tests;
pub mod relay;
pub mod residence;
pub(crate) mod resume_guard;
pub mod retrieval_trigger;
pub mod routing;
#[cfg(test)]
mod routing_modes_e2e_tests;
pub mod segment_state;
pub mod segment_tap;
pub mod session_grants;
pub mod session_pool;
pub mod session_record;
pub(crate) mod skill_hook;
pub(crate) mod spill;
pub mod stages;
pub mod subagent_takeover;
pub(crate) mod subagent_types;
pub(crate) mod subagents;
pub(crate) mod team;
pub(crate) mod tool_clock;
pub mod tree;
pub(crate) mod turn_admission;
pub mod types;
pub mod untrusted;
pub mod viz;
pub mod viz_builder;
#[cfg(test)]
mod wire_contract;

pub use config::{ChatConfig, PermissionConfig};
pub use entity_extractor::{
    extract_entities, validate_entities, EntityType, ExtractedEntity, ExtractionSource,
    ValidatedEntity,
};
pub use manager::{ChatManager, LiveSessionSnapshot};
pub use types::{ChatEvent, ChatRequest, ChatSession, ClientMessage, SessionActivity, SpawnedBy};
