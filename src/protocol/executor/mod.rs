//! Protocol execution engine — drives FSM runs to completion.
//!
//! Provides the [`Executor`] trait for executing protocol state actions,
//! and two concrete implementations:
//! - [`SystemExecutor`]: has a [`Keeper`] do what the actions of a system protocol ask for (no LLM)
//! - [`AgentExecutor`]: Executes business protocol actions via Claude agent sessions.
//!   Uses a fast-path (MCP-style actions → SystemExecutor) and a slow-path
//!   (spawns a Claude session via ChatManager, streams response, extracts trigger).
//!
//! The runner loop ([`super::runner`]) selects the appropriate executor
//! based on the protocol's `protocol_category`.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

pub mod agent;
pub mod system;

use crate::neo4j::traits::GraphStore;
use crate::protocol::{Protocol, ProtocolRun, ProtocolState};
use anyhow::Result;
use async_trait::async_trait;
use uuid::Uuid;

/// Result of executing a protocol state action.
#[derive(Debug, Clone)]
pub struct ExecutionResult {
    /// The trigger to fire for the next transition.
    pub trigger: String,
    /// Optional notes or log messages produced during execution.
    pub notes: Vec<String>,
    /// Whether this execution should be retried (transient failure).
    pub should_retry: bool,
}

/// How a note begins that says of an action that it was not done.
pub(crate) const FAILED: &str = "FAILED: ";

/// Trait for executing protocol state actions.
///
/// Implementors drive a single state's action to completion and return
/// the trigger that should be fired on the FSM to advance to the next state.
#[async_trait]
pub trait Executor: Send + Sync {
    /// Execute the action defined on a protocol state.
    ///
    /// Returns an [`ExecutionResult`] containing the trigger to fire
    /// for the next transition, or an error if execution fails.
    async fn execute_state(
        &self,
        state: &ProtocolState,
        run: &ProtocolRun,
        protocol: &Protocol,
        store: &dyn GraphStore,
    ) -> Result<ExecutionResult>;
}

/// Does what the actions of a protocol ask for, by the names that the `admin` tool gives them.
#[async_trait]
pub trait Keeper: Send + Sync {
    /// Says what was done. An action that it does not know is an error, as one that fails.
    async fn keep(&self, action: &str, said: &[String], project: Option<Uuid>) -> Result<String>;
}

#[cfg(test)]
pub(crate) mod test_keeper {
    use super::*;
    use std::sync::{Arc, Mutex};

    /// Remembers what it was asked for: `name(what follows)`, `for` a project when there is one.
    #[derive(Default)]
    pub(crate) struct Asked(Mutex<Vec<String>>);

    impl Asked {
        pub(crate) fn keeper() -> Arc<Self> {
            Arc::default()
        }

        pub(crate) fn all(&self) -> Vec<String> {
            self.0.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl Keeper for Asked {
        async fn keep(&self, action: &str, said: &[String], of: Option<Uuid>) -> Result<String> {
            anyhow::ensure!(action != "unknown", "no such action");
            let of = of.map(|of| format!(" for {of}")).unwrap_or_default();
            let asked = format!("{action}({}){of}", said.join(", "));
            self.0.lock().unwrap().push(asked.clone());
            Ok(asked)
        }
    }
}
