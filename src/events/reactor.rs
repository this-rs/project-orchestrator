//! # EventReactor — Reactive event processing engine
//!
//! The EventReactor subscribes to the [`EventBus`](super::EventBus) broadcast channel
//! and dispatches matching events to registered reaction handlers. It runs as a background
//! tokio task and is resilient to handler panics.
//!
//! ## Architecture
//!
//! ```text
//! EventBus (broadcast) ──► EventReactor (background loop)
//!                              │
//!                              ├─ Rule 1: Project::Synced  → bootstrap_knowledge_fabric
//!                              ├─ Rule 2: Task::StatusChanged(completed) → check plan progress
//!                              ├─ Rule 3: Plan::StatusChanged(completed) → collect episode
//!                              ├─ Rule N: custom rules...
//!                              └─ Persistent EventTriggers (from Neo4j, refreshed periodically)
//! ```
//!
//! ## Built-in Reactions
//!
//! | EntityType | CrudAction    | Reaction                                    |
//! |------------|---------------|---------------------------------------------|
//! | Project    | Synced        | bootstrap_knowledge_fabric / update_fabric   |
//! | Task       | StatusChanged | Check if all plan tasks completed → auto-complete plan |
//! | Plan       | StatusChanged | Collect episode if protocol run linked       |
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::{broadcast, RwLock};
use tracing::{debug, error, info, warn};
use uuid::Uuid;

use super::trigger::EventTrigger;
use super::types::{CrudAction, CrudEvent, EntityType};
#[allow(unused_imports)]
use crate::neo4j::GraphStore;
use crate::protocol::hooks::Driver;

/// Type alias for async reaction handler functions.
///
/// Each handler receives the event and an opaque context (typically `Arc<ServerState>`).
/// Handlers are `Send + Sync` and return a pinned future.
pub type ReactionFn = Arc<
    dyn Fn(
            CrudEvent,
            Arc<dyn std::any::Any + Send + Sync>,
        ) -> Pin<Box<dyn Future<Output = ()> + Send>>
        + Send
        + Sync,
>;

/// A reaction rule that matches events and dispatches to a handler.
///
/// Both `entity_type` and `action` are optional filters:
/// - `None` means "match any"
/// - `Some(x)` means "match only x"
pub struct ReactionRule {
    /// Human-readable name for logging
    pub name: String,
    /// Filter by entity type (None = match all)
    pub entity_type: Option<EntityType>,
    /// Filter by action (None = match all)
    pub action: Option<CrudAction>,
    /// The async handler to invoke
    pub handler: ReactionFn,
}

impl ReactionRule {
    /// Check if this rule matches the given event.
    pub fn matches(&self, event: &CrudEvent) -> bool {
        let type_match = self
            .entity_type
            .as_ref()
            .is_none_or(|t| t == &event.entity_type);
        let action_match = self.action.as_ref().is_none_or(|a| a == &event.action);
        type_match && action_match
    }
}

impl fmt::Debug for ReactionRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReactionRule")
            .field("name", &self.name)
            .field("entity_type", &self.entity_type)
            .field("action", &self.action)
            .finish()
    }
}

/// Runtime stats for the reactor, accessible from the status endpoint.
#[derive(Debug, Clone)]
pub struct ReactorStats {
    /// Whether the reactor background loop is running
    pub running: bool,
    /// Number of registered rules
    pub rules_count: usize,
    /// Total events received from the bus
    pub events_received: u64,
    /// Total events that matched at least one rule
    pub events_matched: u64,
    /// Total handler invocations (an event can trigger multiple handlers)
    pub handlers_invoked: u64,
    /// Total handler errors (panics caught)
    pub handler_errors: u64,
    /// Number of EventTriggers currently loaded from Neo4j
    pub triggers_loaded: usize,
    /// Total number of EventTrigger firings
    pub triggers_fired: u64,
}

/// Shared counters for the reactor, thread-safe via atomics.
#[derive(Debug)]
pub struct ReactorCounters {
    pub running: AtomicBool,
    pub events_received: AtomicU64,
    pub events_matched: AtomicU64,
    pub handlers_invoked: AtomicU64,
    pub handler_errors: AtomicU64,
    pub triggers_fired: AtomicU64,
}

impl Default for ReactorCounters {
    fn default() -> Self {
        Self {
            running: AtomicBool::new(false),
            events_received: AtomicU64::new(0),
            events_matched: AtomicU64::new(0),
            handlers_invoked: AtomicU64::new(0),
            handler_errors: AtomicU64::new(0),
            triggers_fired: AtomicU64::new(0),
        }
    }
}

impl ReactorCounters {
    /// Snapshot the current counters into a `ReactorStats`.
    pub fn snapshot(&self, rules_count: usize, triggers_loaded: usize) -> ReactorStats {
        ReactorStats {
            running: self.running.load(Ordering::Relaxed),
            rules_count,
            events_received: self.events_received.load(Ordering::Relaxed),
            events_matched: self.events_matched.load(Ordering::Relaxed),
            handlers_invoked: self.handlers_invoked.load(Ordering::Relaxed),
            handler_errors: self.handler_errors.load(Ordering::Relaxed),
            triggers_loaded,
            triggers_fired: self.triggers_fired.load(Ordering::Relaxed),
        }
    }
}

/// What the persistent EventTriggers are read from, and what drives the protocols that they start.
struct TriggerSupport {
    neo4j: Arc<dyn GraphStore>,
    driver: Driver,
}

/// Start the protocol run a fired [`EventTrigger`] points at.
///
/// `triggered_by` is `trigger:<name>` so a run can be traced back to the
/// trigger. Fails (without side effect) when the protocol does not exist or
/// already has a running run (mutual exclusion in `engine::start_run`).
async fn start_trigger_run(
    store: &dyn GraphStore,
    trigger: &EventTrigger,
) -> anyhow::Result<crate::protocol::ProtocolRun> {
    let triggered_by = format!("trigger:{}", trigger.name);
    crate::protocol::engine::start_run(store, trigger.protocol_id, None, None, Some(&triggered_by))
        .await
}

/// The project of what an event tells of. Many do not say it: it is read then, as long as the thing is there.
async fn project_of(store: &dyn GraphStore, event: &CrudEvent) -> anyhow::Result<Option<Uuid>> {
    if let Some(said) = &event.project_id {
        return Ok(said.parse().ok());
    }
    let Ok(id) = event.entity_id.parse::<Uuid>() else {
        return Ok(None);
    };
    let of_task = |task: Uuid| async move {
        let project = store.get_project_for_task(task).await?;
        anyhow::Ok(project.map(|project| project.id))
    };
    Ok(match event.entity_type {
        EntityType::Project => Some(id),
        EntityType::Plan => store.get_plan(id).await?.and_then(|it| it.project_id),
        EntityType::Task => of_task(id).await?,
        EntityType::Step => match store.get_step_parent_task_id(id).await? {
            Some(task) => of_task(task).await?,
            None => None,
        },
        EntityType::Decision => {
            let its = store.get_decision_project_id(id).await?;
            its.and_then(|its| its.parse().ok())
        }
        EntityType::Note => store.get_note(id).await?.and_then(|it| it.project_id),
        EntityType::Milestone => store.get_milestone(id).await?.map(|it| it.project_id),
        EntityType::Release => store.get_release(id).await?.map(|it| it.project_id),
        EntityType::ProtocolRun => match store.get_protocol_run(id).await? {
            Some(run) if run.project_id.is_some() => run.project_id,
            Some(run) => {
                let protocol = store.get_protocol(run.protocol_id).await?;
                protocol.and_then(|protocol| protocol.project_id)
            }
            None => None,
        },
        _ => None,
    })
}

/// Whether this event is what a run of the protocol of this trigger does: a trigger that answered to it would start that
/// protocol again each time it ends, for ever.
async fn is_of_its_own(store: &dyn GraphStore, trigger: &EventTrigger, event: &CrudEvent) -> bool {
    if event.entity_type != EntityType::ProtocolRun {
        return false;
    }
    let Ok(run) = event.entity_id.parse() else {
        return false;
    };
    match store.get_protocol_run(run).await {
        Ok(run) => run.is_some_and(|run| run.protocol_id == trigger.protocol_id),
        Err(error) => {
            warn!(%run, %error, "EventReactor: the run of an event could not be read");
            true
        }
    }
}

/// The EventReactor — subscribes to the event bus and dispatches to handlers.
pub struct EventReactor {
    rules: Vec<ReactionRule>,
    receiver: broadcast::Receiver<CrudEvent>,
    context: Arc<dyn std::any::Any + Send + Sync>,
    counters: Arc<ReactorCounters>,
    /// Cached EventTriggers from Neo4j (refreshed periodically)
    triggers: Arc<RwLock<Vec<EventTrigger>>>,
    /// Cooldown tracker: trigger_id → last fired timestamp
    cooldowns: Arc<RwLock<HashMap<Uuid, Instant>>>,
    /// Trigger support context (None if trigger support not enabled)
    trigger_support: Option<Arc<TriggerSupport>>,
}

impl EventReactor {
    /// Get a reference to the shared counters (for the status endpoint).
    pub fn counters(&self) -> Arc<ReactorCounters> {
        Arc::clone(&self.counters)
    }

    /// Get the number of registered rules.
    pub fn rules_count(&self) -> usize {
        self.rules.len()
    }

    /// Get the shared triggers cache (for stats).
    pub fn triggers(&self) -> Arc<RwLock<Vec<EventTrigger>>> {
        Arc::clone(&self.triggers)
    }

    /// Reload triggers from Neo4j into the cache.
    async fn refresh_triggers(neo4j: &dyn GraphStore, triggers: &RwLock<Vec<EventTrigger>>) {
        match neo4j.list_event_triggers(None, true).await {
            Ok(new_triggers) => {
                let count = new_triggers.len();
                let mut cache = triggers.write().await;
                *cache = new_triggers;
                debug!(count, "EventReactor: refreshed triggers from Neo4j");
            }
            Err(e) => {
                error!(error = %e, "EventReactor: failed to refresh triggers from Neo4j");
            }
        }
    }

    /// Run the reactor loop. This consumes self and runs until the broadcast
    /// channel is closed (all senders dropped) or the task is cancelled.
    pub async fn run(mut self) {
        let rules_count = self.rules.len();
        info!(rules = rules_count, "EventReactor started");
        self.counters.running.store(true, Ordering::Relaxed);

        // If trigger support is enabled, do initial refresh and spawn periodic refresh task
        if let Some(ref support) = self.trigger_support {
            Self::refresh_triggers(support.neo4j.as_ref(), &self.triggers).await;

            let triggers_clone = Arc::clone(&self.triggers);
            let neo4j_clone = Arc::clone(&support.neo4j);
            tokio::spawn(async move {
                let mut interval = tokio::time::interval(Duration::from_secs(30));
                interval.tick().await; // skip the first immediate tick (already refreshed above)
                loop {
                    interval.tick().await;
                    Self::refresh_triggers(neo4j_clone.as_ref(), &triggers_clone).await;
                }
            });
        }

        loop {
            match self.receiver.recv().await {
                Ok(event) => {
                    self.counters
                        .events_received
                        .fetch_add(1, Ordering::Relaxed);

                    let mut matched = false;
                    for rule in &self.rules {
                        if rule.matches(&event) {
                            matched = true;
                            self.counters
                                .handlers_invoked
                                .fetch_add(1, Ordering::Relaxed);

                            let handler = Arc::clone(&rule.handler);
                            let ctx = Arc::clone(&self.context);
                            let event_clone = event.clone();
                            let rule_name = rule.name.clone();
                            let counters = Arc::clone(&self.counters);

                            // Spawn each handler as a separate task for isolation
                            tokio::spawn(async move {
                                let result = tokio::spawn(handler(event_clone, ctx)).await;
                                match result {
                                    Ok(()) => {
                                        debug!(rule = %rule_name, "Reaction handler completed");
                                    }
                                    Err(e) => {
                                        counters.handler_errors.fetch_add(1, Ordering::Relaxed);
                                        error!(
                                            rule = %rule_name,
                                            error = %e,
                                            "Reaction handler panicked"
                                        );
                                    }
                                }
                            });
                        }
                    }

                    // A trigger that one writes, turns off or removes is so from now on, not at the next refresh.
                    // What a trigger that fired tells says what it answered to: nothing changed then.
                    if let Some(support) = &self.trigger_support {
                        if event.entity_type == EntityType::Trigger
                            && event.payload.get("matched_event").is_none()
                        {
                            Self::refresh_triggers(&*support.neo4j, &self.triggers).await;
                        }
                    }

                    // Check persistent EventTriggers (if enabled)
                    // Anti-recursion guard: skip if the event was emitted by a trigger
                    if self.trigger_support.is_some() && event.entity_type != EntityType::Trigger {
                        let triggers = self.triggers.read().await;
                        // Read once, and only when a trigger that would answer is of one project.
                        let mut its_project = None;
                        for trigger in triggers.iter() {
                            if !trigger.enabled {
                                continue;
                            }
                            if !trigger.answers_to(&event) {
                                continue;
                            }
                            if let Some(support) = &self.trigger_support {
                                if trigger.project_scope.is_some() {
                                    if its_project.is_none() {
                                        let its = project_of(&*support.neo4j, &event).await;
                                        let its = its.unwrap_or_else(|error| {
                                            warn!(entity = %event.entity_id, %error,
                                                "EventReactor: the project of an event could not be read");
                                            None
                                        });
                                        its_project = Some(its);
                                    }
                                    if its_project.flatten() != trigger.project_scope {
                                        continue;
                                    }
                                }
                                if is_of_its_own(&*support.neo4j, trigger, &event).await {
                                    continue;
                                }
                            }

                            // Check cooldown
                            let now = Instant::now();
                            let should_fire = {
                                let cooldowns = self.cooldowns.read().await;
                                match cooldowns.get(&trigger.id) {
                                    Some(last_fired) => {
                                        now.duration_since(*last_fired)
                                            >= Duration::from_secs(trigger.cooldown_secs as u64)
                                    }
                                    None => true,
                                }
                            };

                            if !should_fire {
                                debug!(
                                    trigger_name = %trigger.name,
                                    trigger_id = %trigger.id,
                                    "EventTrigger matched but cooldown active, skipping"
                                );
                                continue;
                            }

                            // Update cooldown timestamp
                            {
                                let mut cooldowns = self.cooldowns.write().await;
                                cooldowns.insert(trigger.id, now);
                            }

                            matched = true;
                            self.counters.triggers_fired.fetch_add(1, Ordering::Relaxed);

                            info!(
                                trigger_name = %trigger.name,
                                trigger_id = %trigger.id,
                                protocol_id = %trigger.protocol_id,
                                event_entity = ?event.entity_type,
                                event_action = ?event.action,
                                "EventTrigger fired"
                            );

                            // Start the protocol run the trigger points at. Until this
                            // was wired, a matching trigger only bumped `triggers_fired`
                            // and emitted `Trigger::Created`: no protocol ever started.
                            if let Some(ref support) = self.trigger_support {
                                let (run_id, start_error) = match start_trigger_run(
                                    support.neo4j.as_ref(),
                                    trigger,
                                )
                                .await
                                {
                                    Ok(run) => {
                                        crate::protocol::hooks::spawn_protocol_runner(
                                            Arc::clone(&support.neo4j),
                                            run.id,
                                            support.driver.clone(),
                                        );
                                        (Some(run.id.to_string()), None)
                                    }
                                    Err(e) => {
                                        warn!(
                                            trigger_name = %trigger.name,
                                            trigger_id = %trigger.id,
                                            protocol_id = %trigger.protocol_id,
                                            error = %e,
                                            "EventTrigger fired but its protocol run did not start"
                                        );
                                        (None, Some(e.to_string()))
                                    }
                                };

                                // Emit a CrudEvent for the trigger firing
                                let payload = serde_json::json!({
                                    "trigger_name": trigger.name,
                                    "protocol_id": trigger.protocol_id.to_string(),
                                    "run_id": run_id,
                                    "start_error": start_error,
                                    "matched_event": {
                                        "entity_type": format!("{:?}", event.entity_type),
                                        "action": format!("{:?}", event.action),
                                        "entity_id": event.entity_id,
                                    }
                                });
                                support.driver.events.emit_created(
                                    EntityType::Trigger,
                                    &trigger.id.to_string(),
                                    payload,
                                    event.project_id.clone(),
                                );
                            }
                        }
                    }

                    if matched {
                        self.counters.events_matched.fetch_add(1, Ordering::Relaxed);
                    }
                }
                Err(broadcast::error::RecvError::Lagged(n)) => {
                    warn!(skipped = n, "EventReactor lagged, skipped events");
                }
                Err(broadcast::error::RecvError::Closed) => {
                    info!("EventReactor channel closed, shutting down");
                    break;
                }
            }
        }

        self.counters.running.store(false, Ordering::Relaxed);
        info!("EventReactor stopped");
    }
}

/// Builder for constructing an EventReactor with registered rules.
///
/// # Example
///
/// ```ignore
/// let reactor = ReactorBuilder::new(event_bus.subscribe(), state.clone())
///     .on(
///         "project-synced",
///         Some(EntityType::Project),
///         Some(CrudAction::Synced),
///         Arc::new(|event, ctx| Box::pin(async move {
///             // handle project sync...
///         })),
///     )
///     .build();
///
/// tokio::spawn(reactor.run());
/// ```
pub struct ReactorBuilder {
    rules: Vec<ReactionRule>,
    receiver: broadcast::Receiver<CrudEvent>,
    context: Arc<dyn std::any::Any + Send + Sync>,
    trigger_support: Option<Arc<TriggerSupport>>,
}

impl ReactorBuilder {
    /// Create a new builder with a broadcast receiver and shared context.
    pub fn new(
        receiver: broadcast::Receiver<CrudEvent>,
        context: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Self {
        Self {
            rules: Vec::new(),
            receiver,
            context,
            trigger_support: None,
        }
    }

    /// Register a reaction rule.
    ///
    /// - `name`: human-readable name for logging
    /// - `entity_type`: `Some(X)` to filter, `None` for any
    /// - `action`: `Some(X)` to filter, `None` for any
    /// - `handler`: async handler function
    pub fn on(
        mut self,
        name: impl Into<String>,
        entity_type: Option<EntityType>,
        action: Option<CrudAction>,
        handler: ReactionFn,
    ) -> Self {
        self.rules.push(ReactionRule {
            name: name.into(),
            entity_type,
            action,
            handler,
        });
        self
    }

    /// Enable persistent EventTrigger support.
    ///
    /// When enabled, the reactor will periodically load EventTriggers from Neo4j
    /// and evaluate them against incoming events, in addition to the in-memory
    /// ReactionRules.
    pub fn with_trigger_support(mut self, neo4j: Arc<dyn GraphStore>, driver: Driver) -> Self {
        self.trigger_support = Some(Arc::new(TriggerSupport { neo4j, driver }));
        self
    }

    /// Build the reactor. The counters are returned separately for the status endpoint.
    pub fn build(self) -> (EventReactor, Arc<ReactorCounters>) {
        let counters = Arc::new(ReactorCounters::default());
        let reactor = EventReactor {
            rules: self.rules,
            receiver: self.receiver,
            context: self.context,
            counters: Arc::clone(&counters),
            triggers: Arc::new(RwLock::new(Vec::new())),
            cooldowns: Arc::new(RwLock::new(HashMap::new())),
            trigger_support: self.trigger_support,
        };
        (reactor, counters)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::EventEmitter;
    use crate::protocol::executor::test_keeper::Asked;

    fn driver(events: Arc<dyn EventEmitter>) -> Driver {
        let keeper = Asked::keeper();
        Driver { events, keeper }
    }

    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use std::sync::atomic::AtomicUsize;
    use tokio::time::{sleep, Duration};

    fn make_event(entity_type: EntityType, action: CrudAction) -> CrudEvent {
        CrudEvent::new(entity_type, action, "test-id")
    }

    #[test]
    fn test_rule_matches_exact() {
        let rule = ReactionRule {
            name: "test".into(),
            entity_type: Some(EntityType::Project),
            action: Some(CrudAction::Synced),
            handler: Arc::new(|_, _| Box::pin(async {})),
        };

        assert!(rule.matches(&make_event(EntityType::Project, CrudAction::Synced)));
        assert!(!rule.matches(&make_event(EntityType::Project, CrudAction::Created)));
        assert!(!rule.matches(&make_event(EntityType::Task, CrudAction::Synced)));
    }

    #[test]
    fn test_rule_matches_wildcard_action() {
        let rule = ReactionRule {
            name: "test".into(),
            entity_type: Some(EntityType::Task),
            action: None, // match any action
            handler: Arc::new(|_, _| Box::pin(async {})),
        };

        assert!(rule.matches(&make_event(EntityType::Task, CrudAction::Created)));
        assert!(rule.matches(&make_event(EntityType::Task, CrudAction::Deleted)));
        assert!(!rule.matches(&make_event(EntityType::Plan, CrudAction::Created)));
    }

    #[test]
    fn test_rule_matches_wildcard_entity() {
        let rule = ReactionRule {
            name: "test".into(),
            entity_type: None, // match any entity
            action: Some(CrudAction::StatusChanged),
            handler: Arc::new(|_, _| Box::pin(async {})),
        };

        assert!(rule.matches(&make_event(EntityType::Task, CrudAction::StatusChanged)));
        assert!(rule.matches(&make_event(EntityType::Plan, CrudAction::StatusChanged)));
        assert!(!rule.matches(&make_event(EntityType::Plan, CrudAction::Updated)));
    }

    #[test]
    fn test_rule_matches_wildcard_both() {
        let rule = ReactionRule {
            name: "catch-all".into(),
            entity_type: None,
            action: None,
            handler: Arc::new(|_, _| Box::pin(async {})),
        };

        assert!(rule.matches(&make_event(EntityType::Task, CrudAction::Created)));
        assert!(rule.matches(&make_event(EntityType::Note, CrudAction::Deleted)));
    }

    #[tokio::test]
    async fn test_reactor_receives_and_dispatches() {
        let bus = crate::events::EventBus::default();
        let counter = Arc::new(AtomicUsize::new(0));
        let counter_clone = Arc::clone(&counter);

        let (reactor, counters) = ReactorBuilder::new(
            bus.subscribe(),
            Arc::new(()) as Arc<dyn std::any::Any + Send + Sync>,
        )
        .on(
            "count-tasks",
            Some(EntityType::Task),
            Some(CrudAction::Created),
            Arc::new(move |_event, _ctx| {
                let c = Arc::clone(&counter_clone);
                Box::pin(async move {
                    c.fetch_add(1, Ordering::Relaxed);
                })
            }),
        )
        .build();

        let handle = tokio::spawn(reactor.run());

        // Emit events
        bus.emit_created(EntityType::Task, "t1", serde_json::Value::Null, None);
        bus.emit_created(EntityType::Task, "t2", serde_json::Value::Null, None);
        bus.emit_created(EntityType::Plan, "p1", serde_json::Value::Null, None); // should not match

        sleep(Duration::from_millis(50)).await;

        assert_eq!(counter.load(Ordering::Relaxed), 2);
        assert_eq!(counters.events_received.load(Ordering::Relaxed), 3);
        assert_eq!(counters.events_matched.load(Ordering::Relaxed), 2);
        assert_eq!(counters.handlers_invoked.load(Ordering::Relaxed), 2);

        handle.abort();
    }

    #[tokio::test]
    async fn test_reactor_survives_handler_panic() {
        let bus = crate::events::EventBus::default();
        let counter = Arc::new(AtomicUsize::new(0));
        let counter_clone = Arc::clone(&counter);

        let (reactor, counters) = ReactorBuilder::new(
            bus.subscribe(),
            Arc::new(()) as Arc<dyn std::any::Any + Send + Sync>,
        )
        .on(
            "panic-rule",
            Some(EntityType::Plan),
            Some(CrudAction::Created),
            Arc::new(|_event, _ctx| {
                Box::pin(async move {
                    panic!("intentional test panic");
                })
            }),
        )
        .on(
            "safe-rule",
            Some(EntityType::Task),
            Some(CrudAction::Created),
            Arc::new(move |_event, _ctx| {
                let c = Arc::clone(&counter_clone);
                Box::pin(async move {
                    c.fetch_add(1, Ordering::Relaxed);
                })
            }),
        )
        .build();

        let handle = tokio::spawn(reactor.run());

        // First: trigger the panic handler
        bus.emit_created(EntityType::Plan, "p1", serde_json::Value::Null, None);
        sleep(Duration::from_millis(50)).await;

        // Then: trigger the safe handler — reactor should still be alive
        bus.emit_created(EntityType::Task, "t1", serde_json::Value::Null, None);
        sleep(Duration::from_millis(50)).await;

        assert_eq!(counter.load(Ordering::Relaxed), 1);
        assert!(counters.handler_errors.load(Ordering::Relaxed) >= 1);

        handle.abort();
    }

    /// A persistent EventTrigger that matches an event must START its
    /// protocol: a run appears, tagged `trigger:<name>`, and the
    /// `Trigger::Created` event carries its id. Before the wiring, the reactor
    /// only counted the firing and emitted the event.
    #[tokio::test]
    async fn test_event_trigger_starts_protocol_run() {
        use crate::neo4j::mock::MockGraphStore;
        use crate::protocol::{Protocol, ProtocolCategory, ProtocolState, ProtocolTransition};

        let store = Arc::new(MockGraphStore::new());
        let protocol_id = Uuid::new_v4();
        let start = ProtocolState::start(protocol_id, "Start");
        let done = ProtocolState::terminal(protocol_id, "Done");
        let mut protocol = Protocol::new_full(
            Some(Uuid::new_v4()),
            "triggered",
            "started by an EventTrigger",
            start.id,
            vec![done.id],
            ProtocolCategory::System,
        );
        protocol.id = protocol_id;
        store.upsert_protocol(&protocol).await.unwrap();
        store.upsert_protocol_state(&start).await.unwrap();
        store.upsert_protocol_state(&done).await.unwrap();
        store
            .upsert_protocol_transition(&ProtocolTransition::new(
                protocol_id,
                start.id,
                done.id,
                "complete",
            ))
            .await
            .unwrap();

        let now = chrono::Utc::now();
        let trigger = EventTrigger {
            id: Uuid::new_v4(),
            name: "on-task-created".into(),
            protocol_id,
            entity_type_pattern: Some("task".into()),
            action_pattern: Some("created".into()),
            payload_conditions: None,
            cooldown_secs: 0,
            enabled: true,
            project_scope: None,
            created_at: now,
            updated_at: now,
        };
        store.create_event_trigger(&trigger).await.unwrap();

        let bus = Arc::new(crate::events::EventBus::default());
        let mut fired = bus.subscribe();
        let (reactor, counters) = ReactorBuilder::new(
            bus.subscribe(),
            Arc::new(()) as Arc<dyn std::any::Any + Send + Sync>,
        )
        .with_trigger_support(store.clone(), driver(bus.clone()))
        .build();
        let handle = tokio::spawn(reactor.run());

        // The reactor loads its trigger cache before it reads the first event,
        // so the event below is evaluated against the persisted trigger.
        bus.emit_created(EntityType::Task, "t1", serde_json::Value::Null, None);

        // Wait on the reactor's own output event, not on the clock.
        let announced = loop {
            let ev = fired.recv().await.unwrap();
            if ev.entity_type == EntityType::Trigger {
                break ev;
            }
        };
        handle.abort();

        assert_eq!(counters.triggers_fired.load(Ordering::Relaxed), 1);
        let (runs, total) = store
            .list_protocol_runs(protocol_id, None, 10, 0)
            .await
            .unwrap();
        assert_eq!(total, 1, "the matching trigger must start one run");
        assert_eq!(runs[0].triggered_by, "trigger:on-task-created");
        assert_eq!(
            announced.payload["run_id"],
            serde_json::json!(runs[0].id.to_string())
        );
        assert!(announced.payload["start_error"].is_null());
    }

    /// A trigger pointing at a protocol that does not exist still announces
    /// the firing, with the reason the run did not start.
    #[tokio::test]
    async fn test_event_trigger_reports_failed_start() {
        use crate::neo4j::mock::MockGraphStore;

        let store = Arc::new(MockGraphStore::new());
        let now = chrono::Utc::now();
        let trigger = EventTrigger {
            id: Uuid::new_v4(),
            name: "dangling".into(),
            protocol_id: Uuid::new_v4(),
            entity_type_pattern: None,
            action_pattern: None,
            payload_conditions: None,
            cooldown_secs: 0,
            enabled: true,
            project_scope: None,
            created_at: now,
            updated_at: now,
        };
        store.create_event_trigger(&trigger).await.unwrap();

        let bus = Arc::new(crate::events::EventBus::default());
        let mut fired = bus.subscribe();
        let (reactor, _counters) = ReactorBuilder::new(
            bus.subscribe(),
            Arc::new(()) as Arc<dyn std::any::Any + Send + Sync>,
        )
        .with_trigger_support(store.clone(), driver(bus.clone()))
        .build();
        let handle = tokio::spawn(reactor.run());
        bus.emit_created(EntityType::Task, "t1", serde_json::Value::Null, None);

        let announced = loop {
            let ev = fired.recv().await.unwrap();
            if ev.entity_type == EntityType::Trigger {
                break ev;
            }
        };
        handle.abort();

        assert!(announced.payload["run_id"].is_null());
        assert!(announced.payload["start_error"]
            .as_str()
            .unwrap()
            .contains("Protocol not found"));
    }

    /// A protocol that has nothing to do, and a trigger that starts it.
    async fn a_trigger_of(
        store: &crate::neo4j::mock::MockGraphStore,
        entity: Option<&str>,
    ) -> EventTrigger {
        use crate::protocol::{Protocol, ProtocolState};

        let start = ProtocolState::start(Uuid::new_v4(), "Start");
        let mut protocol = Protocol::new(None, "a protocol", start.id);
        protocol.id = start.protocol_id;
        store.upsert_protocol(&protocol).await.unwrap();
        store.upsert_protocol_state(&start).await.unwrap();
        let now = chrono::Utc::now();
        let trigger = EventTrigger {
            id: Uuid::new_v4(),
            name: "a trigger".into(),
            protocol_id: protocol.id,
            entity_type_pattern: entity.map(str::to_string),
            action_pattern: None,
            payload_conditions: None,
            cooldown_secs: 0,
            enabled: true,
            project_scope: None,
            created_at: now,
            updated_at: now,
        };
        store.create_event_trigger(&trigger).await.unwrap();
        trigger
    }

    /// The next thing that a trigger says of an event that it answered to.
    async fn answers(fired: &mut broadcast::Receiver<CrudEvent>) -> CrudEvent {
        loop {
            let event = fired.recv().await.unwrap();
            if event.payload.get("matched_event").is_some() {
                return event;
            }
        }
    }

    #[tokio::test]
    async fn a_trigger_that_is_turned_off_or_written_is_so_at_once() {
        let store = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let first = a_trigger_of(&store, Some("task")).await;
        let bus = Arc::new(crate::events::EventBus::default());
        let mut fired = bus.subscribe();
        let context: Arc<dyn std::any::Any + Send + Sync> = Arc::new(());
        let (reactor, _) = ReactorBuilder::new(bus.subscribe(), context)
            .with_trigger_support(store.clone(), driver(bus.clone()))
            .build();
        let handle = tokio::spawn(reactor.run());
        bus.emit_created(EntityType::Task, "t1", serde_json::Value::Null, None);
        let it = answers(&mut fired).await;
        assert_eq!(it.entity_id, first.id.to_string());

        let off =
            store.update_event_trigger(first.id, Some(false), None, None, None, None, None, None);
        assert!(off.await.unwrap());
        let nothing = serde_json::Value::Null;
        bus.emit_updated(
            EntityType::Trigger,
            &first.id.to_string(),
            nothing.clone(),
            None,
        );
        bus.emit_created(EntityType::Task, "t2", nothing.clone(), None);
        // Another is written: it is the only one that answers, to what comes after it.
        let second = a_trigger_of(&store, Some("task")).await;
        bus.emit_created(
            EntityType::Trigger,
            &second.id.to_string(),
            nothing.clone(),
            None,
        );
        bus.emit_created(EntityType::Task, "t3", nothing, None);
        let it = answers(&mut fired).await;
        handle.abort();
        assert_eq!(it.entity_id, second.id.to_string());
    }

    #[tokio::test]
    async fn a_trigger_does_not_answer_to_the_runs_that_it_starts() {
        let store = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let every = a_trigger_of(&store, None).await;
        let own = start_trigger_run(&*store, &every).await.unwrap();
        let other = a_trigger_of(&store, Some("nothing that happens")).await;
        let other = start_trigger_run(&*store, &other).await.unwrap();
        let bus = Arc::new(crate::events::EventBus::default());
        let mut fired = bus.subscribe();
        let context: Arc<dyn std::any::Any + Send + Sync> = Arc::new(());
        let (reactor, counters) = ReactorBuilder::new(bus.subscribe(), context)
            .with_trigger_support(store.clone(), driver(bus.clone()))
            .build();
        let handle = tokio::spawn(reactor.run());
        for run in [own.id, other.id] {
            let nothing = serde_json::Value::Null;
            bus.emit_updated(EntityType::ProtocolRun, &run.to_string(), nothing, None);
        }
        let it = answers(&mut fired).await;
        handle.abort();
        let to = &it.payload["matched_event"]["entity_id"];
        assert_eq!(to, &serde_json::json!(other.id.to_string()));
        assert_eq!(counters.triggers_fired.load(Ordering::Relaxed), 1);
    }

    /// The events of the tasks, the plans, the milestones… do not say their project: a trigger of one project never
    /// answered to them.
    #[tokio::test]
    async fn a_trigger_of_a_project_answers_to_what_is_of_it() {
        use crate::test_helpers::{test_plan, test_project_named, test_task};

        let store = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let [mine, other] = ["mine", "other"].map(test_project_named);
        let mut tasks = Vec::new();
        for project in [&other, &mine] {
            store.create_project(project).await.unwrap();
            let (mut plan, task) = (test_plan(), test_task());
            plan.project_id = Some(project.id);
            store.create_plan(&plan).await.unwrap();
            store.create_task(plan.id, &task).await.unwrap();
            tasks.push(task.id);
        }
        let mut trigger = a_trigger_of(&store, Some("task")).await;
        store.delete_event_trigger(trigger.id).await.unwrap();
        trigger.project_scope = Some(mine.id);
        store.create_event_trigger(&trigger).await.unwrap();

        let bus = Arc::new(crate::events::EventBus::default());
        let mut fired = bus.subscribe();
        let context: Arc<dyn std::any::Any + Send + Sync> = Arc::new(());
        let (reactor, counters) = ReactorBuilder::new(bus.subscribe(), context)
            .with_trigger_support(store.clone(), driver(bus.clone()))
            .build();
        let handle = tokio::spawn(reactor.run());
        for task in &tasks {
            let nothing = serde_json::Value::Null;
            bus.emit_updated(EntityType::Task, &task.to_string(), nothing, None);
        }
        let it = answers(&mut fired).await;
        handle.abort();
        let to = &it.payload["matched_event"]["entity_id"];
        assert_eq!(to, &serde_json::json!(tasks[1].to_string()));
        assert_eq!(counters.triggers_fired.load(Ordering::Relaxed), 1);
    }
}
