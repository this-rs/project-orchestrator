//! TriggerDispatcher — turns a trigger that fires into a plan run.
//!
//! The three plan trigger sources (schedule, webhook, event) all go through
//! [`TriggerDispatcher::dispatch`]:
//! 1. the guards of [`TriggerEngine::evaluate_and_prepare`] (enabled, cooldown,
//!    no active run);
//! 2. where the run executes, resolved from the plan's project exactly as a
//!    `plan(action: "run", project_slug)` call does (cwd `.` → the project's
//!    `root_path`);
//! 3. [`PlanRunner::start`], through the same [`PlanRunnerFactory`] the REST
//!    `POST /api/plans/{id}/run` handler uses;
//! 4. one [`TriggerFiring`] per firing, carrying the `plan_run_id` of the run
//!    it started, or the `start_error` that kept it from starting.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use crate::auth::jwt::Claims;
use crate::chat::manager::ChatManager;
use crate::events::EventEmitter;
use crate::neo4j::traits::GraphStore;

#[allow(unused_imports)]
use crate::orchestrator::context::ContextBuilder;
use crate::runner::models::{
    RunnerConfig, SignalReservation, Trigger, TriggerFiring, TriggerSource,
};
use crate::runner::runner::{PlanRunner, RunRefused, StartResult};
use crate::runner::trigger::{effective_cooldown_secs, TriggerEngine};
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use std::sync::Arc;
use tracing::{error, info, warn};
use uuid::Uuid;

// ============================================================================
// Building a PlanRunner
// ============================================================================

/// Per-run options of a [`PlanRunner`] (caller identity, budget, routing).
#[derive(Debug, Clone, Default)]
pub struct RunOptions {
    /// Claims the run's agents authenticate with; `None`: a service account
    /// per agent (see `PlanRunner::with_user_claims`).
    pub claims: Option<Claims>,
    /// Budget in USD of the run; `None`: the runner's default.
    pub max_cost_usd: Option<f64>,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub max_tokens: Option<u64>,
}

/// What a [`PlanRunner`] needs from the server. The single place a runner for
/// a new run is put together: the REST handler and the trigger dispatcher both
/// build theirs here.
#[derive(Clone)]
pub struct PlanRunnerFactory {
    chat_manager: Arc<ChatManager>,
    graph: Arc<dyn GraphStore>,
    context_builder: Arc<ContextBuilder>,
    config: RunnerConfig,
    event_emitter: Option<Arc<dyn EventEmitter>>,
}

impl std::fmt::Debug for PlanRunnerFactory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlanRunnerFactory").finish()
    }
}

impl PlanRunnerFactory {
    pub fn new(
        chat_manager: Arc<ChatManager>,
        graph: Arc<dyn GraphStore>,
        context_builder: Arc<ContextBuilder>,
        config: RunnerConfig,
        event_emitter: Option<Arc<dyn EventEmitter>>,
    ) -> Self {
        Self {
            chat_manager,
            graph,
            context_builder,
            config,
            event_emitter,
        }
    }

    /// A runner for one new run.
    pub fn build(&self, options: RunOptions) -> Arc<PlanRunner> {
        let mut config = self.config.clone();
        if let Some(budget) = options.max_cost_usd {
            config.max_cost_usd = budget;
        }
        // RunnerEvents of this run (the WebSocket bridge is the event emitter).
        let (event_tx, _) = tokio::sync::broadcast::channel(256);
        let mut runner = PlanRunner::new(
            self.chat_manager.clone(),
            self.graph.clone(),
            self.context_builder.clone(),
            config,
            event_tx,
        );
        if let Some(claims) = options.claims {
            runner = runner.with_user_claims(claims);
        }
        runner = runner.with_run_routing(options.provider, options.model, options.max_tokens);
        // Cognitive routing (B-R7): None until the decider is installed at startup.
        runner = runner.with_routing(crate::runner::routing::installed());
        if let Some(emitter) = &self.event_emitter {
            runner = runner.with_event_emitter(emitter.clone());
        }
        Arc::new(runner)
    }
}

/// Starts a plan run. Implemented by [`PlanRunnerFactory`]; a seam for tests.
#[async_trait]
pub trait PlanRunStarter: Send + Sync {
    /// `claims`: whom the run's agents act for, identity and lineage — the
    /// caller behind the signal (webhook) or the trigger's author (schedule,
    /// event), see [`TriggerDispatcher::run_claims`].
    async fn start_run(
        &self,
        plan_id: Uuid,
        source: TriggerSource,
        cwd: String,
        project_slug: Option<String>,
        claims: Option<Claims>,
    ) -> Result<StartResult>;
}

#[async_trait]
impl PlanRunStarter for PlanRunnerFactory {
    async fn start_run(
        &self,
        plan_id: Uuid,
        source: TriggerSource,
        cwd: String,
        project_slug: Option<String>,
        claims: Option<Claims>,
    ) -> Result<StartResult> {
        // The caller's claims (webhook) or the trigger author's (schedule,
        // event): a third-party lineage stays restricted in the run, as with
        // `plan(action: "run")`. Budget and routing are the defaults.
        self.build(RunOptions {
            claims,
            ..RunOptions::default()
        })
        .start(plan_id, source, cwd, project_slug)
        .await
    }
}

/// The server has no chat manager: no run can start. Every firing records it.
#[derive(Debug, Default)]
pub struct NoPlanRunner;

#[async_trait]
impl PlanRunStarter for NoPlanRunner {
    async fn start_run(
        &self,
        plan_id: Uuid,
        _source: TriggerSource,
        _cwd: String,
        _project_slug: Option<String>,
        _claims: Option<Claims>,
    ) -> Result<StartResult> {
        Err(anyhow!(
            "Plan {} not started: the chat manager is not initialized, no run can start",
            plan_id
        ))
    }
}

// ============================================================================
// Where a triggered run executes
// ============================================================================

/// Where the run of `plan_id` executes: `(cwd, project_slug)` — the absolute
/// `root_path` of the plan's project (`~` expanded) and its slug.
///
/// Resolved here, once, and passed as an absolute cwd: the runner never
/// re-resolves a `.` in the background, where a transient graph error would
/// leave it without a project. A trigger has no caller to name a directory,
/// so a plan without a project, or whose project has no existing `root_path`,
/// cannot run: [`RunRefused::Unfit`], never the server's own working directory.
///
/// A caller that names neither (`cwd` `.`, no project) is answered the same way:
/// `modules/plan_runs.rs`.
pub async fn resolve_run_location(
    graph: &dyn GraphStore,
    plan_id: Uuid,
) -> Result<(String, Option<String>)> {
    let plan = graph
        .get_plan(plan_id)
        .await?
        .ok_or_else(|| anyhow!("Plan {} not found", plan_id))?;

    let project = match plan.project_id {
        Some(project_id) => graph.get_project(project_id).await?,
        None => match graph.list_plan_project_slugs(plan_id).await?.as_slice() {
            [] => None,
            [slug] => graph.get_project_by_slug(slug).await?,
            // Several projects and no main one: picking one would run the plan
            // in a directory nobody chose.
            slugs => {
                return Err(unfit(format!(
                    "Plan {} belongs to {} projects ({}) and has no main project: a run cannot \
                     choose where to execute",
                    plan_id,
                    slugs.len(),
                    slugs.join(", ")
                )))
            }
        },
    }
    .ok_or_else(|| {
        unfit(format!(
            "Plan {plan_id} has no project: a run needs one to know where to execute"
        ))
    })?;

    if project.root_path.is_empty() {
        return Err(unfit(format!(
            "Project '{}' of plan {} has no root_path: a run has no directory to execute in",
            project.slug, plan_id
        )));
    }
    let root = expand_home(&project.root_path);
    if !std::path::Path::new(&root).is_dir() {
        return Err(unfit(format!(
            "root_path '{}' of project '{}' is not a directory",
            project.root_path, project.slug
        )));
    }

    Ok((root, Some(project.slug)))
}

/// Nothing went wrong: the plan is not one that can run.
fn unfit(why: String) -> anyhow::Error {
    RunRefused::Unfit(why).into()
}

/// `~` at the start of a path → `$HOME` (as the runner's cwd resolution does).
fn expand_home(path: &str) -> String {
    if path.starts_with('~') {
        path.replacen('~', &std::env::var("HOME").unwrap_or_default(), 1)
    } else {
        path.to_string()
    }
}

// ============================================================================
// Dispatcher
// ============================================================================

/// One activation signal of a trigger.
#[derive(Debug, Clone, Default)]
pub struct FireRequest {
    /// Identity of the signal (the minute of a schedule, the event, the
    /// webhook delivery). Every instance that sees the same signal dispatches
    /// it with the same key; an atomic reservation in the graph lets one of
    /// them through.
    pub dedupe_key: String,
    /// What the source sent, recorded in the firing (never passed to the run).
    pub payload: Option<serde_json::Value>,
    /// The caller behind the signal (a webhook). A schedule or event signal
    /// has none: its run starts as the trigger's recorded author.
    pub claims: Option<Claims>,
    /// For an event signal: the depth of the event chain this run would
    /// extend (1 when the event did not come from an event-triggered run).
    /// Beyond [`MAX_EVENT_CHAIN_DEPTH`] the run is refused.
    pub chain_depth: Option<u32>,
}

/// Longest chain of event-triggered runs: plans whose event triggers answer
/// each other (A done → B, B done → A) stop after this many hops, whatever
/// their cooldown.
pub const MAX_EVENT_CHAIN_DEPTH: u32 = 5;

/// `Trigger::disabled_reason` of a trigger whose author is no longer a user,
/// or is no longer allowed in by the access policy.
pub const AUTHOR_REVOKED: &str = "author_revoked";

/// `Trigger::disabled_reason` the startup migration sets on a schedule or
/// event trigger written before authors were recorded.
pub const NO_AUTHOR: &str = "no_author";

/// What became of a trigger signal.
#[derive(Debug, Clone)]
pub enum DispatchOutcome {
    /// The guards held it back (disabled, cooldown, run of this plan): no firing.
    Skipped,
    /// Another dispatch (here or on another instance) already took this
    /// signal: no firing, no run.
    Duplicate,
    /// A run started. `firing` is `None` when the run started but its firing
    /// could not be recorded (logged): the run is not undone for that.
    Started {
        firing: Option<TriggerFiring>,
        start: StartResult,
    },
    /// The trigger fired but no run started; the firing carries the reason.
    StartFailed {
        firing: TriggerFiring,
        error: String,
    },
}

/// The one way a plan trigger turns into a plan run.
pub struct TriggerDispatcher {
    graph: Arc<dyn GraphStore>,
    engine: Arc<TriggerEngine>,
    starter: Arc<dyn PlanRunStarter>,
    /// The server's access policy (`allowed_email_domain` / `allowed_emails`),
    /// applied to a trigger's author when it fires. `None`: no-auth mode.
    access_policy: Option<crate::AuthConfig>,
}

impl std::fmt::Debug for TriggerDispatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TriggerDispatcher").finish()
    }
}

impl TriggerDispatcher {
    pub fn new(
        graph: Arc<dyn GraphStore>,
        engine: Arc<TriggerEngine>,
        starter: Arc<dyn PlanRunStarter>,
    ) -> Self {
        Self {
            graph,
            engine,
            starter,
            access_policy: None,
        }
    }

    /// Applies the server's access policy to trigger authors at fire time: an
    /// author the policy no longer lets in (removed from the allow-list) is
    /// revoked, as their own requests are refused.
    pub fn with_access_policy(mut self, policy: Option<crate::AuthConfig>) -> Self {
        self.access_policy = policy;
        self
    }

    /// Evaluate the guards of `trigger` and, when it fires, start the plan run
    /// and record the firing (with the run id, or with the start error).
    ///
    /// In order: the guards (enabled, cooldown, no run of this plan) → the
    /// refusals no race decides ([`Self::standing_refusal`]: an author that is
    /// missing or no longer a user, an event chain too deep) → the reservation
    /// of the signal (one dispatch per `dedupe_key`, across instances, and the
    /// cooldown read and `last_fired` written in the same graph write) → no
    /// other run active (the runner has a single global run state) → where the
    /// run executes → who it starts as ([`Self::run_claims_now`]: restricted
    /// when a third party wrote the plan since the trigger was approved) → the
    /// start → the firing.
    ///
    /// `Err` only when the guards or the reservation cannot be read/written;
    /// a run that does not start is an `Ok(StartFailed)` with its firing.
    pub async fn dispatch(
        &self,
        trigger: &Trigger,
        request: FireRequest,
    ) -> Result<DispatchOutcome> {
        let Some(mut source) = self.engine.evaluate_and_prepare(trigger).await? else {
            return Ok(DispatchOutcome::Skipped);
        };
        if let TriggerSource::Event { chain_depth, .. } = &mut source {
            *chain_depth = request.chain_depth.unwrap_or(1);
        }

        // Refusals that no race decides (who the run would start as, how deep
        // its event chain is) come BEFORE the reservation: they neither burn
        // the signal's key nor advance `last_fired`. With several instances,
        // each may record the refusal of one signal once.
        if let Some(error) = self
            .standing_refusal(trigger, &source, request.claims.is_some())
            .await?
        {
            return self.refused(trigger, request.payload, error).await;
        }
        let unapproved = self.unapproved_since(trigger).await?;

        match self
            .graph
            .reserve_trigger_signal(
                trigger.id,
                &request.dedupe_key,
                effective_cooldown_secs(trigger),
            )
            .await?
        {
            SignalReservation::Reserved => {}
            SignalReservation::Duplicate => {
                info!(
                    "Trigger {}: signal '{}' already dispatched, skipping",
                    trigger.id, request.dedupe_key
                );
                return Ok(DispatchOutcome::Duplicate);
            }
            SignalReservation::Cooldown => {
                info!(
                    "Trigger {}: in cooldown (fired elsewhere since it was read), skipping '{}'",
                    trigger.id, request.dedupe_key
                );
                return Ok(DispatchOutcome::Skipped);
            }
        }

        // Decided after the reservation (it depends on what else runs now): a
        // signal that falls during another plan's run is lost, and its firing
        // records why.
        let started = match self.another_run_active(trigger.plan_id).await {
            Some(error) => Err(anyhow!(error)),
            None => match resolve_run_location(self.graph.as_ref(), trigger.plan_id).await {
                Ok((cwd, project_slug)) => {
                    let claims = Self::run_claims_now(trigger, request.claims, unapproved);
                    self.starter
                        .start_run(trigger.plan_id, source, cwd, project_slug, claims)
                        .await
                }
                Err(e) => Err(e),
            },
        };

        match started {
            Ok(start) => {
                info!(
                    "Trigger {} started run {} of plan {}",
                    trigger.id, start.run_id, trigger.plan_id
                );
                let firing = match self
                    .engine
                    .record_fire(trigger, Some(start.run_id), request.payload, None)
                    .await
                {
                    Ok(firing) => Some(firing),
                    Err(e) => {
                        error!(
                            "Trigger {} started run {} but its firing was not recorded: {:#}",
                            trigger.id, start.run_id, e
                        );
                        None
                    }
                };
                Ok(DispatchOutcome::Started { firing, start })
            }
            Err(e) => {
                self.refused(trigger, request.payload, format!("{e:#}"))
                    .await
            }
        }
    }

    /// The trigger fired but no run starts: the firing records `error`.
    async fn refused(
        &self,
        trigger: &Trigger,
        payload: Option<serde_json::Value>,
        error: String,
    ) -> Result<DispatchOutcome> {
        warn!(
            "Trigger {} fired but plan {} did not start: {}",
            trigger.id, trigger.plan_id, error
        );
        let firing = self
            .engine
            .record_fire(trigger, None, payload, Some(error.clone()))
            .await?;
        Ok(DispatchOutcome::StartFailed { firing, error })
    }

    /// Who the run of `trigger` starts as: the caller behind the signal when
    /// there is one (a webhook), otherwise the trigger's recorded author — the
    /// identity, third-party lineage and ceiling of whoever created or enabled
    /// it, so the run's agents get what `plan(action: "run")` would give that
    /// caller. Never the server's own service account for a trigger someone
    /// wrote: [`Self::refusal`] stops an authorless schedule or event trigger.
    pub fn run_claims(trigger: &Trigger, caller: Option<Claims>) -> Option<Claims> {
        caller.or_else(|| trigger.author.as_ref().map(|a| a.claims()))
    }

    /// Whether a third-party session wrote the plan (or its tasks, steps,
    /// constraints, decisions) since the trigger was approved — created or
    /// enabled. The plan's mark is compared, as a value, with the one the
    /// trigger recorded in the approving write (`approved_mark`): no clock is
    /// compared with another. Read BEFORE the reservation: a read that fails
    /// burns no signal.
    pub async fn unapproved_since(&self, trigger: &Trigger) -> Result<bool> {
        let written = self
            .graph
            .plan_third_party_written_at(trigger.plan_id)
            .await?;
        Ok(written.is_some() && written != trigger.approved_mark)
    }

    /// [`Self::run_claims`], restricted when `unapproved`
    /// ([`Self::unapproved_since`]): nobody approved what the run would
    /// execute, so it starts with a third-party lineage and its agents get the
    /// restricted profile, as if that session had started it. Enabling the
    /// trigger again approves the plan as it is.
    pub fn run_claims_now(
        trigger: &Trigger,
        caller: Option<Claims>,
        unapproved: bool,
    ) -> Option<Claims> {
        let claims = Self::run_claims(trigger, caller);
        if !unapproved {
            return claims;
        }
        warn!(
            "Trigger {}: plan {} was written by a third-party session after the trigger was \
             approved; the run starts restricted (enable the trigger again to approve)",
            trigger.id, trigger.plan_id
        );
        let session = format!("trigger-{}", trigger.id);
        let base = claims.unwrap_or_else(|| Claims::service_account(&session));
        Some(crate::auth::jwt::with_third_party_lineage(base, &session))
    }

    /// Why this firing starts no run whatever else happens now: a schedule or
    /// event trigger without a recorded author (written before authors were
    /// recorded: enabling it again records one), or whose author is no longer
    /// a user (the trigger is then disabled, `author_revoked`), or an event
    /// chain too deep. `Err` only when the author cannot be checked.
    async fn standing_refusal(
        &self,
        trigger: &Trigger,
        source: &TriggerSource,
        has_caller: bool,
    ) -> Result<Option<String>> {
        if !has_caller {
            let Some(author) = &trigger.author else {
                return Ok(Some(format!(
                    "trigger {} has no recorded author: a {} trigger starts its run as whoever \
                     created or enabled it; enable it again to record one",
                    trigger.id, trigger.trigger_type
                )));
            };
            if self.author_revoked(author).await? {
                self.graph
                    .disable_trigger(trigger.id, Some(AUTHOR_REVOKED))
                    .await?;
                return Ok(Some(format!(
                    "the author of trigger {} is no longer a user, or no longer allowed in: the trigger is disabled \
                     ({AUTHOR_REVOKED}); someone must enable it again to run it as themselves",
                    trigger.id
                )));
            }
        }
        if let TriggerSource::Event { chain_depth, .. } = source {
            if *chain_depth > MAX_EVENT_CHAIN_DEPTH {
                return Ok(Some(format!(
                    "event chain too deep: this run would be the {chain_depth}th event-triggered \
                     run in a row (at most {MAX_EVENT_CHAIN_DEPTH})"
                )));
            }
        }
        Ok(None)
    }

    /// Whether the person behind `author` is gone: a user id (the `sub` of a
    /// person's token, and of an `agent_session` minted for that person) that
    /// no longer names a user, or whose current email the server's access
    /// policy no longer lets in. The anonymous user (no-auth mode, the local MCP
    /// server) and internal identities (not a user id) have no account to
    /// lose and are never revoked.
    async fn author_revoked(&self, author: &crate::runner::TriggerAuthor) -> Result<bool> {
        match author.sub.parse::<Uuid>() {
            Ok(id) if id != crate::auth::jwt::ANONYMOUS_USER_ID => {
                match self.graph.get_user_by_id(id).await? {
                    None => Ok(true),
                    // The user's CURRENT email against the CURRENT policy, as
                    // every request of theirs is checked (`enforce_token_policy`).
                    Some(user) => Ok(self
                        .access_policy
                        .as_ref()
                        .is_some_and(|policy| !policy.is_email_allowed(&user.email))),
                }
            }
            _ => Ok(false),
        }
    }

    /// Why no run can start now: a run of another plan is active (the runner
    /// keeps a single global run state; starting would overwrite it).
    async fn another_run_active(&self, plan_id: Uuid) -> Option<String> {
        match self.graph.list_active_plan_runs().await {
            Ok(runs) => runs.iter().find(|r| r.plan_id != plan_id).map(|r| {
                format!(
                    "another plan run is active (run {} of plan {}): one run at a time",
                    r.run_id, r.plan_id
                )
            }),
            Err(e) => Some(format!("active runs could not be read: {e:#}")),
        }
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::neo4j::mock::MockGraphStore;
    use crate::runner::models::{TriggerAuthor, TriggerType};
    use crate::runner::RunnerState;
    use crate::test_helpers::{test_plan, test_project, test_task};
    use chrono::Utc;
    use tokio::sync::Mutex;

    /// One `start_run` call: plan, source, cwd, project slug, caller (`sub`).
    pub(crate) type StartCall = (Uuid, TriggerSource, String, Option<String>, Option<String>);

    /// Records each start and persists a PlanRun, as `PlanRunner::start` does.
    #[derive(Default)]
    pub(crate) struct RecordingStarter {
        pub graph: Option<Arc<dyn GraphStore>>,
        pub calls: Mutex<Vec<StartCall>>,
        /// The claims of each start, in full.
        pub claims: Mutex<Vec<Option<Claims>>>,
    }

    impl RecordingStarter {
        pub(crate) fn on(graph: Arc<dyn GraphStore>) -> Self {
            Self {
                graph: Some(graph),
                ..Self::default()
            }
        }
    }

    /// A person's claims (a regular JWT).
    pub(crate) fn person_claims() -> Claims {
        Claims {
            sub: Uuid::new_v4().to_string(),
            email: "alice@example.com".into(),
            name: "Alice".into(),
            iat: 0,
            exp: 0,
            token_type: None,
            scope: None,
            jti: None,
        }
    }

    /// Make the person behind `claims` a user of the server (a trigger author
    /// who is not a user any more is revoked at fire time).
    pub(crate) async fn register_user(graph: &dyn GraphStore, claims: &Claims) {
        let mut user = crate::test_helpers::test_user();
        user.id = claims.sub.parse().expect("a user id");
        user.email = claims.email.clone();
        // One account per person (OIDC accounts are matched on external_id).
        user.external_id = Some(claims.sub.clone());
        graph.upsert_user(&user).await.unwrap();
    }

    /// The claims of an `agent_session` token bound to session `sid`, with
    /// the given lineage and tool profile, signed and decoded as the auth
    /// middleware would hand them to a handler.
    pub(crate) fn agent_session_claims(
        sid: &str,
        third_party: bool,
        tool_profile: Option<&str>,
        ceiling: &str,
    ) -> Claims {
        let secret = "test-secret-key-minimum-32-chars!!";
        let binding = crate::auth::jwt::AgentSessionBinding {
            session_id: sid.to_string(),
            ceiling: Some(ceiling.to_string()),
            tool_profile: tool_profile.map(str::to_string),
            third_party,
        };
        let (token, _) = crate::auth::jwt::generate_session_token(
            &person_claims(),
            Some(&binding),
            secret,
            3600,
        )
        .unwrap();
        crate::auth::jwt::decode_jwt(&token, secret).unwrap()
    }

    #[async_trait]
    impl PlanRunStarter for RecordingStarter {
        async fn start_run(
            &self,
            plan_id: Uuid,
            source: TriggerSource,
            cwd: String,
            project_slug: Option<String>,
            claims: Option<Claims>,
        ) -> Result<StartResult> {
            self.calls.lock().await.push((
                plan_id,
                source.clone(),
                cwd,
                project_slug,
                claims.as_ref().map(|c| c.sub.clone()),
            ));
            self.claims.lock().await.push(claims);
            let run_id = Uuid::new_v4();
            if let Some(graph) = &self.graph {
                graph
                    .create_plan_run(&RunnerState::new(run_id, plan_id, 1, source))
                    .await?;
            }
            Ok(StartResult {
                run_id,
                plan_id,
                total_waves: 1,
                total_tasks: 1,
            })
        }
    }

    pub(crate) fn trigger_of(plan_id: Uuid, trigger_type: TriggerType) -> Trigger {
        Trigger {
            id: Uuid::new_v4(),
            plan_id,
            trigger_type,
            config: serde_json::json!({}),
            enabled: true,
            cooldown_secs: 0,
            last_fired: None,
            fire_count: 0,
            created_at: Utc::now(),
            author: Some(TriggerAuthor::from_claims(&Claims::service_account(
                TEST_AUTHOR,
            ))),
            disabled_reason: None,
            approved_mark: None,
        }
    }

    /// The `sub` of the author of every [`trigger_of`] trigger.
    pub(crate) const TEST_AUTHOR: &str = "trigger-author";

    /// A plan with one task in a project whose root_path is `root`.
    pub(crate) async fn runnable_plan(mock: &MockGraphStore, root: &std::path::Path) -> Uuid {
        let mut project = test_project();
        project.root_path = root.to_string_lossy().into_owned();
        mock.create_project(&project).await.unwrap();
        let mut plan = test_plan();
        plan.project_id = Some(project.id);
        mock.create_plan(&plan).await.unwrap();
        mock.create_task(plan.id, &test_task()).await.unwrap();
        plan.id
    }

    /// A plan whose only task is completed, in a project whose root_path is a
    /// fresh git repository at `root`: a real run of it starts, spawns no
    /// agent, and touches no directory outside `root`. `(project_id, plan_id)`.
    pub(crate) async fn completed_plan_in_git_repo(
        graph: &dyn GraphStore,
        root: &std::path::Path,
    ) -> (Uuid, Uuid) {
        use crate::neo4j::models::TaskStatus;
        let git_init = std::process::Command::new("git")
            .args(["init", "-q"])
            .current_dir(root)
            .status()
            .unwrap();
        assert!(git_init.success());
        let mut project = test_project();
        project.root_path = root.to_string_lossy().into_owned();
        graph.create_project(&project).await.unwrap();
        let mut plan = test_plan();
        plan.project_id = Some(project.id);
        graph.create_plan(&plan).await.unwrap();
        let mut task = test_task();
        task.status = TaskStatus::Completed;
        graph.create_task(plan.id, &task).await.unwrap();
        (project.id, plan.id)
    }

    /// Wait (bounded) for the background execution of `run_id` to end, so a
    /// test does not release the runner globals while it still runs.
    pub(crate) async fn wait_until_finished(graph: &dyn GraphStore, run_id: Uuid) {
        use crate::runner::models::PlanRunStatus;
        for _ in 0..400 {
            let run = graph.get_plan_run(run_id).await.unwrap().unwrap();
            if run.status != PlanRunStatus::Running {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
        panic!("run {run_id} still running after 10s");
    }

    /// A system signal (no caller, no payload) with key `key`.
    pub(crate) fn signal(key: &str) -> FireRequest {
        FireRequest {
            dedupe_key: key.to_string(),
            ..FireRequest::default()
        }
    }

    /// Mark every running PlanRun of `mock` completed (the run is over).
    pub(crate) async fn finish_all_runs(mock: &MockGraphStore) {
        for mut run in mock.list_active_plan_runs().await.unwrap() {
            run.finalize(crate::runner::models::PlanRunStatus::Completed);
            mock.update_plan_run(&run).await.unwrap();
        }
        assert!(mock.list_active_plan_runs().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn dispatch_starts_the_run_and_records_its_id() {
        let mock = Arc::new(MockGraphStore::new());
        let dir = tempfile::tempdir().unwrap();
        let plan_id = runnable_plan(&mock, dir.path()).await;
        let trigger = trigger_of(plan_id, TriggerType::Schedule);
        mock.create_trigger(&trigger).await.unwrap();

        let starter = Arc::new(RecordingStarter::on(mock.clone()));
        let dispatcher = TriggerDispatcher::new(
            mock.clone(),
            Arc::new(TriggerEngine::new(mock.clone())),
            starter.clone(),
        );

        let outcome = dispatcher.dispatch(&trigger, signal("s1")).await.unwrap();
        let DispatchOutcome::Started { firing, start } = outcome else {
            panic!("expected a started run, got {outcome:?}");
        };
        let firing = firing.expect("firing recorded");
        assert_eq!(firing.plan_run_id, Some(start.run_id));
        assert!(firing.start_error.is_none());

        // Started in the project's root_path, absolute (no `.` left for the
        // runner to resolve), as the trigger's author (no caller).
        let calls = starter.calls.lock().await;
        assert_eq!(calls.len(), 1);
        let project_slug = test_project().slug;
        assert_eq!(
            calls[0],
            (
                plan_id,
                TriggerSource::Schedule {
                    trigger_id: trigger.id
                },
                dir.path().to_string_lossy().into_owned(),
                Some(project_slug),
                Some(TEST_AUTHOR.to_string())
            )
        );

        let firings = mock.list_trigger_firings(trigger.id, 10).await.unwrap();
        assert_eq!(firings.len(), 1);
        assert_eq!(firings[0].plan_run_id, Some(start.run_id));
    }

    /// The caller behind the signal (a webhook) is the one the run's agents
    /// inherit: its lineage (third party) goes with it.
    #[tokio::test]
    async fn the_callers_claims_reach_the_run() {
        let mock = Arc::new(MockGraphStore::new());
        let dir = tempfile::tempdir().unwrap();
        let plan_id = runnable_plan(&mock, dir.path()).await;
        let trigger = trigger_of(plan_id, TriggerType::Webhook);
        mock.create_trigger(&trigger).await.unwrap();
        let starter = Arc::new(RecordingStarter::on(mock.clone()));
        let dispatcher = TriggerDispatcher::new(
            mock.clone(),
            Arc::new(TriggerEngine::new(mock.clone())),
            starter.clone(),
        );

        let request = FireRequest {
            dedupe_key: "delivery-1".to_string(),
            claims: Some(Claims::service_account("agent-session:third-party")),
            ..FireRequest::default()
        };
        let outcome = dispatcher.dispatch(&trigger, request).await.unwrap();
        assert!(matches!(outcome, DispatchOutcome::Started { .. }));
        assert_eq!(
            starter.calls.lock().await[0].4.as_deref(),
            Some("agent-session:third-party")
        );
    }

    /// The same signal dispatched twice (two instances, a redelivery) starts
    /// one run, even once the first run is over.
    #[tokio::test]
    async fn the_same_signal_starts_one_run() {
        let mock = Arc::new(MockGraphStore::new());
        let dir = tempfile::tempdir().unwrap();
        let plan_id = runnable_plan(&mock, dir.path()).await;
        let trigger = trigger_of(plan_id, TriggerType::Schedule);
        mock.create_trigger(&trigger).await.unwrap();
        let starter = Arc::new(RecordingStarter::on(mock.clone()));
        let dispatcher = TriggerDispatcher::new(
            mock.clone(),
            Arc::new(TriggerEngine::new(mock.clone())),
            starter.clone(),
        );

        let first = dispatcher
            .dispatch(&trigger, signal("minute-1"))
            .await
            .unwrap();
        assert!(matches!(first, DispatchOutcome::Started { .. }));
        finish_all_runs(&mock).await;
        let again = dispatcher
            .dispatch(&trigger, signal("minute-1"))
            .await
            .unwrap();
        assert!(matches!(again, DispatchOutcome::Duplicate), "{again:?}");
        assert_eq!(starter.calls.lock().await.len(), 1);
        assert_eq!(
            mock.list_trigger_firings(trigger.id, 10)
                .await
                .unwrap()
                .len(),
            1
        );

        // A new signal goes through.
        let next = dispatcher
            .dispatch(&trigger, signal("minute-2"))
            .await
            .unwrap();
        assert!(matches!(next, DispatchOutcome::Started { .. }));
    }

    /// Two dispatches racing for the same signal: one run.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_dispatches_of_one_signal_start_one_run() {
        let mock = Arc::new(MockGraphStore::new());
        let dir = tempfile::tempdir().unwrap();
        let plan_id = runnable_plan(&mock, dir.path()).await;
        let trigger = trigger_of(plan_id, TriggerType::Schedule);
        mock.create_trigger(&trigger).await.unwrap();
        let starter = Arc::new(RecordingStarter::on(mock.clone()));
        let dispatcher = Arc::new(TriggerDispatcher::new(
            mock.clone(),
            Arc::new(TriggerEngine::new(mock.clone())),
            starter.clone(),
        ));

        let handles: Vec<_> = (0..8)
            .map(|_| {
                let dispatcher = dispatcher.clone();
                let trigger = trigger.clone();
                tokio::spawn(async move { dispatcher.dispatch(&trigger, signal("minute-1")).await })
            })
            .collect();
        for handle in handles {
            handle.await.unwrap().unwrap();
        }
        assert_eq!(starter.calls.lock().await.len(), 1);
    }

    /// A run of plan A is active: a trigger of plan B does not start (the
    /// runner has one global run state), the firing says why, A is untouched.
    #[tokio::test]
    async fn a_run_of_another_plan_blocks_the_start_and_is_recorded() {
        let mock = Arc::new(MockGraphStore::new());
        let dir = tempfile::tempdir().unwrap();
        let plan_b = runnable_plan(&mock, dir.path()).await;
        let plan_a = Uuid::new_v4();
        let run_a = RunnerState::new(Uuid::new_v4(), plan_a, 1, TriggerSource::Manual);
        mock.create_plan_run(&run_a).await.unwrap();
        let trigger = trigger_of(plan_b, TriggerType::Event);
        mock.create_trigger(&trigger).await.unwrap();
        let starter = Arc::new(RecordingStarter::on(mock.clone()));
        let dispatcher = TriggerDispatcher::new(
            mock.clone(),
            Arc::new(TriggerEngine::new(mock.clone())),
            starter.clone(),
        );

        let outcome = dispatcher.dispatch(&trigger, signal("e1")).await.unwrap();
        let DispatchOutcome::StartFailed { firing, error } = outcome else {
            panic!("expected a start failure, got {outcome:?}");
        };
        assert!(error.contains("another plan run is active"), "{error}");
        assert_eq!(firing.start_error.as_deref(), Some(error.as_str()));
        assert!(starter.calls.lock().await.is_empty());
        let active = mock.list_active_plan_runs().await.unwrap();
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].run_id, run_a.run_id);
    }

    #[tokio::test]
    async fn dispatch_skips_without_firing_when_guards_hold() {
        let mock = Arc::new(MockGraphStore::new());
        let dir = tempfile::tempdir().unwrap();
        let plan_id = runnable_plan(&mock, dir.path()).await;
        let mut trigger = trigger_of(plan_id, TriggerType::Schedule);
        trigger.enabled = false;
        mock.create_trigger(&trigger).await.unwrap();

        let starter = Arc::new(RecordingStarter::on(mock.clone()));
        let dispatcher = TriggerDispatcher::new(
            mock.clone(),
            Arc::new(TriggerEngine::new(mock.clone())),
            starter.clone(),
        );

        let outcome = dispatcher.dispatch(&trigger, signal("s1")).await.unwrap();
        assert!(matches!(outcome, DispatchOutcome::Skipped));
        assert!(starter.calls.lock().await.is_empty());
        assert!(mock
            .list_trigger_firings(trigger.id, 10)
            .await
            .unwrap()
            .is_empty());
    }

    #[tokio::test]
    async fn a_plan_without_project_is_a_recorded_start_error() {
        let mock = Arc::new(MockGraphStore::new());
        let plan = test_plan();
        mock.create_plan(&plan).await.unwrap();
        mock.create_task(plan.id, &test_task()).await.unwrap();
        let trigger = trigger_of(plan.id, TriggerType::Event);
        mock.create_trigger(&trigger).await.unwrap();

        let starter = Arc::new(RecordingStarter::on(mock.clone()));
        let dispatcher = TriggerDispatcher::new(
            mock.clone(),
            Arc::new(TriggerEngine::new(mock.clone())),
            starter.clone(),
        );

        let outcome = dispatcher.dispatch(&trigger, signal("s1")).await.unwrap();
        let DispatchOutcome::StartFailed { firing, error } = outcome else {
            panic!("expected a start failure, got {outcome:?}");
        };
        assert!(error.contains("has no project"), "{error}");
        assert!(firing.plan_run_id.is_none());
        // Never started anywhere (not in the server's own directory).
        assert!(starter.calls.lock().await.is_empty());

        let firings = mock.list_trigger_firings(trigger.id, 10).await.unwrap();
        assert_eq!(firings.len(), 1);
        assert_eq!(firings[0].start_error.as_deref(), Some(error.as_str()));
    }

    #[tokio::test]
    async fn a_project_without_root_path_is_a_recorded_start_error() {
        let mock = Arc::new(MockGraphStore::new());
        let mut project = test_project();
        project.root_path = String::new();
        mock.create_project(&project).await.unwrap();
        let mut plan = test_plan();
        plan.project_id = Some(project.id);
        mock.create_plan(&plan).await.unwrap();
        let trigger = trigger_of(plan.id, TriggerType::Webhook);
        mock.create_trigger(&trigger).await.unwrap();

        let dispatcher = TriggerDispatcher::new(
            mock.clone(),
            Arc::new(TriggerEngine::new(mock.clone())),
            Arc::new(RecordingStarter::on(mock.clone())),
        );

        let outcome = dispatcher.dispatch(&trigger, signal("s1")).await.unwrap();
        let DispatchOutcome::StartFailed { error, .. } = outcome else {
            panic!("expected a start failure, got {outcome:?}");
        };
        assert!(error.contains("no root_path"), "{error}");
        let firings = mock.list_trigger_firings(trigger.id, 10).await.unwrap();
        assert_eq!(firings[0].start_error.as_deref(), Some(error.as_str()));
    }

    #[tokio::test]
    async fn without_a_runner_the_firing_says_why() {
        let mock = Arc::new(MockGraphStore::new());
        let dir = tempfile::tempdir().unwrap();
        let plan_id = runnable_plan(&mock, dir.path()).await;
        let trigger = trigger_of(plan_id, TriggerType::Webhook);
        mock.create_trigger(&trigger).await.unwrap();

        let dispatcher = TriggerDispatcher::new(
            mock.clone(),
            Arc::new(TriggerEngine::new(mock.clone())),
            Arc::new(NoPlanRunner),
        );
        let outcome = dispatcher.dispatch(&trigger, signal("s1")).await.unwrap();
        assert!(matches!(outcome, DispatchOutcome::StartFailed { .. }));
        let firings = mock.list_trigger_firings(trigger.id, 10).await.unwrap();
        assert!(firings[0]
            .start_error
            .as_deref()
            .is_some_and(|e| e.contains("chat manager")));
    }

    /// A real `PlanRunner`, built by the factory the REST handler uses: the
    /// PlanRun exists, carries the trigger as its source, and is the run the
    /// firing names. A plan without tasks is refused by the runner itself and
    /// the refusal lands in the firing.
    #[tokio::test]
    async fn the_factory_really_starts_the_run() {
        use crate::chat::config::ChatConfig;
        use crate::meilisearch::mock::MockSearchStore;
        use crate::meilisearch::traits::SearchStore;
        use crate::notes::manager::NoteManager;
        use crate::plan::manager::PlanManager;

        let _guard = crate::runner::runner::RUNNER_GLOBALS_TEST_LOCK.lock().await;
        {
            *crate::runner::RUNNER_STATE.write().await = None;
        }

        let mock = Arc::new(MockGraphStore::new());
        let graph: Arc<dyn GraphStore> = mock.clone();
        let search: Arc<dyn SearchStore> = Arc::new(MockSearchStore::new());
        let chat_manager = Arc::new(ChatManager::new_without_memory(
            graph.clone(),
            search.clone(),
            ChatConfig::default(),
        ));
        let context_builder = Arc::new(ContextBuilder::new(
            graph.clone(),
            search.clone(),
            Arc::new(PlanManager::new(graph.clone(), search.clone())),
            Arc::new(NoteManager::new(graph.clone(), search.clone())),
        ));
        let factory = Arc::new(PlanRunnerFactory::new(
            chat_manager,
            graph.clone(),
            context_builder,
            RunnerConfig::default(),
            None,
        ));

        let dir = tempfile::tempdir().unwrap();
        let (project_id, plan_id) = completed_plan_in_git_repo(graph.as_ref(), dir.path()).await;

        let trigger = trigger_of(plan_id, TriggerType::Schedule);
        mock.create_trigger(&trigger).await.unwrap();
        let dispatcher = TriggerDispatcher::new(
            graph.clone(),
            Arc::new(TriggerEngine::new(graph.clone())),
            factory.clone(),
        );

        let outcome = dispatcher.dispatch(&trigger, signal("s1")).await.unwrap();
        let DispatchOutcome::Started { firing, start } = outcome else {
            panic!("expected a started run, got {outcome:?}");
        };
        let run = mock
            .get_plan_run(start.run_id)
            .await
            .unwrap()
            .expect("the PlanRun exists in the graph");
        assert_eq!(run.plan_id, plan_id);
        assert_eq!(
            run.triggered_by,
            TriggerSource::Schedule {
                trigger_id: trigger.id
            }
        );
        assert_eq!(firing.and_then(|f| f.plan_run_id), Some(start.run_id));

        wait_until_finished(graph.as_ref(), start.run_id).await;

        // Same factory, a plan without tasks: the runner refuses, the firing says so.
        let mut empty = test_plan();
        empty.project_id = Some(project_id);
        mock.create_plan(&empty).await.unwrap();
        let empty_trigger = trigger_of(empty.id, TriggerType::Event);
        mock.create_trigger(&empty_trigger).await.unwrap();
        let outcome = dispatcher
            .dispatch(&empty_trigger, signal("s2"))
            .await
            .unwrap();
        let DispatchOutcome::StartFailed { firing, error } = outcome else {
            panic!("expected a start failure, got {outcome:?}");
        };
        assert!(error.contains("no tasks"), "{error}");
        assert_eq!(firing.start_error.as_deref(), Some(error.as_str()));

        {
            *crate::runner::RUNNER_STATE.write().await = None;
        }
    }

    fn dispatcher_with(
        mock: &Arc<MockGraphStore>,
    ) -> (Arc<TriggerDispatcher>, Arc<RecordingStarter>) {
        let starter = Arc::new(RecordingStarter::on(mock.clone()));
        let dispatcher = Arc::new(TriggerDispatcher::new(
            mock.clone(),
            Arc::new(TriggerEngine::new(mock.clone())),
            starter.clone(),
        ));
        (dispatcher, starter)
    }

    /// (A) A schedule or event trigger written before authors were recorded
    /// starts no run: there is nobody to start it as, and the server's own
    /// account (full profile, bypass) is not an option. The firing says why.
    #[tokio::test]
    async fn an_authorless_schedule_or_event_trigger_never_starts_a_run() {
        for trigger_type in [TriggerType::Schedule, TriggerType::Event] {
            let mock = Arc::new(MockGraphStore::new());
            let dir = tempfile::tempdir().unwrap();
            let plan_id = runnable_plan(&mock, dir.path()).await;
            let mut trigger = trigger_of(plan_id, trigger_type.clone());
            trigger.author = None;
            mock.create_trigger(&trigger).await.unwrap();
            let (dispatcher, starter) = dispatcher_with(&mock);

            let outcome = dispatcher.dispatch(&trigger, signal("s1")).await.unwrap();
            let DispatchOutcome::StartFailed { firing, error } = outcome else {
                panic!("{trigger_type:?}: expected a start failure, got {outcome:?}");
            };
            assert!(error.contains("no recorded author"), "{error}");
            assert_eq!(firing.start_error.as_deref(), Some(error.as_str()));
            assert!(starter.calls.lock().await.is_empty(), "{trigger_type:?}");
        }
    }

    /// (A) The run of a schedule or event trigger starts as its author: an
    /// `agent_session` author of a third-party lineage hands the run its
    /// signed lineage, never a service account.
    #[tokio::test]
    async fn a_triggered_run_starts_as_the_triggers_author() {
        use crate::auth::jwt::agent_session_binding;
        for trigger_type in [TriggerType::Schedule, TriggerType::Event] {
            let mock = Arc::new(MockGraphStore::new());
            let dir = tempfile::tempdir().unwrap();
            let plan_id = runnable_plan(&mock, dir.path()).await;
            let author = agent_session_claims("third-s1", true, None, "bypassPermissions");
            register_user(mock.as_ref(), &author).await;
            let mut trigger = trigger_of(plan_id, trigger_type.clone());
            trigger.author = Some(TriggerAuthor::from_claims(&author));
            mock.create_trigger(&trigger).await.unwrap();
            let (dispatcher, starter) = dispatcher_with(&mock);

            let outcome = dispatcher.dispatch(&trigger, signal("s1")).await.unwrap();
            assert!(
                matches!(outcome, DispatchOutcome::Started { .. }),
                "{outcome:?}"
            );
            let claims = starter.claims.lock().await[0].clone().expect("claims");
            assert_eq!(claims.sub, author.sub);
            assert!(!claims.is_service_account());
            let binding = agent_session_binding(&claims).expect("an agent_session binding");
            assert!(
                binding.third_party,
                "{trigger_type:?}: the lineage reaches the run"
            );
            assert_eq!(binding.session_id, "third-s1");
            assert_eq!(binding.ceiling.as_deref(), Some("bypassPermissions"));
        }
    }

    /// (B) One key per signal, not only the last one: A, B, then A again (a
    /// redelivery behind another signal) starts two runs, not three.
    #[tokio::test]
    async fn a_signal_seen_before_another_one_is_still_a_duplicate() {
        let mock = Arc::new(MockGraphStore::new());
        let dir = tempfile::tempdir().unwrap();
        let plan_id = runnable_plan(&mock, dir.path()).await;
        let trigger = trigger_of(plan_id, TriggerType::Schedule);
        mock.create_trigger(&trigger).await.unwrap();
        let (dispatcher, starter) = dispatcher_with(&mock);

        let mut outcomes = Vec::new();
        for key in ["A", "B", "A"] {
            outcomes.push(dispatcher.dispatch(&trigger, signal(key)).await.unwrap());
            finish_all_runs(&mock).await;
        }
        assert!(matches!(outcomes[0], DispatchOutcome::Started { .. }));
        assert!(matches!(outcomes[1], DispatchOutcome::Started { .. }));
        assert!(
            matches!(outcomes[2], DispatchOutcome::Duplicate),
            "{:?}",
            outcomes[2]
        );
        assert_eq!(starter.calls.lock().await.len(), 2);
    }

    /// (C) Different signals racing on a trigger with a cooldown (two
    /// instances, two events): the cooldown is decided in the reservation,
    /// against the `last_fired` the winner wrote, so one run starts.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_signals_within_the_cooldown_start_one_run() {
        let mock = Arc::new(MockGraphStore::new());
        let dir = tempfile::tempdir().unwrap();
        let plan_id = runnable_plan(&mock, dir.path()).await;
        // An event trigger: at least MIN_AUTOMATIC_COOLDOWN_SECS between runs.
        let trigger = trigger_of(plan_id, TriggerType::Event);
        mock.create_trigger(&trigger).await.unwrap();
        let (dispatcher, starter) = dispatcher_with(&mock);

        let handles: Vec<_> = (0..8)
            .map(|i| {
                let dispatcher = dispatcher.clone();
                // Every dispatch read the trigger before any fired.
                let trigger = trigger.clone();
                tokio::spawn(async move {
                    dispatcher
                        .dispatch(&trigger, signal(&format!("event-{i}")))
                        .await
                        .unwrap()
                })
            })
            .collect();
        let mut skipped = 0;
        for handle in handles {
            if matches!(handle.await.unwrap(), DispatchOutcome::Skipped) {
                skipped += 1;
            }
        }
        assert_eq!(starter.calls.lock().await.len(), 1);
        assert_eq!(skipped, 7);
    }

    /// (D) An event chain longer than MAX_EVENT_CHAIN_DEPTH is refused (and
    /// recorded); within it, the run carries its depth on.
    #[tokio::test]
    async fn an_event_chain_beyond_the_limit_is_refused() {
        let mock = Arc::new(MockGraphStore::new());
        let dir = tempfile::tempdir().unwrap();
        let plan_id = runnable_plan(&mock, dir.path()).await;
        let (dispatcher, starter) = dispatcher_with(&mock);

        let deep = trigger_of(plan_id, TriggerType::Event);
        mock.create_trigger(&deep).await.unwrap();
        let request = FireRequest {
            dedupe_key: "e1".into(),
            chain_depth: Some(MAX_EVENT_CHAIN_DEPTH + 1),
            ..FireRequest::default()
        };
        let outcome = dispatcher.dispatch(&deep, request).await.unwrap();
        let DispatchOutcome::StartFailed { firing, error } = outcome else {
            panic!("expected a refusal, got {outcome:?}");
        };
        assert!(error.contains("event chain too deep"), "{error}");
        assert!(firing.start_error.is_some());
        assert!(starter.calls.lock().await.is_empty());

        let last = trigger_of(plan_id, TriggerType::Event);
        mock.create_trigger(&last).await.unwrap();
        let request = FireRequest {
            dedupe_key: "e2".into(),
            chain_depth: Some(MAX_EVENT_CHAIN_DEPTH),
            ..FireRequest::default()
        };
        let outcome = dispatcher.dispatch(&last, request).await.unwrap();
        assert!(
            matches!(outcome, DispatchOutcome::Started { .. }),
            "{outcome:?}"
        );
        assert!(matches!(
            starter.calls.lock().await[0].1,
            TriggerSource::Event { chain_depth, .. } if chain_depth == MAX_EVENT_CHAIN_DEPTH
        ));
    }

    /// (E) A plan linked to several projects, none of them its main one: the
    /// run is not started in whichever came first, the firing says why.
    #[tokio::test]
    async fn a_plan_of_several_projects_without_a_main_one_is_a_start_error() {
        let mock = Arc::new(MockGraphStore::new());
        let dir = tempfile::tempdir().unwrap();
        let plan = test_plan();
        mock.create_plan(&plan).await.unwrap();
        mock.create_task(plan.id, &test_task()).await.unwrap();
        for slug in ["first-project", "second-project"] {
            let mut project = crate::test_helpers::test_project_named(slug);
            project.root_path = dir.path().to_string_lossy().into_owned();
            mock.create_project(&project).await.unwrap();
            mock.project_plans
                .write()
                .await
                .entry(project.id)
                .or_default()
                .push(plan.id);
        }
        let trigger = trigger_of(plan.id, TriggerType::Schedule);
        mock.create_trigger(&trigger).await.unwrap();
        let (dispatcher, starter) = dispatcher_with(&mock);

        let outcome = dispatcher.dispatch(&trigger, signal("s1")).await.unwrap();
        let DispatchOutcome::StartFailed { firing, error } = outcome else {
            panic!("expected a start failure, got {outcome:?}");
        };
        assert!(error.contains("belongs to 2 projects"), "{error}");
        assert_eq!(firing.start_error.as_deref(), Some(error.as_str()));
        assert!(starter.calls.lock().await.is_empty());
    }

    /// (Round 2, finding 3) The author is checked when the trigger fires: a
    /// person who is no longer a user starts no run; the firing says why and
    /// the trigger is disabled (`author_revoked`), until someone enables it
    /// again (which records them as the author and clears the reason).
    #[tokio::test]
    async fn a_trigger_whose_author_was_removed_does_not_start() {
        let mock = Arc::new(MockGraphStore::new());
        let dir = tempfile::tempdir().unwrap();
        let plan_id = runnable_plan(&mock, dir.path()).await;
        let person = person_claims();
        register_user(mock.as_ref(), &person).await;
        let mut trigger = trigger_of(plan_id, TriggerType::Schedule);
        trigger.author = Some(TriggerAuthor::from_claims(&person));
        mock.create_trigger(&trigger).await.unwrap();
        let (dispatcher, starter) = dispatcher_with(&mock);

        // A user: the run starts.
        let outcome = dispatcher.dispatch(&trigger, signal("m1")).await.unwrap();
        assert!(
            matches!(outcome, DispatchOutcome::Started { .. }),
            "{outcome:?}"
        );
        finish_all_runs(&mock).await;

        // Removed: no run, the firing says why, the trigger is disabled.
        let user_id: Uuid = person.sub.parse().unwrap();
        mock.users.write().await.remove(&user_id);
        let outcome = dispatcher.dispatch(&trigger, signal("m2")).await.unwrap();
        let DispatchOutcome::StartFailed { firing, error } = outcome else {
            panic!("expected a refusal, got {outcome:?}");
        };
        assert!(error.contains("no longer a user"), "{error}");
        assert_eq!(firing.start_error.as_deref(), Some(error.as_str()));
        assert_eq!(starter.calls.lock().await.len(), 1);
        let disabled = mock.get_trigger(trigger.id).await.unwrap().unwrap();
        assert!(!disabled.enabled);
        assert_eq!(disabled.disabled_reason.as_deref(), Some(AUTHOR_REVOKED));

        // Someone enables it again: they are the author, the reason is gone.
        let other = person_claims();
        register_user(mock.as_ref(), &other).await;
        let enabled = mock
            .enable_trigger_as(trigger.id, &TriggerAuthor::from_claims(&other))
            .await
            .unwrap()
            .unwrap();
        assert!(enabled.enabled && enabled.disabled_reason.is_none());
        let outcome = dispatcher.dispatch(&enabled, signal("m3")).await.unwrap();
        assert!(
            matches!(outcome, DispatchOutcome::Started { .. }),
            "{outcome:?}"
        );

        // The anonymous user (no-auth mode) and internal identities have no
        // account to lose: never revoked.
        for sub in [
            crate::auth::jwt::ANONYMOUS_USER_ID.to_string(),
            TEST_AUTHOR.to_string(),
        ] {
            finish_all_runs(&mock).await;
            let mut t = trigger_of(plan_id, TriggerType::Schedule);
            t.author.as_mut().unwrap().sub = sub.clone();
            mock.create_trigger(&t).await.unwrap();
            let outcome = dispatcher.dispatch(&t, signal("m4")).await.unwrap();
            assert!(
                matches!(outcome, DispatchOutcome::Started { .. }),
                "{sub}: {outcome:?}"
            );
        }
    }

    /// (Round 2, nit) A refusal that no race decides comes before the
    /// reservation: it burns neither the signal's key nor the cooldown, so
    /// once the cause is gone the same signal still starts its run.
    #[tokio::test]
    async fn a_refusal_before_the_reservation_burns_neither_the_key_nor_the_cooldown() {
        let mock = Arc::new(MockGraphStore::new());
        let dir = tempfile::tempdir().unwrap();
        let plan_id = runnable_plan(&mock, dir.path()).await;
        let mut trigger = trigger_of(plan_id, TriggerType::Event);
        mock.create_trigger(&trigger).await.unwrap();
        let (dispatcher, starter) = dispatcher_with(&mock);

        let too_deep = FireRequest {
            dedupe_key: "e1".into(),
            chain_depth: Some(MAX_EVENT_CHAIN_DEPTH + 1),
            ..FireRequest::default()
        };
        let outcome = dispatcher.dispatch(&trigger, too_deep).await.unwrap();
        assert!(matches!(outcome, DispatchOutcome::StartFailed { .. }));
        // Read back as the provider would: the refusal moved no last_fired.
        trigger = mock.get_trigger(trigger.id).await.unwrap().unwrap();
        assert!(trigger.last_fired.is_none());

        let outcome = dispatcher.dispatch(&trigger, signal("e1")).await.unwrap();
        assert!(
            matches!(outcome, DispatchOutcome::Started { .. }),
            "{outcome:?}"
        );
        assert_eq!(starter.calls.lock().await.len(), 1);
    }

    /// (Round 3, finding 4) The author is checked against the server's access
    /// policy when the trigger fires, with the user's current email: someone
    /// removed from the allow-list starts no run, as their requests are
    /// refused; the trigger is disabled (`author_revoked`).
    #[tokio::test]
    async fn a_trigger_whose_author_left_the_allow_list_does_not_start() {
        let mock = Arc::new(MockGraphStore::new());
        let dir = tempfile::tempdir().unwrap();
        let plan_id = runnable_plan(&mock, dir.path()).await;
        let person = person_claims();
        register_user(mock.as_ref(), &person).await;
        let mut trigger = trigger_of(plan_id, TriggerType::Schedule);
        trigger.author = Some(TriggerAuthor::from_claims(&person));
        mock.create_trigger(&trigger).await.unwrap();
        let policy = |allowed: &str| {
            let mut config = crate::test_helpers::test_auth_config();
            config.allowed_emails = Some(vec![allowed.to_string()]);
            Some(config)
        };
        let starter = Arc::new(RecordingStarter::on(mock.clone()));
        let dispatcher_under = |allowed: &str| {
            TriggerDispatcher::new(
                mock.clone(),
                Arc::new(TriggerEngine::new(mock.clone())),
                starter.clone(),
            )
            .with_access_policy(policy(allowed))
        };

        // On the allow-list: the run starts.
        let outcome = dispatcher_under(&person.email)
            .dispatch(&trigger, signal("m1"))
            .await
            .unwrap();
        assert!(
            matches!(outcome, DispatchOutcome::Started { .. }),
            "{outcome:?}"
        );
        finish_all_runs(&mock).await;

        // Removed from it: no run, recorded, disabled.
        let outcome = dispatcher_under("someone-else@example.com")
            .dispatch(&trigger, signal("m2"))
            .await
            .unwrap();
        let DispatchOutcome::StartFailed { error, .. } = outcome else {
            panic!("expected a refusal, got {outcome:?}");
        };
        assert!(error.contains("no longer allowed in"), "{error}");
        assert_eq!(starter.calls.lock().await.len(), 1);
        let disabled = mock.get_trigger(trigger.id).await.unwrap().unwrap();
        assert!(!disabled.enabled);
        assert_eq!(disabled.disabled_reason.as_deref(), Some(AUTHOR_REVOKED));
    }

    /// (Round 3, nit) Approval and mark are compared as values, never as two
    /// clocks: an approving instance whose clock runs ahead (its
    /// `recorded_at` later than the database's mark) does not let a later
    /// third-party write run at full privilege.
    #[tokio::test]
    async fn approval_is_decided_without_comparing_clocks() {
        let mock = Arc::new(MockGraphStore::new());
        let dir = tempfile::tempdir().unwrap();
        let plan_id = runnable_plan(&mock, dir.path()).await;
        let mut trigger = trigger_of(plan_id, TriggerType::Schedule);
        trigger.author.as_mut().unwrap().recorded_at = Utc::now() + chrono::Duration::days(1);
        let trigger = mock.create_trigger(&trigger).await.unwrap();
        let (dispatcher, starter) = dispatcher_with(&mock);

        // Written by a third party after the approval.
        mock.mark_third_party_write(crate::runner::PlanContent::Plan(plan_id))
            .await
            .unwrap();
        let trigger = mock.get_trigger(trigger.id).await.unwrap().unwrap();
        let outcome = dispatcher.dispatch(&trigger, signal("m1")).await.unwrap();
        assert!(
            matches!(outcome, DispatchOutcome::Started { .. }),
            "{outcome:?}"
        );
        let claims = starter.claims.lock().await[0].clone().unwrap();
        assert!(
            crate::auth::jwt::agent_session_binding(&claims).is_some_and(|b| b.third_party),
            "restricted, whatever the approving instance's clock said"
        );
    }

    /// (Round 3, nit) The plan's mark is read before the reservation: a read
    /// that fails is an error of the dispatch and burns no signal, so the
    /// same signal starts its run once the graph answers again.
    #[tokio::test]
    async fn a_mark_read_error_burns_no_signal() {
        use std::sync::atomic::Ordering;
        let mock = Arc::new(MockGraphStore::new());
        let dir = tempfile::tempdir().unwrap();
        let plan_id = runnable_plan(&mock, dir.path()).await;
        let trigger = trigger_of(plan_id, TriggerType::Schedule);
        mock.create_trigger(&trigger).await.unwrap();
        let (dispatcher, starter) = dispatcher_with(&mock);

        mock.fail_mark_read.store(true, Ordering::SeqCst);
        assert!(dispatcher.dispatch(&trigger, signal("m1")).await.is_err());
        mock.fail_mark_read.store(false, Ordering::SeqCst);
        let outcome = dispatcher.dispatch(&trigger, signal("m1")).await.unwrap();
        assert!(
            matches!(outcome, DispatchOutcome::Started { .. }),
            "{outcome:?}"
        );
        assert_eq!(starter.calls.lock().await.len(), 1);
    }
}
