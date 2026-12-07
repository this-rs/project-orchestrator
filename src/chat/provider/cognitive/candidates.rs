//! Candidates: the (instance, model) pairs a request may be routed to.
//!
//! Hard constraints only; scoring is not here. A pair that fails a constraint
//! is rejected with a typed, displayable [`RejectReason`], so a decision can
//! say why an alternative was not eligible. Prices come from nexus
//! (`ModelInfo.pricing`, decision A1): this module owns no price table.
//!
//! The filter applies to automatic slots only. A choice the caller named
//! (request, task, persona) is never filtered nor substituted (A16, A20).
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use nexus_claude::agent::{Capabilities, CostBasis, ImageSupportSource, ModelPrice, SandboxLevel};
use serde::{Deserialize, Serialize};

use super::signature::TaskSignature;
use crate::chat::provider::resolver::is_remote_instance;

/// Output tokens assumed for the cost estimate of one median turn.
const TURN_OUTPUT_TOKENS: f64 = 2_000.0;

/// What is known about one model of one instance, at decision time.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelFacts {
    /// Instance identifier.
    pub provider_id: String,
    /// Model identifier.
    pub model: String,
    /// The model calls tools.
    pub supports_tools: bool,
    /// The model accepts images.
    pub supports_images: bool,
    /// A negative snapshot is not a model refusal unless its origin says so.
    pub images_source: ImageSupportSource,
    /// Context window in tokens; `None` when unknown (never assumed).
    pub context_window: Option<u64>,
    /// Why the window is unknown, when its source can say (Claude Code: the live
    /// catalog). `None` with a known window, or when nothing names the cause.
    pub window_unknown: Option<UnknownWindow>,
    /// Price per million tokens, from nexus; `None` when unknown.
    pub price: Option<ModelPrice>,
    /// How the cost is accounted.
    pub cost_basis: CostBasis,
    /// Live health: `Some(false)` is unhealthy, `None` was not measured.
    pub healthy: Option<bool>,
    /// The project consented to this instance (A28).
    pub allowed_for_project: bool,
    /// The tools run inside a sandbox.
    pub sandboxed: bool,
    /// The account refuses until this instant: the provider's own report, a refusal that named
    /// its reset, or a person's entry (QUOTA). Not health: an exhausted account answers, and says
    /// no. `None` when nothing is known, or once the reset has passed.
    pub quota_exhausted: Option<QuotaExhaustion>,
    /// How full this instance's fullest window is (`0.0..=1.0`), when a report says so (QUOTA).
    /// Only a soft preference in the scorer: `None` is "nobody measured", never "empty".
    pub quota_utilization: Option<f64>,
}

/// Until when an account refuses (`QuotaRegistry::exhausted`, as the filter reads it).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuotaExhaustion {
    /// The instant it serves again (epoch ms).
    pub resets_at_ms: u64,
    /// The window that is full, when one is named (`seven_day`).
    pub window: Option<String>,
}

impl ModelFacts {
    /// Facts from the capabilities nexus reports for the model.
    pub fn from_capabilities(
        provider_id: impl Into<String>,
        model: impl Into<String>,
        caps: &Capabilities,
        price: Option<ModelPrice>,
        healthy: Option<bool>,
        allowed_for_project: bool,
    ) -> Self {
        Self {
            provider_id: provider_id.into(),
            model: model.into(),
            supports_tools: caps.tools,
            supports_images: caps.images,
            images_source: caps.images_source,
            context_window: caps.context_window.map(|w| w.value),
            window_unknown: None,
            price,
            cost_basis: caps.cost,
            healthy,
            allowed_for_project,
            sandboxed: caps.sandbox != SandboxLevel::None,
            quota_exhausted: None,
            quota_utilization: None,
        }
    }

    /// Estimated USD of one median turn for `signature`; `None` when the price
    /// is unknown (never zero) or the cost is not marginal money.
    pub fn estimated_turn_cost_usd(&self, signature: &TaskSignature) -> Option<f64> {
        if matches!(self.cost_basis, CostBasis::Free | CostBasis::Subscription) {
            return None;
        }
        let price = self.price?;
        Some(
            (signature.context_need_tokens as f64 * price.input_per_mtok
                + TURN_OUTPUT_TOKENS * price.output_per_mtok)
                / 1_000_000.0,
        )
    }
}

/// Why a pair is not eligible.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum RejectReason {
    /// A machine is chosen by a person, never by the router.
    Remote,
    /// The project did not consent to this instance's origin.
    NotAllowed,
    /// The account refuses until `resets_at_ms` (its quota is used up, QUOTA): not a health
    /// failure, the instance is back by itself at that instant.
    QuotaExhausted {
        /// The instant it serves again (epoch ms).
        resets_at_ms: u64,
        /// The window that is full, when one is named.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window: Option<String>,
    },
    /// ONE model of the instance refuses until `resets_at_ms` (QUOTA, a typed provider refusal
    /// named the model): the instance's other models stay eligible. Distinguishable from
    /// [`Self::QuotaExhausted`], which condemns the whole instance.
    QuotaExhaustedModel {
        /// The instant the model serves again (epoch ms).
        resets_at_ms: u64,
        /// The model that is held out.
        model: String,
    },
    /// The instance is unhealthy right now.
    Unhealthy,
    /// The request needs tools and the model cannot call them.
    NoTools,
    /// The window is smaller than the request needs, or unknown.
    ContextTooSmall {
        /// Tokens the request needs.
        need: u64,
        /// Tokens the model holds; `None` when unknown.
        have: Option<u64>,
    },
    /// The window is unknown and its source says why (Claude Code: the live
    /// catalog is offline, or lists no window for the model). Never assumed.
    WindowUnknown {
        /// Tokens the request needs.
        need: u64,
        /// Why the window is unknown.
        why: UnknownWindow,
    },
    /// The input carries images and the model cannot read them.
    NoImages,
    /// The model's vision is unknown; keep the refusal distinct without allowing the send.
    ImagesUnknown,
    /// Our adapter cannot carry images, regardless of the model's own vision.
    ImageAdapterUnavailable,
    /// A median turn costs more than the marginal budget left.
    OverBudget,
    /// Trust mode on a third party without a sandbox (A35). No longer produced: decision
    /// ebd2b7e7 (2026-10-07) opens `Trust` on every provider except a remote machine without
    /// `allow_trust`, and a remote machine is never a candidate ([`Self::Remote`]). Kept so
    /// the decisions stored before still read.
    TrustWithoutSandbox,
}

impl RejectReason {
    /// Stable code, for logs and the UI.
    pub fn code(&self) -> &'static str {
        match self {
            Self::Remote => "remote",
            Self::NotAllowed => "not_allowed",
            Self::QuotaExhausted { .. } => "quota_exhausted",
            Self::QuotaExhaustedModel { .. } => "quota_exhausted_model",
            Self::Unhealthy => "unhealthy",
            Self::NoTools => "no_tools",
            Self::ContextTooSmall { .. } => "context_too_small",
            Self::WindowUnknown { .. } => "window_unknown",
            Self::NoImages => "no_images",
            Self::ImagesUnknown => "images_unknown",
            Self::ImageAdapterUnavailable => "image_adapter_unavailable",
            Self::OverBudget => "over_budget",
            Self::TrustWithoutSandbox => "trust_without_sandbox",
        }
    }

    /// Stable code of the cause, when the reason carries one (`window_unknown`:
    /// `catalog_offline` or `not_in_catalog`), for the decision log.
    pub fn why(&self) -> Option<&'static str> {
        match self {
            Self::WindowUnknown { why, .. } => Some(why.code()),
            _ => None,
        }
    }
}

/// Why a model's window is unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnknownWindow {
    /// The live Models API was not reached (no credential, unreachable, nothing
    /// fetched yet): the static fallback carries no window.
    CatalogOffline,
    /// The live catalog does not list this model, or lists it without
    /// `max_input_tokens`.
    NotInCatalog,
}

impl UnknownWindow {
    /// Stable code, the same as its serialized form.
    pub fn code(&self) -> &'static str {
        match self {
            Self::CatalogOffline => "catalog_offline",
            Self::NotInCatalog => "not_in_catalog",
        }
    }
}

impl std::fmt::Display for UnknownWindow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::CatalogOffline => "window unknown: catalog offline",
            Self::NotInCatalog => "window unknown: not reported by the live catalog",
        })
    }
}

/// Lecture du cache de prompt Anthropic : 0,1 × le prix d'entrée.
pub const ANTHROPIC_CACHE_READ_FACTOR: f64 = 0.1;
/// Écriture du cache de prompt Anthropic (TTL 5 min) : 1,25 × le prix d'entrée.
pub const ANTHROPIC_CACHE_WRITE_FACTOR: f64 = 1.25;

/// Complète les prix de cache d'un modèle Anthropic à partir de son prix d'entrée publié.
/// Un prix de cache déjà présent est gardé ; un prix d'entrée absent ou non fini laisse
/// `None` (jamais de prix inventé).
pub fn with_anthropic_cache_prices(mut price: ModelPrice) -> ModelPrice {
    if price.input_per_mtok.is_finite() && price.input_per_mtok > 0.0 {
        price.cache_read_per_mtok = price
            .cache_read_per_mtok
            .or(Some(price.input_per_mtok * ANTHROPIC_CACHE_READ_FACTOR));
        price.cache_write_per_mtok = price
            .cache_write_per_mtok
            .or(Some(price.input_per_mtok * ANTHROPIC_CACHE_WRITE_FACTOR));
    }
    price
}

/// The Claude Code models the router may choose from: one per model of the
/// live Anthropic catalog, with the window the Models API reports for it
/// (`max_input_tokens`) and the other capabilities the Claude Code provider
/// declares (`caps_of`: tools, images, cost basis, sandbox).
///
/// A window is never invented: offline, or for a model the listing gives none,
/// the window is `None` and [`UnknownWindow`] says why, so the filter rejects the
/// model with that reason. The price is nexus's when it has one (`price_of`),
/// else unknown (A1: no price table here).
pub fn claude_code_facts(
    provider_id: &str,
    catalog: &crate::chat::model_catalog::CatalogSnapshot,
    caps_of: impl Fn(&str) -> Capabilities,
    price_of: impl Fn(&str) -> Option<ModelPrice>,
    healthy: Option<bool>,
    allowed_for_project: bool,
) -> Vec<ModelFacts> {
    catalog
        .models
        .iter()
        .map(|model| {
            let caps = caps_of(&model.id);
            let mut facts = ModelFacts::from_capabilities(
                provider_id,
                model.id.clone(),
                &caps,
                price_of(&model.id),
                healthy,
                allowed_for_project,
            );
            // The catalog's window first; the provider's own (configured) one
            // only when the catalog has none.
            facts.context_window = model.max_input_tokens.or(facts.context_window);
            if facts.context_window.is_none() {
                facts.window_unknown = Some(if catalog.live {
                    UnknownWindow::NotInCatalog
                } else {
                    UnknownWindow::CatalogOffline
                });
            }
            facts
        })
        .collect()
}

/// Marks every pair of `pool` whose instance refuses right now, at the registry's clock (QUOTA).
/// Called each time a pool is built: an instance whose reset has passed is simply not marked
/// any more, and is eligible again without anyone doing anything.
pub fn apply_quota(pool: &mut [ModelFacts], quota: &crate::chat::provider::quota::QuotaRegistry) {
    for facts in pool {
        // An account-wide exhaustion condemns every model of the instance and wins the reason
        // (it may reset later than a single-model hold; the model must not slip back earlier).
        // When the account itself is free, a per-model hold marks ONLY that model, and its
        // `window` carries `model:<name>` so `check` can name the model in the rejection.
        let held = quota
            .exhausted(&facts.provider_id)
            .or_else(|| quota.model_exhausted(&facts.provider_id, &facts.model));
        facts.quota_exhausted = held.map(|held| QuotaExhaustion {
            resets_at_ms: held.resets_at_ms,
            window: held.window,
        });
        facts.quota_utilization = quota.pressure(&facts.provider_id);
    }
}

/// A pair that was not eligible, and why.
#[derive(Debug, Clone, PartialEq)]
pub struct Rejected {
    /// The pair.
    pub candidate: ModelFacts,
    /// First constraint it failed.
    pub reason: RejectReason,
}

/// Who named the pair a slot would hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Slot {
    /// Request, task or persona named it: never filtered, never substituted.
    Explicit,
    /// A rule, the default or the router chose it: subject to the constraints.
    Automatic,
}

/// Outcome of the filter.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Filtered {
    /// Eligible pairs, in input order.
    pub eligible: Vec<ModelFacts>,
    /// Pairs rejected, with their first failing constraint.
    pub rejected: Vec<Rejected>,
}

/// Why the first failing constraint, if any. Order: ownership of the choice
/// (remote, consent, health) before capability before money.
fn check(signature: &TaskSignature, facts: &ModelFacts) -> Option<RejectReason> {
    if is_remote_instance(&facts.provider_id) {
        return Some(RejectReason::Remote);
    }
    if !facts.allowed_for_project {
        return Some(RejectReason::NotAllowed);
    }
    // Before health: an exhausted account is healthy, and the reason must say when it is back.
    if let Some(quota) = &facts.quota_exhausted {
        // A model-scoped hold is carried as `window: "model:<name>"` (quota.rs): name the model,
        // so the reason is distinguishable from an account-wide exhaustion.
        if let Some(model) = quota
            .window
            .as_deref()
            .and_then(|w| w.strip_prefix("model:"))
        {
            return Some(RejectReason::QuotaExhaustedModel {
                resets_at_ms: quota.resets_at_ms,
                model: model.to_owned(),
            });
        }
        return Some(RejectReason::QuotaExhausted {
            resets_at_ms: quota.resets_at_ms,
            window: quota.window.clone(),
        });
    }
    if facts.healthy == Some(false) {
        return Some(RejectReason::Unhealthy);
    }
    if signature.needs_tools && !facts.supports_tools {
        return Some(RejectReason::NoTools);
    }
    match (facts.context_window, facts.window_unknown) {
        (Some(window), _) if window >= signature.context_need_tokens => {}
        (None, Some(why)) => {
            return Some(RejectReason::WindowUnknown {
                need: signature.context_need_tokens,
                why,
            })
        }
        (have, _) => {
            return Some(RejectReason::ContextTooSmall {
                need: signature.context_need_tokens,
                have,
            })
        }
    }
    if signature.needs_images && !facts.supports_images {
        return Some(match facts.images_source {
            ImageSupportSource::Catalog
            | ImageSupportSource::Reported
            | ImageSupportSource::Configured
            | ImageSupportSource::Probed => RejectReason::NoImages,
            ImageSupportSource::Adapter => RejectReason::ImageAdapterUnavailable,
            _ => RejectReason::ImagesUnknown,
        });
    }
    let cost = facts.estimated_turn_cost_usd(signature);
    if matches!((signature.budget_remaining_usd, cost), (Some(budget), Some(cost)) if cost > budget)
    {
        return Some(RejectReason::OverBudget);
    }
    // `Trust` gates nothing here: the rule (decision ebd2b7e7, which replaces A35) refuses it
    // only on a remote machine without `allow_trust` (`ChatManager::authorize_provider_use`),
    // and a remote machine never gets this far. The sandbox level informs, it never filters.
    None
}

/// Filters `pool` for `signature`. An explicit slot is outside the filter: `None`.
/// Whether the session runs in `Trust` filters nothing (see
/// [`RejectReason::TrustWithoutSandbox`]).
pub fn apply(slot: Slot, signature: &TaskSignature, pool: &[ModelFacts]) -> Option<Filtered> {
    if slot == Slot::Explicit {
        return None;
    }
    let mut filtered = Filtered::default();
    for facts in pool {
        match check(signature, facts) {
            None => filtered.eligible.push(facts.clone()),
            Some(reason) => filtered.rejected.push(Rejected {
                candidate: facts.clone(),
                reason,
            }),
        }
    }
    Some(filtered)
}

/// Health of an instance, remembered for a short while so a decision never
/// probes N instances. One probe per instance per window.
///
/// Keyed by `(instance, the operator PATH generation it was measured under)`: a PATH change
/// bumps the generation, so a health measured under the OLD PATH is never read under the new
/// one. A slow probe of `A` stores under `A`'s generation and cannot shadow `B` (HOST-TOOLCHAIN,
/// review of 288d90033).
pub struct HealthCache {
    ttl: Duration,
    entries: Mutex<HashMap<(String, u64), (Instant, bool)>>,
    /// The newest generation ever written. A write under an OLDER generation (a slow probe that
    /// started before a PATH change) is dropped, not stored, so the map never grows past the
    /// entries of one generation (true bound, review of 6e4c34720).
    high: std::sync::atomic::AtomicU64,
}

impl HealthCache {
    /// A cache whose entries live `ttl`.
    pub fn new(ttl: Duration) -> Self {
        Self {
            ttl,
            entries: Mutex::new(HashMap::new()),
            high: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// The default window: 60 s.
    pub fn standard() -> Self {
        Self::new(Duration::from_secs(60))
    }

    /// The remembered health of `provider_id` under `generation`, `None` when absent or
    /// expired — including when it was measured under another PATH generation.
    pub fn get(&self, provider_id: &str, generation: u64, now: Instant) -> Option<bool> {
        let entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        entries
            .get(&(provider_id.to_owned(), generation))
            .filter(|(at, _)| now.saturating_duration_since(*at) < self.ttl)
            .map(|(_, healthy)| *healthy)
    }

    /// Remembers a measure under `generation`, and BOUNDS growth: a write under a generation
    /// OLDER than the newest one seen (a slow probe that started before a PATH change) is
    /// dropped — storing it would re-add an unreachable entry and let a straggler grow the map.
    /// A newer generation drops the entries of the older one.
    pub fn put(&self, provider_id: &str, generation: u64, healthy: bool, now: Instant) {
        use std::sync::atomic::Ordering;
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let high = self.high.load(Ordering::SeqCst);
        if generation < high {
            return; // a straggler from an older generation: never stored
        }
        if generation > high {
            self.high.store(generation, Ordering::SeqCst);
            entries.retain(|(_, g), _| *g >= generation);
        }
        entries.insert((provider_id.to_owned(), generation), (now, healthy));
    }

    /// Forgets every measure: the next pool build checks again. Called when the vault
    /// is unlocked, since what it measured while locked no longer holds.
    pub fn clear(&self) {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// The remembered health under `generation`, else `probe()`'s answer, remembered.
    /// `probe` runs at most once per instance per generation per window.
    pub fn get_or_probe(
        &self,
        provider_id: &str,
        generation: u64,
        now: Instant,
        probe: impl FnOnce() -> bool,
    ) -> bool {
        if let Some(healthy) = self.get(provider_id, generation, now) {
            return healthy;
        }
        let healthy = probe();
        self.put(provider_id, generation, healthy, now);
        healthy
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::provider::cognitive::signature::{ContextHints, TaskClass};
    use crate::chat::provider::limits::ManualClock;
    use crate::chat::provider::quota::QuotaRegistry;
    use crate::chat::provider::resolver::CLAUDE_CODE;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use std::sync::Arc;

    fn good() -> ModelFacts {
        ModelFacts {
            provider_id: "deepseek".into(),
            model: "v4".into(),
            supports_tools: true,
            supports_images: true,
            images_source: nexus_claude::agent::ImageSupportSource::Configured,
            context_window: Some(128_000),
            window_unknown: None,
            price: Some(ModelPrice {
                input_per_mtok: 1.0,
                output_per_mtok: 2.0,
                cache_read_per_mtok: None,
                cache_write_per_mtok: None,
            }),
            cost_basis: CostBasis::Priced,
            healthy: Some(true),
            allowed_for_project: true,
            sandboxed: false,
            quota_exhausted: None,
            quota_utilization: None,
        }
    }

    fn signature() -> TaskSignature {
        TaskSignature::utility(TaskClass::UtilityFeatureGraph, 20_000, None)
    }

    fn tooled() -> TaskSignature {
        TaskSignature::from_chat_request("hello", false, None, ContextHints::default())
    }

    fn reason(signature: &TaskSignature, facts: ModelFacts) -> Option<RejectReason> {
        let out = apply(Slot::Automatic, signature, &[facts]).unwrap();
        out.rejected.into_iter().next().map(|r| r.reason)
    }

    #[test]
    fn a_pair_that_meets_every_constraint_is_eligible() {
        let out = apply(Slot::Automatic, &tooled(), &[good()]).unwrap();
        assert_eq!(out.eligible, vec![good()]);
        assert!(out.rejected.is_empty());
    }

    #[test]
    fn a_remote_machine_is_never_a_candidate() {
        let mut facts = good();
        facts.provider_id = "claude-code@box".into();
        assert_eq!(reason(&tooled(), facts), Some(RejectReason::Remote));
    }

    #[test]
    fn a_pair_without_the_projects_consent_is_not_allowed() {
        let mut facts = good();
        facts.allowed_for_project = false;
        assert_eq!(reason(&tooled(), facts), Some(RejectReason::NotAllowed));
    }

    #[test]
    fn an_unhealthy_instance_is_out_and_an_unmeasured_one_is_in() {
        let mut facts = good();
        facts.healthy = Some(false);
        assert_eq!(
            reason(&tooled(), facts.clone()),
            Some(RejectReason::Unhealthy)
        );
        facts.healthy = None;
        assert_eq!(reason(&tooled(), facts), None);
    }

    #[test]
    fn a_request_that_needs_tools_refuses_a_model_that_cannot_call_them() {
        let mut facts = good();
        facts.supports_tools = false;
        assert_eq!(
            reason(&tooled(), facts.clone()),
            Some(RejectReason::NoTools)
        );
        // A utility call needs none.
        assert_eq!(reason(&signature(), facts), None);
    }

    #[test]
    fn a_window_smaller_than_the_need_or_unknown_is_rejected() {
        let mut facts = good();
        facts.context_window = Some(4_000);
        let need = signature().context_need_tokens;
        assert_eq!(
            reason(&signature(), facts.clone()),
            Some(RejectReason::ContextTooSmall {
                need,
                have: Some(4_000)
            })
        );
        facts.context_window = None;
        assert_eq!(
            reason(&signature(), facts),
            Some(RejectReason::ContextTooSmall { need, have: None })
        );
    }

    #[test]
    fn images_need_a_model_that_reads_them() {
        let mut with_images = tooled();
        with_images.needs_images = true;
        let mut facts = good();
        facts.supports_images = false;
        assert_eq!(
            reason(&with_images, facts.clone()),
            Some(RejectReason::NoImages)
        );
        assert_eq!(reason(&tooled(), facts), None);
    }

    #[test]
    fn a_turn_dearer_than_the_budget_left_is_rejected_and_an_unknown_price_passes() {
        let mut signature = signature();
        signature.budget_remaining_usd = Some(0.000_001);
        assert_eq!(reason(&signature, good()), Some(RejectReason::OverBudget));
        // Unknown price: never zero, never a reason to refuse.
        let mut unpriced = good();
        unpriced.price = None;
        assert_eq!(reason(&signature, unpriced), None);
        // A free or subscription model costs no marginal money.
        let mut free = good();
        free.cost_basis = CostBasis::Free;
        assert_eq!(reason(&signature, free), None);
    }

    /// Decision ebd2b7e7: `Trust` opens on every provider except a remote machine without
    /// `allow_trust`, the rule `authorize_provider_use` applies. The filter takes no trust
    /// flag at all: an unsandboxed third party stays a candidate, and a remote machine is
    /// out whatever its record says (a machine is chosen by a person).
    #[test]
    fn trust_rejects_no_provider_the_open_path_accepts() {
        assert_eq!(reason(&tooled(), good()), None);
        let mut claude = good();
        claude.provider_id = CLAUDE_CODE.into();
        assert_eq!(reason(&tooled(), claude), None);
        let mut remote = good();
        remote.provider_id = "claude-code@box".into();
        assert_eq!(reason(&tooled(), remote), Some(RejectReason::Remote));
    }

    #[test]
    fn an_explicit_choice_never_enters_the_filter() {
        let mut facts = good();
        facts.allowed_for_project = false;
        facts.supports_tools = false;
        assert_eq!(apply(Slot::Explicit, &tooled(), &[facts]), None);
    }

    #[test]
    fn the_first_failing_constraint_is_the_one_reported() {
        let mut facts = good();
        facts.allowed_for_project = false;
        facts.healthy = Some(false);
        facts.supports_tools = false;
        assert_eq!(reason(&tooled(), facts), Some(RejectReason::NotAllowed));
    }

    #[test]
    fn health_is_probed_once_per_instance_per_generation_per_window() {
        let cache = HealthCache::new(Duration::from_secs(60));
        let t0 = Instant::now();
        let gen = 0u64;
        let mut probes = 0;
        for _ in 0..5 {
            assert!(cache.get_or_probe("a", gen, t0, || {
                probes += 1;
                true
            }));
        }
        assert_eq!(probes, 1);
        // Another instance is its own entry; an expired entry is probed again.
        assert!(!cache.get_or_probe("b", gen, t0, || false));
        let later = t0 + Duration::from_secs(61);
        assert_eq!(cache.get("a", gen, later), None);
        assert!(!cache.get_or_probe("a", gen, later, || false));
        // A PATH change (generation) is a MISS: a health measured under the old PATH is not
        // read under the new one, so a stale `A` cannot shadow `B` (HOST-TOOLCHAIN).
        assert_eq!(cache.get("a", gen + 1, t0), None);
        assert!(cache.get_or_probe("a", gen + 1, t0, || true));
    }

    #[test]
    fn clearing_forgets_every_measure_within_the_window() {
        let cache = HealthCache::new(Duration::from_secs(60));
        let t0 = Instant::now();
        let gen = 0u64;
        cache.put("vault-keyed", gen, false, t0);
        cache.put("other", gen, true, t0);
        cache.clear();
        assert_eq!(cache.get("vault-keyed", gen, t0), None);
        assert_eq!(cache.get("other", gen, t0), None);
    }

    /// A slow probe of the SAME instance (finished after the PATH changed to `B`) stores under
    /// `A`'s OLD generation — with the SAME provider id, so an id-only cache would have let the
    /// late write overwrite B. The generation key + high-watermark drop it: B stays, the old
    /// write is never stored (HOST-TOOLCHAIN, review of 6e4c34720).
    #[test]
    fn a_slow_a_measured_after_b_does_not_shadow_b_for_the_same_instance() {
        let cache = HealthCache::new(Duration::from_secs(60));
        let t0 = Instant::now();
        let (gen_a, gen_b) = (0u64, 1u64);
        // The instance measured healthy under the current generation B.
        cache.put("p", gen_b, true, t0);
        // A slow probe of the SAME instance completes later, under the OLD generation A.
        cache.put("p", gen_a, false, t0);
        assert_eq!(cache.get("p", gen_b, t0), Some(true), "B intact");
        assert_eq!(
            cache.get("p", gen_a, t0),
            None,
            "the old write was not stored"
        );
    }

    /// Growth is truly bounded: a newer generation drops the older entries, and a straggler
    /// write under an older generation is dropped rather than re-added — 100 late generations
    /// do not grow the map.
    #[test]
    fn the_health_cache_is_bounded_across_generations() {
        let cache = HealthCache::new(Duration::from_secs(60));
        let t0 = Instant::now();
        // A newer generation drops the older one.
        cache.put("a", 0, true, t0);
        cache.put("a", 1, false, t0);
        assert_eq!(cache.get("a", 0, t0), None, "the old generation was pruned");
        assert_eq!(cache.get("a", 1, t0), Some(false));
        // 100 LATE writes under older generations are dropped, not stored.
        cache.put("p", 1000, true, t0);
        for g in 0..100u64 {
            cache.put("late", g, false, t0);
        }
        for g in 0..100u64 {
            assert_eq!(cache.get("late", g, t0), None, "a straggler was stored");
        }
        assert_eq!(cache.get("p", 1000, t0), Some(true));
    }

    #[test]
    fn the_estimate_is_none_without_a_price_and_grows_with_the_context() {
        let small = TaskSignature::utility(TaskClass::UtilityCompaction, 10_000, None);
        let big = TaskSignature::utility(TaskClass::UtilityCompaction, 100_000, None);
        let facts = good();
        assert!(
            facts.estimated_turn_cost_usd(&small).unwrap()
                < facts.estimated_turn_cost_usd(&big).unwrap()
        );
        let mut unpriced = good();
        unpriced.price = None;
        assert_eq!(unpriced.estimated_turn_cost_usd(&small), None);
    }

    /// Claude Code as the router sees it: windows from the live Anthropic catalog
    /// (B-R3). The capabilities are the real Claude Code provider's (nexus).
    mod claude_code_window {
        use super::*;
        use crate::chat::model_catalog::{live_snapshot_from_listing, ModelCatalogCache};
        #[allow(unused_imports)]
        use crate::neo4j::traits::*;
        use nexus_claude::providers::claude_code::ClaudeCodeConfig;

        fn caps(model: &str) -> Capabilities {
            ClaudeCodeConfig::default().capabilities(Some(model))
        }

        /// A Models API page: Opus 5.5 with a 1M window, Haiku 4.5 (dated
        /// snapshot) with 200k, one model listed without a window.
        fn live() -> crate::chat::model_catalog::CatalogSnapshot {
            live_snapshot_from_listing(serde_json::json!({
                "data": [
                    {"id": "claude-opus-5-5", "display_name": "Claude Opus 5.5",
                     "max_input_tokens": 1_000_000, "max_tokens": 128_000},
                    {"id": "claude-haiku-4-5-20251001", "display_name": "Claude Haiku 4.5",
                     "max_input_tokens": 200_000, "max_tokens": 64_000},
                    {"id": "claude-zeta-9-9", "display_name": "Claude Zeta 9.9"},
                ],
                "has_more": false,
                "last_id": "claude-zeta-9-9",
            }))
        }

        fn facts(
            provider: &str,
            catalog: &crate::chat::model_catalog::CatalogSnapshot,
        ) -> Vec<ModelFacts> {
            claude_code_facts(provider, catalog, caps, |_| None, Some(true), true)
        }

        /// A chat turn with tools and images that needs `need` tokens.
        fn turn(need: u64) -> TaskSignature {
            let mut signature = TaskSignature::from_chat_request(
                "refactor this",
                true,
                None,
                ContextHints::default(),
            );
            signature.context_need_tokens = need;
            signature
        }

        fn rejection(out: &Filtered, model: &str) -> Option<RejectReason> {
            out.rejected
                .iter()
                .find(|r| r.candidate.model == model)
                .map(|r| r.reason.clone())
        }

        #[test]
        fn a_live_window_makes_claude_code_eligible_for_a_task_that_fits() {
            let pool = facts(CLAUDE_CODE, &live());
            let opus = pool.iter().find(|f| f.model == "claude-opus-5-5").unwrap();
            assert_eq!(opus.context_window, Some(1_000_000));
            assert_eq!(opus.window_unknown, None);
            assert!(opus.supports_tools && opus.supports_images);
            assert_eq!(opus.price, None, "no nexus price: unknown, never zero");

            let out = apply(Slot::Automatic, &turn(300_000), &pool).unwrap();
            let eligible: Vec<_> = out.eligible.iter().map(|f| f.model.as_str()).collect();
            assert_eq!(eligible, vec!["claude-opus-5-5"], "{:?}", out.rejected);
            assert!(out.eligible.iter().all(|f| f.provider_id == CLAUDE_CODE));
            // Haiku 4.5 holds 200k: too small for this task, and says so with numbers.
            assert_eq!(
                rejection(&out, "claude-haiku-4-5"),
                Some(RejectReason::ContextTooSmall {
                    need: 300_000,
                    have: Some(200_000)
                })
            );
            // A smaller task fits both.
            let out = apply(Slot::Automatic, &turn(150_000), &pool).unwrap();
            let eligible: Vec<_> = out.eligible.iter().map(|f| f.model.as_str()).collect();
            assert!(
                eligible.contains(&"claude-opus-5-5") && eligible.contains(&"claude-haiku-4-5")
            );
        }

        #[test]
        fn a_model_the_live_catalog_gives_no_window_is_rejected_by_name() {
            let out = apply(Slot::Automatic, &turn(10_000), &facts(CLAUDE_CODE, &live())).unwrap();
            for model in ["claude-zeta-9-9", "claude-sonnet-4-6"] {
                assert_eq!(
                    rejection(&out, model),
                    Some(RejectReason::WindowUnknown {
                        need: 10_000,
                        why: UnknownWindow::NotInCatalog
                    }),
                    "{model}"
                );
            }
        }

        #[tokio::test]
        async fn an_offline_catalog_still_lets_claude_code_models_through() {
            // The static fallback carries 200K windows, so the cognitive router
            // does not reject every model as WindowUnknown(CatalogOffline).
            let offline = ModelCatalogCache::new(None).snapshot().await;
            assert!(!offline.live);
            let pool = facts(CLAUDE_CODE, &offline);
            assert!(!pool.is_empty(), "the models stay listed");
            let out = apply(Slot::Automatic, &turn(10_000), &pool).unwrap();
            assert!(
                !out.eligible.is_empty(),
                "offline models with curated 200K windows are eligible"
            );
            assert!(
                out.rejected.is_empty()
                    || out
                        .rejected
                        .iter()
                        .all(|r| !matches!(r.reason, RejectReason::WindowUnknown { .. })),
                "no WindowUnknown rejections"
            );
        }

        #[test]
        fn window_unknown_reason_serializes_correctly() {
            // Split from the offline test: the enum variants still work.
            let reason = RejectReason::WindowUnknown {
                need: 10_000,
                why: UnknownWindow::CatalogOffline,
            };
            assert_eq!(reason.code(), "window_unknown");
            assert_eq!(
                UnknownWindow::CatalogOffline.to_string(),
                "window unknown: catalog offline"
            );
            assert_eq!(
                serde_json::to_value(&reason).unwrap(),
                serde_json::json!({"reason": "window_unknown", "need": 10_000, "why": "catalog_offline"})
            );
        }

        #[test]
        fn a_remote_claude_code_stays_out_and_consent_still_rules() {
            let out = apply(
                Slot::Automatic,
                &turn(10_000),
                &facts("claude-code@box", &live()),
            )
            .unwrap();
            assert!(out.eligible.is_empty());
            assert!(out
                .rejected
                .iter()
                .all(|r| r.reason == RejectReason::Remote));

            let refused =
                claude_code_facts(CLAUDE_CODE, &live(), caps, |_| None, Some(true), false);
            let out = apply(Slot::Automatic, &turn(10_000), &refused).unwrap();
            assert!(out.eligible.is_empty());
            assert!(out
                .rejected
                .iter()
                .all(|r| r.reason == RejectReason::NotAllowed));

            let down = claude_code_facts(CLAUDE_CODE, &live(), caps, |_| None, Some(false), true);
            let out = apply(Slot::Automatic, &turn(10_000), &down).unwrap();
            assert!(out
                .rejected
                .iter()
                .all(|r| r.reason == RejectReason::Unhealthy));
        }

        #[test]
        fn an_explicit_claude_code_choice_is_untouched_and_a_nexus_price_is_kept() {
            let offline_like = facts(CLAUDE_CODE, &live());
            assert_eq!(apply(Slot::Explicit, &turn(10_000), &offline_like), None);
            let price = ModelPrice {
                input_per_mtok: 4.0,
                output_per_mtok: 20.0,
                cache_read_per_mtok: None,
                cache_write_per_mtok: None,
            };
            let priced = claude_code_facts(
                CLAUDE_CODE,
                &live(),
                caps,
                |m| (m == "claude-opus-5-5").then_some(price),
                Some(true),
                true,
            );
            let opus = priced
                .iter()
                .find(|f| f.model == "claude-opus-5-5")
                .unwrap();
            assert_eq!(opus.price, Some(price));
        }
    }

    // ── Per-model quota holds ───────────────────────────────────────────

    fn quota_registry() -> (Arc<ManualClock>, QuotaRegistry) {
        let clock = Arc::new(ManualClock::at("2026-10-21T10:00:00Z"));
        (Arc::clone(&clock), QuotaRegistry::new().with_clock(clock))
    }

    /// A Claude Code pair that meets every non-quota constraint.
    fn claude_facts(model: &str) -> ModelFacts {
        let mut facts = good();
        facts.provider_id = CLAUDE_CODE.into();
        facts.model = model.into();
        facts
    }

    /// Builds the pool, applies the quota registry, then the filter, for a tooled chat turn.
    fn run(pool: &[ModelFacts], registry: &QuotaRegistry) -> Filtered {
        let mut pool = pool.to_vec();
        apply_quota(&mut pool, registry);
        apply(Slot::Automatic, &tooled(), &pool).unwrap()
    }

    #[test]
    fn a_model_hold_removes_only_that_model_from_the_pool() {
        let (_clock, registry) = quota_registry();
        registry.mark_model_rate_limited(
            CLAUDE_CODE,
            "claude-fable-5-1",
            Some(registry.now_ms() + 3_600_000),
            None,
        );
        let pool = vec![
            claude_facts("claude-fable-5-1"),
            claude_facts("claude-sonnet-4-5"),
        ];
        let out = run(&pool, &registry);
        let eligible: Vec<_> = out.eligible.iter().map(|f| f.model.as_str()).collect();
        assert_eq!(eligible, vec!["claude-sonnet-4-5"], "{:?}", out.rejected);
        let rejected: Vec<_> = out
            .rejected
            .iter()
            .map(|r| r.candidate.model.as_str())
            .collect();
        assert_eq!(rejected, vec!["claude-fable-5-1"]);
    }

    #[test]
    fn an_instance_exhaustion_still_removes_every_model() {
        let (_clock, registry) = quota_registry();
        registry.mark_out_of_credit(CLAUDE_CODE);
        let pool = vec![
            claude_facts("claude-fable-5-1"),
            claude_facts("claude-sonnet-4-5"),
        ];
        let out = run(&pool, &registry);
        assert!(out.eligible.is_empty(), "{:?}", out.eligible);
        assert!(out
            .rejected
            .iter()
            .all(|r| r.reason.code() == "quota_exhausted"));
    }

    #[test]
    fn an_expired_model_hold_filters_nothing() {
        let (clock, registry) = quota_registry();
        registry.mark_model_rate_limited(CLAUDE_CODE, "claude-fable-5-1", None, Some(90_000));
        clock.advance(Duration::from_millis(90_001));
        let pool = vec![
            claude_facts("claude-fable-5-1"),
            claude_facts("claude-sonnet-4-5"),
        ];
        let out = run(&pool, &registry);
        assert!(out.rejected.is_empty(), "{:?}", out.rejected);
        assert_eq!(out.eligible.len(), 2);
    }

    #[test]
    fn a_model_scoped_rejection_names_the_model() {
        let (_clock, registry) = quota_registry();
        let until = registry.now_ms() + 3_600_000;
        registry.mark_model_rate_limited(CLAUDE_CODE, "claude-fable-5-1", Some(until), None);
        let out = run(&[claude_facts("claude-fable-5-1")], &registry);
        let rejected = out.rejected.into_iter().next().expect("rejected");
        assert_eq!(
            rejected.reason,
            RejectReason::QuotaExhaustedModel {
                resets_at_ms: until,
                model: "claude-fable-5-1".into()
            }
        );
        assert_eq!(rejected.reason.code(), "quota_exhausted_model");
    }

    #[test]
    fn an_instance_exhaustion_outranks_a_model_hold() {
        let (_clock, registry) = quota_registry();
        // The account is out later than the model hold: the model must not slip back earlier.
        let account_until = registry.now_ms() + 7_200_000;
        registry.mark_rate_limited(CLAUDE_CODE, Some(account_until), None);
        registry.mark_model_rate_limited(
            CLAUDE_CODE,
            "claude-fable-5-1",
            Some(registry.now_ms() + 3_600_000),
            None,
        );
        let out = run(&[claude_facts("claude-fable-5-1")], &registry);
        let rejected = out.rejected.into_iter().next().expect("rejected");
        assert_eq!(
            rejected.reason,
            RejectReason::QuotaExhausted {
                resets_at_ms: account_until,
                window: None
            }
        );
    }
}
