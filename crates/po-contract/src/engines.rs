//! What a conversation can run on, and how: the engines, their models, how hard they think, and what they may do.

use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// `GET /api/chat/providers`, for a project or for none.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Engines {
    /// The one of a conversation that names none. None: it must name one.
    #[serde(default)]
    pub default_provider: Option<String>,
    pub providers: Vec<Engine>,
    #[serde(default)]
    pub routing: Option<RoutingRule>,
}

/// How much is left to PO where nobody chose: `primary`, `executors_only`, `full`; `shadow`, `advisory`, `auto`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct RoutingRule {
    pub mode: String,
    pub stage: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Engine {
    pub id: String,
    /// `claude_code`, `claude_code_remote`, `anthropic`, `openai_compatible`, `codex`, `acp`.
    pub kind: String,
    pub label: String,
    /// What is said can go there. The project, or whoever opens a conversation outside of any, has to say so.
    #[serde(default)]
    pub allowed_for_project: Option<bool>,
    /// Where its key is, and never the key: `vault:…`, `env:…`, `none`.
    #[serde(default)]
    pub credential: String,
    /// `https://api.example.com`: where what is said goes. A project says yes to this, and not to its name.
    #[serde(default)]
    pub endpoint_origin: Option<String>,
    pub health: Health,
    #[serde(default)]
    pub models: Vec<Model>,
    #[serde(default)]
    pub capabilities: Option<Capabilities>,
    #[serde(default)]
    pub remote: Option<Remote>,
    /// `reported`, `priced`, `free`, `subscription`, `unknown`: where the price of what it does comes from.
    #[serde(default)]
    pub cost_source: Option<String>,
}

/// Why an engine did not do what it was asked: the body of a refusal, and what a turn that failed says of itself.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(default)]
pub struct Fault {
    /// `auth_required`, `credentials_locked`, `rate_limited`… It never changes.
    pub code: String,
    /// In the words of the server. No key, no path and no address is in it.
    #[serde(alias = "error")]
    pub message: String,
    pub provider_id: Option<String>,
    /// The program that is missing.
    pub program: Option<String>,
    /// What somebody has to type somewhere else, or where its key is read.
    #[serde(alias = "login_hint")]
    pub action: Option<String>,
    pub retryable: Option<bool>,
    pub retry_after_ms: Option<u64>,
    pub detail: Option<String>,
    pub capability: Option<String>,
    pub model: Option<String>,
    pub needed: Option<u64>,
    pub available: Option<u64>,
    /// PO could not choose, for the safe is locked. These need no key: the best first.
    pub fallbacks: Option<Vec<Instead>>,
    /// Who did not say yes: `project`, `no_project`. None: nobody can, for the address itself is refused.
    pub consent_scope: Option<String>,
    /// Those that could answer, when none was chosen.
    pub candidates: Option<Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Deserialize)]
pub struct Instead {
    pub provider_id: String,
    pub model: String,
}

/// What is said in a project may go there: `PUT /api/projects/{slug}/llm-consent`, or `/api/chat/llm-consents` for what is
/// outside of any.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Consented<'a> {
    pub provider_id: &'a str,
    pub origin: &'a str,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Deserialize)]
pub struct Health {
    /// `ok`, `auth_required`, `unreachable`, `cli_not_found`, `unknown`.
    pub state: String,
    #[serde(default)]
    pub code: Option<String>,
    /// What somebody has to type somewhere else.
    #[serde(default)]
    pub action: Option<String>,
    #[serde(default)]
    pub reason: Option<String>,
}

/// The machine that it runs on, when it is another one.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Remote {
    /// Its tools may run there without asking.
    #[serde(default)]
    pub allow_trust: bool,
}

/// What it can do. What is not said is not known.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Capabilities {
    pub images: Option<bool>,
    pub set_model_live: Option<bool>,
    /// It takes up a conversation whose program is gone.
    pub resume: Option<bool>,
    /// The tools of a turn can be stopped without it.
    pub tool_cancel: Option<bool>,
    pub tools: Option<bool>,
    /// Who says whether it reads pictures: `catalog`, `reported`, `configured`, `probed`, or `adapter` when nobody asked it.
    pub images_source: Option<String>,
    /// It says when what it remembers gets too long.
    pub compaction_signal: Option<bool>,
    /// `{"value": 200000}`. None: nobody measured it.
    pub context_window: Option<Window>,
    /// The tools of PO can be lent to it, for one conversation.
    pub per_session_mcp: Option<bool>,
    /// `in_protocol`: what PO plugs around its calls runs there.
    pub hooks: Option<String>,
    /// The same, point by point.
    pub hook_points: Option<std::collections::BTreeMap<String, bool>>,
    /// It asks before it calls. Without it, its mode is all that holds it.
    pub interactive_permissions: Option<bool>,
    /// For how long a call can be allowed there: `session`, `always`. None of them: it reads no rule.
    pub permission_scopes: Option<Vec<String>>,
}

/// The engine that a conversation began on. None is said of Claude Code.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct Ran {
    pub id: String,
    pub kind: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Window {
    pub value: Option<u64>,
}

/// What the next turn can carry, once it is known where it can go.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Effective {
    pub images: Option<Verdict>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Verdict {
    pub value: bool,
    /// `session`, `routing_pool`.
    pub source: Option<String>,
    /// `pool_lacks_it`, `pool_unbuilt`, `pool_unavailable`.
    pub cause: Option<String>,
}

/// What a conversation runs on, as `GET /api/chat/sessions/{id}` says it. A list does not.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Runs {
    /// `primary`, `mixed`, `full`. None: nobody chose it for this one.
    pub routing_mode: Option<String>,
    /// Those that PO chooses among.
    pub routing_pool: Option<Vec<Pick>>,
    /// Who chose: `request`, `auto`, `project_rule`…
    pub routed_by: Option<String>,
    /// Why, when it is PO. The contract of the chat has it; the server does not say it yet.
    pub route_reason: Option<String>,
    /// How hard its model was asked to think, and how hard it does.
    pub effort: Option<String>,
    pub effort_applied: Option<String>,
    pub capabilities: Option<Capabilities>,
    pub effective_capabilities: Option<Effective>,
}

/// A model, as its engine lists it: `GET /api/chat/providers/{id}/models` too.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Model {
    pub id: String,
    #[serde(default)]
    pub label: Option<String>,
    /// `fast`, `default`, `deep`: another name for it.
    #[serde(default)]
    pub alias: Option<String>,
    /// None: it does not say. Empty: it has no such setting.
    #[serde(default)]
    pub supported_efforts: Option<Vec<String>>,
    #[serde(default)]
    pub default_effort: Option<String>,
    #[serde(default)]
    pub capabilities: Option<Capabilities>,
}

/// One of those of Claude: `GET /api/chat/models`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClaudeModel {
    pub id: String,
    pub family: String,
    #[serde(default)]
    pub version: String,
    /// `current`, `legacy`.
    #[serde(default)]
    pub tier: String,
    pub short_label: String,
    #[serde(default)]
    pub full_label: String,
    #[serde(default)]
    pub supported_efforts: Option<Vec<String>>,
    #[serde(default)]
    pub default_effort: Option<String>,
}

/// What a tool may do where nobody chose: `GET /api/chat/config/permissions`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct PermissionRule {
    pub mode: String,
    /// `auto`: PO chooses, for a conversation that names nothing.
    #[serde(default)]
    pub default_model: String,
}

/// An engine, and one of its models or another name of it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Pick {
    pub provider: String,
    pub model: String,
}

/// `PUT /api/chat/sessions/{id}/routing`: left to PO, or among those that are named. One alone is imposed.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Route<'a> {
    pub auto: bool,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    pub routing_pool: &'a [Pick],
}

/// `PUT /api/chat/sessions/{id}/effort`. None: what its model does by itself.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Think<'a> {
    pub effort: Option<&'a str>,
}

/// `POST /api/chat/sessions/{id}/switch-provider`: the conversation goes on there, with this message.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Move<'a> {
    pub provider: &'a str,
    pub model: &'a str,
    pub message: &'a str,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    pub attachments: &'a [Uuid],
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    pub refs: &'a [crate::conversations::Point],
}

/// What is left of the account of an engine: `GET /api/chat/providers/{id}/quota`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct QuotaRead {
    #[serde(default)]
    pub now_ms: i64,
    #[serde(default)]
    pub quota: Option<Quota>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Quota {
    #[serde(default)]
    pub observed_at_ms: i64,
    /// All of the account waits.
    #[serde(default)]
    pub exhausted: Option<Held>,
    /// Some of its models wait.
    #[serde(default)]
    pub model_holds: Vec<Held>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Held {
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub resets_at_ms: i64,
    #[serde(default)]
    pub reset_known: bool,
    #[serde(default)]
    pub window: Option<String>,
}

/// What every conversation may do without asking, or never: `GET` and `PATCH /api/chat/config`, of which this is a part.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ToolRules {
    pub mode: String,
    /// In the words of Claude Code: `Bash(git *)`. The other engines read none of it.
    #[serde(default)]
    pub allowed_tools: Vec<String>,
    #[serde(default)]
    pub disallowed_tools: Vec<String>,
}

/// The calls that this person allowed for good: `GET /api/chat/permission-rules`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct LastingRules {
    /// This server keeps some.
    pub enabled: bool,
    #[serde(default)]
    pub rules: Vec<Lasting>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Lasting {
    pub id: uuid::Uuid,
    /// The call, as it was shown when it was allowed.
    pub rule: String,
    #[serde(default)]
    pub project: String,
    /// The folder where it holds.
    #[serde(default)]
    pub root: String,
    /// `claude_code`, `native`.
    #[serde(default)]
    pub engine: String,
    /// False: it was changed by hand, or it does more than read now. It allows nothing.
    #[serde(default)]
    pub holds: bool,
    #[serde(default)]
    pub sandbox_disabled: bool,
}
