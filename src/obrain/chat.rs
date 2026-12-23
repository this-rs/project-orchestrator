//! `ChatStore` on obrain — the chat sessions, their events, the anchors, the
//! episodes, the provider settings and the conversation segments.
//!
//! A chat session is one node labelled `ChatSession`, whose properties carry
//! the names and the lossy conventions of the Neo4j adapter (`src/neo4j/chat.rs`,
//! the reference): `""` for an absent optional string, `0.0` for an absent
//! `total_cost_usd`, `shell_moved` written `false` at creation, and so on. The
//! extra scalar properties the session node carries beside `ChatSessionNode`
//! (`shell_moved`, `children_cost_usd`, `resume_fingerprint`, `anchor_seq`) are
//! held in the index entry and served by their own methods, exactly like the
//! node does.
//!
//! # Edges
//!
//! - `(:ChatSession)-[:SPAWNED_BY {type, run_id, task_id, created_at}]->(:ChatSession)`
//!   — the lineage edge. `create_chat_session` writes a bare edge (only
//!   `created_at`) when the `spawned_by` JSON names a parent, `backfill_spawned_by_edges` for a
//!   parent that came later; `create_spawned_by_relation` fills the run metadata on it (or creates it).
//!   The tree / root / children reads use the `spawned_by` JSON (the canonical
//!   source, as the mock and the Neo4j fallback agree); the edge is kept for
//!   `get_run_sessions` and for the rows of `get_session_link_rows`.
//! - What links a session to a task, a plan or a run: `conversations.rs`; to what it is about:
//!   `discussions.rs`.
//!
//! Edges NOT written, each a named divergence:
//!
//! - `(:ChatSession)-[:HAS_EVENT]->(:ChatEvent)`: an event is a bare node that
//!   carries its `session_id`, which is what every event read goes through;
//! - `(:SessionEpisode)-[:EPISODE_OF]->(:ChatSession)`: the episode carries its
//!   `session_id`, and is deleted with its session;
//! - `(:ConversationSegment)-[:PRECEDES]->(:ConversationSegment)`: no read of
//!   the contract follows it;
//! - `HAS_CHAT_SESSION` (project → session): the sessions of a project are those that carry its slug.
//!
//! # Creations
//!
//! Every node a write CREATES carries the draft marker `_brouillon` first and
//! loses it last (the commit point); opening deletes a draft, and a node with
//! neither property nor edge. A creation interrupted half-way is therefore never
//! read back with default values in place of what was not written.
//!
//! # Differences, all on the strict side or named
//!
//! - a session whose `id` is already taken is refused (Neo4j would create a
//!   second node with the same id);
//! - a write that UPDATES several properties of an existing node is not atomic
//!   (obrain has no multi-write transaction; Neo4j does it in one statement).
//!   The intermediate states an interruption can leave, each named:
//!   - an anchor operation writes `anchor_seq` FIRST, then the anchor, then its
//!     journal entry: an interruption leaves a gap in the numbering (the version
//!     moved, nothing changed), or an anchor changed without its journal entry —
//!     never two journal entries with the same `seq`. An existing anchor is
//!     rewritten property by property: an interruption can leave some properties
//!     new and others old (each one valid);
//!   - `update_chat_session_provider` clears `resume_token`, `capabilities` and
//!     `cli_session_id` FIRST: an interruption can leave the old provider with
//!     no resume handle (the next turn starts fresh), or the new `provider_id`
//!     beside the old `model` / `routed_by` / `engine` — never a resume handle of
//!     one provider family under another provider. `restore_chat_session_provider`
//!     writes the resume handles LAST, for the same reason;
//!   - the other session updates write their properties one by one; each is valid
//!     alone;
//! - `delete_chat_session` also deletes the session's `ChatEvent`s (Neo4j leaves
//!   them orphaned: its `DETACH DELETE` takes the session and its episode only).
//!   The marker `_suppression` goes on the session first: a deletion cut after it
//!   is finished at open, with what the session held;
//! - `revert_inferred_anchors` takes each anchor, then its journal entry: a revert cut between the two
//!   leaves an entry of an anchor that is no longer there, which the next revert takes;
//! - `create_spawned_by_relation` for a child whose `SPAWNED_BY` edge points to
//!   ANOTHER parent is refused (Neo4j's `MERGE` would add a second lineage edge;
//!   the index holds one parent per session);
//! - a segment or boundary node that cannot be read at open is quarantined, and
//!   `get_segments` / `get_boundaries` of its conversation refuse until a `put`
//!   replaces the set (Neo4j fails the read the same way);
//! - `get_chat_events` with a negative `limit` returns nothing (Neo4j errs);
//! - `search_episodes_by_embedding` compares every episode of the project; Neo4j takes the nearest of
//!   the whole base, then drops those of the other projects: it may find fewer than there are. The vector
//!   of an episode is one property ([`BLOC_EPISODE`], see `vecteur.rs`), and no read of an episode gives
//!   it, as on Neo4j.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use obrain_common::types::{EdgeId, NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

mod effort;

use super::code::plus_proches;
use super::task::{ecritures, supprimer_a_l_ouverture, SUPPRESSION};
use super::vecteur::{Embedding, VecteurStocke};
use super::{conversations, Ecriture, ObrainGraphStore, RapportOuverture};
use crate::chat::anchor::{
    self, Anchor, AnchorActor, AnchorError, AnchorEvent, AnchorEventKind, AnchorOp, AnchorPage,
    AnchorRole, AnchorSet, AnchorSetChange, AnchorState, AnchorTargetType, BackfillReport,
};
use crate::chat::effort::{EffortStallRow, TurnEffort};
use crate::chat::provider::cognitive::segment::{Boundary, Segment};
use crate::chat::provider::policy::SessionAccess;
use crate::chat::types::SpawnedBy;
use crate::episodes::models::Episode;
use crate::neo4j::models::{
    ChatEventRecord, ChatSessionNode, CoChanger, DiscussedEntity, ExecutionPlace,
    ExecutionPlaceEvent, ExecutionPlaceEventKind, LinkedSessionInfo, PlansTaskGraph, ProjectNode,
    ProjectWorkspaceRow, SessionInfo, SessionLinkRow, SessionTreeNode, SessionWithLinks,
};
use crate::neo4j::traits::{AnalyticsStore, ChatStore};

const SESSION: &str = "ChatSession";
const EVENEMENT: &str = "ChatEvent";
const REGLAGE: &str = "LlmSetting";
const EPISODE: &str = "SessionEpisode";
/// The vector of an episode.
const BLOC_EPISODE: &str = "_po_episode_embedding_v1";
const ANCRE: &str = "Anchor";
const EVENEMENT_ANCRE: &str = "AnchorEvent";
const LIEU: &str = "ExecutionPlaceEvent";
const SEGMENT: &str = "ConversationSegment";
const FRONTIERE: &str = "ConversationBoundary";
const RACINE_AGENT: &str = "AgentIdentityRoot";
const BROUILLON: &str = "_brouillon";
const ARETE_SPAWNED: &str = "SPAWNED_BY";

fn non_signe(v: i64) -> u64 {
    u64::try_from(v).unwrap_or(u64::MAX)
}

fn opt_non_vide(s: Option<String>) -> Option<String> {
    s.filter(|v| !v.is_empty())
}

/// A property lookup over one hydration of a node.
fn lecteur(db: &ObrainDB, noeud: NodeId) -> Result<impl Fn(&str) -> Option<Value> + '_> {
    let n = db
        .get_node(noeud)
        .ok_or_else(|| anyhow!("nœud indexé {noeud:?} mais absent de la base"))?;
    Ok(move |cle: &str| {
        n.get_property(cle)
            .filter(|v| !matches!(v, Value::Null))
            .cloned()
    })
}

// ============================================================================
// ChatSessionNode <-> properties
// ============================================================================

/// The properties a creation writes, in the order it writes them. Mirrors the
/// `CREATE` of `Neo4jClient::create_chat_session` (plus `shell_moved: false`).
fn proprietes_session(session: &ChatSessionNode) -> Vec<(&'static str, Value)> {
    vec![
        ("id", Value::from(session.id.to_string())),
        (
            "cli_session_id",
            Value::from(session.cli_session_id.clone().unwrap_or_default()),
        ),
        (
            "project_slug",
            Value::from(session.project_slug.clone().unwrap_or_default()),
        ),
        (
            "workspace_slug",
            Value::from(session.workspace_slug.clone().unwrap_or_default()),
        ),
        ("cwd", Value::from(session.cwd.clone())),
        (
            "title",
            Value::from(session.title.clone().unwrap_or_default()),
        ),
        ("model", Value::from(session.model.clone())),
        ("created_at", Value::from(session.created_at.to_rfc3339())),
        ("updated_at", Value::from(session.updated_at.to_rfc3339())),
        ("message_count", Value::from(session.message_count)),
        (
            "total_cost_usd",
            Value::from(session.total_cost_usd.unwrap_or(0.0)),
        ),
        (
            "conversation_id",
            Value::from(session.conversation_id.clone().unwrap_or_default()),
        ),
        (
            "preview",
            Value::from(session.preview.clone().unwrap_or_default()),
        ),
        (
            "permission_mode",
            Value::from(session.permission_mode.clone().unwrap_or_default()),
        ),
        (
            "add_dirs",
            Value::from(
                serde_json::to_string(&session.add_dirs.clone().unwrap_or_default())
                    .unwrap_or_else(|_| "[]".to_string()),
            ),
        ),
        (
            "spawned_by",
            Value::from(session.spawned_by.clone().unwrap_or_default()),
        ),
        (
            "provider_id",
            Value::from(session.provider_id.clone().unwrap_or_default()),
        ),
        (
            "routed_by",
            Value::from(session.routed_by.clone().unwrap_or_default()),
        ),
        (
            "routing_mode",
            Value::from(session.routing_mode.clone().unwrap_or_default()),
        ),
        (
            "routing_pool",
            Value::from(session.routing_pool.clone().unwrap_or_default()),
        ),
        (
            "effort",
            Value::from(session.effort.clone().unwrap_or_default()),
        ),
        (
            "capabilities",
            Value::from(session.capabilities.clone().unwrap_or_default()),
        ),
        (
            "engine",
            Value::from(session.engine.clone().unwrap_or_default()),
        ),
        (
            "resume_token",
            Value::from(session.resume_token.clone().unwrap_or_default()),
        ),
        (
            "execution_place",
            Value::from(session.execution_place.as_str()),
        ),
        ("project_inferred", Value::from(session.project_inferred)),
        ("access", Value::from(session.access.as_str())),
        (
            "owner",
            Value::from(session.owner.clone().unwrap_or_default()),
        ),
        ("file_scope_lifted", Value::from(session.file_scope_lifted)),
        (
            "mirror_of",
            Value::from(session.mirror_of.clone().unwrap_or_default()),
        ),
        ("shell_moved", Value::from(false)),
    ]
}

/// The counterpart of `Neo4jClient::parse_chat_session_node`.
fn lire_session(get: &dyn Fn(&str) -> Option<Value>) -> Result<ChatSessionNode> {
    let chaine = |cle: &str| get(cle).and_then(|v| v.as_str().map(str::to_string));
    let non_vide = |cle: &str| chaine(cle).filter(|s| !s.is_empty());
    let id: Uuid = chaine("id")
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| anyhow!("nœud ChatSession sans propriété `id` lisible"))?;
    let cwd = chaine("cwd").ok_or_else(|| anyhow!("session {id} sans `cwd`"))?;
    let model = chaine("model").ok_or_else(|| anyhow!("session {id} sans `model`"))?;
    let add_dirs_json = chaine("add_dirs").unwrap_or_default();
    let add_dirs: Option<Vec<String>> = if add_dirs_json.is_empty() {
        None
    } else {
        serde_json::from_str(&add_dirs_json)
            .ok()
            .and_then(|v: Vec<String>| if v.is_empty() { None } else { Some(v) })
    };
    let total_cost_usd = get("total_cost_usd")
        .and_then(|v| v.as_float64())
        .unwrap_or(0.0);
    Ok(ChatSessionNode {
        id,
        cli_session_id: non_vide("cli_session_id"),
        project_slug: non_vide("project_slug"),
        workspace_slug: non_vide("workspace_slug"),
        cwd,
        title: non_vide("title"),
        model,
        created_at: super::date_propriete(get, "created_at")?.unwrap_or_else(Utc::now),
        updated_at: super::date_propriete(get, "updated_at")?.unwrap_or_else(Utc::now),
        message_count: get("message_count").and_then(|v| v.as_int64()).unwrap_or(0),
        total_cost_usd: if total_cost_usd == 0.0 {
            None
        } else {
            Some(total_cost_usd)
        },
        conversation_id: non_vide("conversation_id"),
        preview: non_vide("preview"),
        permission_mode: non_vide("permission_mode"),
        add_dirs,
        spawned_by: non_vide("spawned_by"),
        provider_id: non_vide("provider_id"),
        routed_by: non_vide("routed_by"),
        routing_mode: non_vide("routing_mode"),
        routing_pool: non_vide("routing_pool"),
        effort: non_vide("effort"),
        effort_applied: non_vide("effort_applied"),
        capabilities: non_vide("capabilities"),
        engine: non_vide("engine"),
        resume_token: non_vide("resume_token"),
        execution_place: ExecutionPlace::parse_stored(
            &chaine("execution_place").unwrap_or_default(),
        ),
        project_inferred: get("project_inferred")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        access: SessionAccess::parse_stored(&chaine("access").unwrap_or_default()),
        owner: non_vide("owner"),
        file_scope_lifted: get("file_scope_lifted")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        mirror_of: non_vide("mirror_of"),
    })
}

// ============================================================================
// Events <-> properties
// ============================================================================

fn proprietes_evenement(session_id: Uuid, ev: &ChatEventRecord) -> Vec<(&'static str, Value)> {
    vec![
        ("id", Value::from(ev.id.to_string())),
        ("session_id", Value::from(session_id.to_string())),
        ("seq", Value::from(ev.seq)),
        ("event_type", Value::from(ev.event_type.clone())),
        ("data", Value::from(ev.data.clone())),
        ("created_at", Value::from(ev.created_at.to_rfc3339())),
    ]
}

fn lire_evenement(get: &dyn Fn(&str) -> Option<Value>) -> Result<ChatEventRecord> {
    let chaine = |cle: &str| get(cle).and_then(|v| v.as_str().map(str::to_string));
    Ok(ChatEventRecord {
        id: chaine("id")
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| anyhow!("événement sans `id` lisible"))?,
        session_id: chaine("session_id")
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| anyhow!("événement sans `session_id` lisible"))?,
        // Required, as `parse_chat_event_node` requires them: a default `seq` or
        // an empty `event_type` would replay an event nobody wrote.
        seq: get("seq")
            .and_then(|v| v.as_int64())
            .ok_or_else(|| anyhow!("événement sans `seq`"))?,
        event_type: chaine("event_type").ok_or_else(|| anyhow!("événement sans `event_type`"))?,
        data: chaine("data").ok_or_else(|| anyhow!("événement sans `data`"))?,
        created_at: super::date_propriete(get, "created_at")?.unwrap_or_else(Utc::now),
    })
}

// ============================================================================
// Anchors <-> properties
// ============================================================================

fn proprietes_ancre(a: &Anchor) -> Vec<(&'static str, Value)> {
    vec![
        ("id", Value::from(a.id.to_string())),
        ("session_id", Value::from(a.session_id.to_string())),
        ("target_type", Value::from(a.target_type.as_str())),
        ("target_id", Value::from(a.target_id.clone())),
        (
            "roles",
            Value::List(
                a.roles
                    .iter()
                    .map(|r| Value::from(r.as_str()))
                    .collect::<Vec<_>>()
                    .into(),
            ),
        ),
        ("state", Value::from(a.state.as_str())),
        ("by", Value::from(a.by.as_str())),
        ("inferred", Value::from(a.inferred)),
        ("confidence", Value::from(a.confidence)),
        (
            "snapshot_name",
            Value::from(a.snapshot_name.clone().unwrap_or_default()),
        ),
        (
            "snapshot_path",
            Value::from(a.snapshot_path.clone().unwrap_or_default()),
        ),
        (
            "snapshot_type",
            Value::from(a.snapshot_type.clone().unwrap_or_default()),
        ),
        ("rev", Value::from(a.rev.clone().unwrap_or_default())),
        ("version", Value::from(a.version as i64)),
        ("created_at", Value::from(anchor::format_ts(a.created_at))),
        ("updated_at", Value::from(anchor::format_ts(a.updated_at))),
    ]
}

fn lire_ancre(get: &dyn Fn(&str) -> Option<Value>) -> Result<Anchor> {
    use crate::chat::anchor::*;
    let chaine = |cle: &str| get(cle).and_then(|v| v.as_str().map(str::to_string));
    let requis = |cle: &str| chaine(cle).ok_or_else(|| anyhow!("ancre sans `{cle}`"));
    let bad = |q: &str| anyhow!("ancre corrompue : {q}");
    let roles: Vec<String> = get("roles")
        .and_then(|v| {
            v.as_list().map(|l| {
                l.iter()
                    .filter_map(|e| e.as_str().map(str::to_string))
                    .collect()
            })
        })
        .unwrap_or_default();
    Ok(Anchor {
        id: requis("id")?.parse()?,
        session_id: requis("session_id")?.parse()?,
        target_type: AnchorTargetType::parse(&requis("target_type")?)
            .ok_or_else(|| bad("target_type"))?,
        target_id: requis("target_id")?,
        roles: roles
            .iter()
            .map(|r| AnchorRole::parse(r).ok_or_else(|| bad("role")))
            .collect::<Result<_>>()?,
        state: AnchorState::parse(&requis("state")?).ok_or_else(|| bad("state"))?,
        by: AnchorActor::parse(&requis("by")?).ok_or_else(|| bad("by"))?,
        inferred: get("inferred").and_then(|v| v.as_bool()).unwrap_or(false),
        confidence: get("confidence")
            .and_then(|v| v.as_float64())
            .unwrap_or(1.0),
        snapshot_name: opt_non_vide(chaine("snapshot_name")),
        snapshot_path: opt_non_vide(chaine("snapshot_path")),
        snapshot_type: opt_non_vide(chaine("snapshot_type")),
        rev: opt_non_vide(chaine("rev")),
        version: non_signe(get("version").and_then(|v| v.as_int64()).unwrap_or(1)).max(1),
        created_at: parse_ts(&requis("created_at")?)?,
        updated_at: parse_ts(&requis("updated_at")?)?,
    })
}

fn parse_ts(s: &str) -> Result<DateTime<Utc>> {
    Ok(DateTime::parse_from_rfc3339(s)?.with_timezone(&Utc))
}

fn proprietes_evenement_ancre(ev: &AnchorEvent) -> Vec<(&'static str, Value)> {
    let json =
        |v: &Option<serde_json::Value>| v.as_ref().map(|v| v.to_string()).unwrap_or_default();
    vec![
        ("id", Value::from(ev.id.to_string())),
        ("session_id", Value::from(ev.session_id.to_string())),
        ("anchor_id", Value::from(ev.anchor_id.to_string())),
        ("seq", Value::from(ev.seq as i64)),
        ("kind", Value::from(ev.kind.as_str())),
        ("by", Value::from(ev.by.as_str())),
        ("actor", Value::from(ev.actor.clone())),
        ("at", Value::from(anchor::format_ts(ev.at))),
        ("before", Value::from(json(&ev.before))),
        ("after", Value::from(json(&ev.after))),
    ]
}

fn lire_evenement_ancre(get: &dyn Fn(&str) -> Option<Value>) -> Result<AnchorEvent> {
    let chaine = |cle: &str| get(cle).and_then(|v| v.as_str().map(str::to_string));
    let requis = |cle: &str| chaine(cle).ok_or_else(|| anyhow!("journal d'ancre sans `{cle}`"));
    let bad = |q: &str| anyhow!("journal d'ancre corrompu : {q}");
    let json = |cle: &str| opt_non_vide(chaine(cle)).and_then(|j| serde_json::from_str(&j).ok());
    Ok(AnchorEvent {
        id: requis("id")?.parse()?,
        seq: non_signe(get("seq").and_then(|v| v.as_int64()).unwrap_or(0)),
        session_id: requis("session_id")?.parse()?,
        anchor_id: requis("anchor_id")?.parse()?,
        kind: AnchorEventKind::parse(&requis("kind")?).ok_or_else(|| bad("kind"))?,
        by: AnchorActor::parse(&requis("by")?).ok_or_else(|| bad("by"))?,
        actor: requis("actor")?,
        at: parse_ts(&requis("at")?)?,
        before: json("before"),
        after: json("after"),
    })
}

// ============================================================================
// Execution-place events <-> properties
// ============================================================================

fn proprietes_lieu(e: &ExecutionPlaceEvent) -> Vec<(&'static str, Value)> {
    vec![
        ("id", Value::from(e.id.to_string())),
        ("placement_id", Value::from(e.placement_id.to_string())),
        ("kind", Value::from(e.kind.as_str())),
        ("task_id", Value::from(e.task_id.to_string())),
        ("plan_id", Value::from(e.plan_id.to_string())),
        ("requested_by", Value::from(e.requested_by.clone())),
        ("owner", Value::from(e.owner.clone())),
        ("actor", Value::from(e.actor.clone().unwrap_or_default())),
        (
            "session_id",
            Value::from(e.session_id.map(|s| s.to_string()).unwrap_or_default()),
        ),
        ("path", Value::from(e.path.clone())),
        ("repository", Value::from(e.repository.clone())),
        ("base_ref", Value::from(e.base_ref.clone())),
        ("base_sha", Value::from(e.base_sha.clone())),
        ("branch", Value::from(e.branch.clone())),
        ("detail", Value::from(e.detail.clone().unwrap_or_default())),
        ("at", Value::from(format_lieu_at(e.at))),
    ]
}

/// `at` as Neo4j writes it (`create_execution_place_event`): microseconds, `Z`.
fn format_lieu_at(at: DateTime<Utc>) -> String {
    at.to_rfc3339_opts(chrono::SecondsFormat::Micros, true)
}

fn lire_lieu(get: &dyn Fn(&str) -> Option<Value>) -> Result<ExecutionPlaceEvent> {
    let chaine = |cle: &str| get(cle).and_then(|v| v.as_str().map(str::to_string));
    let requis = |cle: &str| chaine(cle).ok_or_else(|| anyhow!("événement de lieu sans `{cle}`"));
    let uuid = |cle: &str| requis(cle).and_then(|s| s.parse().map_err(|e| anyhow!("{cle} : {e}")));
    Ok(ExecutionPlaceEvent {
        id: uuid("id")?,
        placement_id: uuid("placement_id")?,
        kind: ExecutionPlaceEventKind::parse(&requis("kind")?)
            .ok_or_else(|| anyhow!("genre d'événement de lieu inconnu"))?,
        task_id: uuid("task_id")?,
        plan_id: uuid("plan_id")?,
        requested_by: requis("requested_by")?,
        owner: requis("owner")?,
        actor: opt_non_vide(chaine("actor")),
        session_id: opt_non_vide(chaine("session_id")).and_then(|s| s.parse().ok()),
        path: requis("path")?,
        repository: requis("repository")?,
        base_ref: requis("base_ref")?,
        base_sha: requis("base_sha")?,
        branch: requis("branch")?,
        detail: opt_non_vide(chaine("detail")),
        at: parse_ts(&requis("at")?)?,
    })
}

// ============================================================================
// Entries and index
// ============================================================================

/// An edge from a session to what `conversations.rs` reads, as met at open.
pub(super) struct AreteDeSession {
    /// `None`: a session that could not be read.
    pub(super) session: Option<Uuid>,
    pub(super) vers: NodeId,
    pub(super) arete: EdgeId,
}

/// The `SPAWNED_BY` edge of a session to its parent, with the metadata the edge
/// carries (absent for a bare edge written by `create_chat_session`).
#[derive(Clone)]
struct Parentage {
    arete: EdgeId,
    parent_id: Uuid,
    spawn_type: Option<String>,
    run_id: Option<Uuid>,
    task_id: Option<Uuid>,
}

/// A session started for a task.
pub(super) struct Lancee<'a> {
    pub(super) session: &'a ChatSessionNode,
    pub(super) noeud: NodeId,
    /// How many sessions were started from it, those that could not be read included.
    pub(super) enfants: usize,
}

/// One chat session: where it lives in the base, its decoded state, and the
/// extra scalar properties the node carries beside `ChatSessionNode`.
#[derive(Clone)]
pub(super) struct EntreeSession {
    noeud: NodeId,
    session: ChatSessionNode,
    parent: Option<Parentage>,
    shell_moved: Option<bool>,
    anchor_seq: u64,
    children_cost_usd: f64,
    resume_fingerprint: Option<String>,
}

#[derive(Clone)]
struct EntreeEvenement {
    noeud: NodeId,
    evenement: ChatEventRecord,
    /// What the turn that it ends ran at, when that was recorded.
    tour: Option<TurnEffort>,
}

impl EntreeEvenement {
    fn du_resultat(&self, seq: i64) -> bool {
        self.evenement.seq == seq && self.evenement.event_type == "result"
    }
}

#[derive(Clone)]
struct EntreeReglage {
    noeud: NodeId,
    valeur: String,
}

#[derive(Clone)]
struct EntreeEpisode {
    noeud: NodeId,
    projet: Uuid,
    episode: Episode,
    vecteur: VecteurStocke,
}

#[derive(Clone)]
struct EntreeAncre {
    noeud: NodeId,
    ancre: Anchor,
}

#[derive(Clone)]
struct EntreeEvenementAncre {
    noeud: NodeId,
    evenement: AnchorEvent,
}

#[derive(Clone)]
struct EntreeLieu {
    evenement: ExecutionPlaceEvent,
}

/// Sessions, the last created first.
type ParCreation = BTreeSet<Reverse<(DateTime<Utc>, Uuid)>>;

/// The index of the chat domain.
#[derive(Default)]
pub(super) struct IndexChat {
    /// Ids of session nodes on disk that could not be read at open (quarantined).
    reserves: HashSet<Uuid>,
    sessions: HashMap<Uuid, EntreeSession>,
    /// project slug → its sessions.
    par_projet: HashMap<String, ParCreation>,
    /// parent session id → child session ids (SPAWNED_BY edge).
    enfants_de: HashMap<Uuid, BTreeSet<Uuid>>,
    /// parent session id → how many of its children could not be read at open.
    enfants_illisibles: HashMap<Uuid, usize>,
    /// The tasks that a `SPAWNED_BY` edge names when one of its two sessions could not be read.
    taches_illisibles: HashSet<Uuid>,
    /// session id → its events, ordered by seq.
    evenements: HashMap<Uuid, Vec<EntreeEvenement>>,
    tours: effort::Tours,
    /// (scope, key) → LlmSetting node.
    reglages: HashMap<(String, String), EntreeReglage>,
    /// session id → its episode (one per session).
    episodes: HashMap<Uuid, EntreeEpisode>,
    ancres: HashMap<Uuid, EntreeAncre>,
    ancres_par_session: HashMap<Uuid, BTreeSet<Uuid>>,
    ancres_par_cible: HashMap<(String, String), BTreeSet<Uuid>>,
    evenements_ancre: HashMap<Uuid, Vec<EntreeEvenementAncre>>,
    evenements_lieu: HashMap<Uuid, Vec<EntreeLieu>>,
    /// conversation → segment id → entry.
    segments: HashMap<String, BTreeMap<String, EntreeSegment>>,
    /// conversation → its segment nodes that could not be read at open
    /// (quarantined). The conversation's segments are refused until a `put`
    /// replaces the set (and deletes these nodes).
    segments_illisibles: HashMap<String, Vec<NodeId>>,
    /// conversation → key (`dimension#at_turn`) → boundary.
    frontieres: HashMap<String, BTreeMap<String, EntreeFrontiere>>,
    /// Same as `segments_illisibles`, for the boundaries.
    frontieres_illisibles: HashMap<String, Vec<NodeId>>,
    racine_agent: Option<Uuid>,
    noeud_racine_agent: Option<NodeId>,
    /// Met at open; `conversations.rs` takes them.
    pub(super) aretes: Vec<AreteDeSession>,
}

/// The edges of a session that are read at open.
const ARETES_LUES: [&str; 3] = [ARETE_SPAWNED, conversations::ASSOCIE, conversations::DU_RUN];

/// Une arête peut-elle être écartée AVANT d'hydrater son enregistrement ?
///
/// Seul un type CONNU et absent de [`ARETES_LUES`] est écarté. Un type
/// indéterminé (`None`) doit retomber sur le chemin historique (`get_edge` +
/// contrôle de type) : un lien que `get_edge` rendrait encore ne peut donc
/// jamais être perdu. L'ancien `None => continue` écartait ce cas.
fn ecarte_avant_hydratation(type_connu: Option<&str>) -> bool {
    type_connu.is_some_and(|t| !ARETES_LUES.contains(&t))
}

impl IndexChat {
    /// Sessions on disk that could not be read at open (quarantined).
    pub(super) fn sessions_en_quarantaine(&self) -> usize {
        self.reserves.len()
    }

    /// The latest `updated_at` of the sessions bound to each project slug.
    pub(super) fn derniere_activite_par_projet(&self) -> HashMap<String, DateTime<Utc>> {
        let mut m: HashMap<String, DateTime<Utc>> = HashMap::new();
        for e in self.sessions.values() {
            if let Some(slug) = e.session.project_slug.as_deref() {
                let at = e.session.updated_at;
                m.entry(slug.to_string())
                    .and_modify(|d| *d = (*d).max(at))
                    .or_insert(at);
            }
        }
        m
    }

    /// The `(scope, value)` of every setting of this key, in scope order.
    pub(super) fn reglages_de_cle(&self, cle: &str) -> Vec<(String, String)> {
        let mut v: Vec<(String, String)> = self
            .reglages
            .iter()
            .filter(|((_, k), _)| k == cle)
            .map(|((scope, _), e)| (scope.clone(), e.valeur.clone()))
            .collect();
        v.sort();
        v
    }

    /// The session `id` and its node; `None` when the base holds none of this id. `Err` when it
    /// holds one that opening quarantined.
    pub(super) fn session(&self, id: Uuid) -> Result<Option<(&ChatSessionNode, NodeId)>> {
        if self.reserves.contains(&id) {
            bail!(
                "la session {id} est en quarantaine (nœud illisible à l'ouverture) : le backend \
                 obrain ne répond pas pour elle"
            );
        }
        Ok(self.sessions.get(&id).map(|e| (&e.session, e.noeud)))
    }

    /// What the `SPAWNED_BY` edge of a session says: its parent, the run, the task.
    pub(super) fn origine(&self, id: Uuid) -> Option<(Uuid, Option<Uuid>, Option<Uuid>)> {
        let parent = self.sessions.get(&id)?.parent.as_ref()?;
        Some((parent.parent_id, parent.run_id, parent.task_id))
    }

    /// The sessions that carry this project slug, with their node, the last created first.
    pub(super) fn du_projet(
        &self,
        slug: &str,
    ) -> impl Iterator<Item = (&ChatSessionNode, NodeId)> + '_ {
        let siennes = self.par_projet.get(slug).into_iter().flatten();
        let entrees = siennes.filter_map(|Reverse((_, id))| self.sessions.get(id));
        entrees.map(|e| (&e.session, e.noeud))
    }

    /// The session that this one says it was started from, when there is one of this id.
    fn parent_dit(&self, session: &ChatSessionNode) -> Option<(Uuid, NodeId)> {
        let parent = SpawnedBy::from_json_str(session.spawned_by.as_deref()?)?;
        let parent = self.sessions.get(&parent.parent_session_id()?)?;
        Some((parent.session.id, parent.noeud))
    }

    fn oublier_l_ancre(&mut self, ancre: &Anchor) {
        self.ancres.remove(&ancre.id);
        if let Some(siennes) = self.ancres_par_session.get_mut(&ancre.session_id) {
            siennes.remove(&ancre.id);
            if siennes.is_empty() {
                self.ancres_par_session.remove(&ancre.session_id);
            }
        }
        let cible = (
            ancre.target_type.as_str().to_string(),
            ancre.target_id.clone(),
        );
        if let Some(siennes) = self.ancres_par_cible.get_mut(&cible) {
            siennes.remove(&ancre.id);
            if siennes.is_empty() {
                self.ancres_par_cible.remove(&cible);
            }
        }
    }

    /// The sessions started from this one.
    pub(super) fn lancees_par(&self, id: Uuid) -> impl Iterator<Item = Uuid> + '_ {
        self.enfants_de.get(&id).into_iter().flatten().copied()
    }

    /// The sessions in which someone or an agent said something, the first created first.
    pub(super) fn qui_ont_des_messages(&self) -> Vec<Uuid> {
        let parlent = self.sessions.values();
        let parlent = parlent.filter(|e| self.messages(e.session.id).next().is_some());
        let mut parlent: Vec<_> = parlent
            .map(|e| (e.session.created_at, e.session.id))
            .collect();
        parlent.sort_unstable();
        parlent.into_iter().map(|(_, id)| id).collect()
    }

    /// What was said in a session, in order.
    pub(super) fn messages_de(&self, session: Uuid) -> Vec<String> {
        self.messages(session).cloned().collect()
    }

    fn messages(&self, session: Uuid) -> impl Iterator<Item = &String> {
        let siens = self.evenements.get(&session).into_iter().flatten();
        let siens = siens.map(|e| &e.evenement);
        siens
            .filter(|e| matches!(e.event_type.as_str(), "user_message" | "assistant_text"))
            .map(|e| &e.data)
    }

    /// The sessions started for these tasks (`SPAWNED_BY {task_id}`), the oldest first. `Err` when
    /// one of them could not be read.
    pub(super) fn lancees_pour(
        &self,
        taches: &HashSet<Uuid>,
    ) -> Result<HashMap<Uuid, Vec<Lancee<'_>>>> {
        if let Some(tache) = taches.iter().find(|t| self.taches_illisibles.contains(t)) {
            bail!(
                "tâche {tache} : une session lancée pour elle n'a pas pu être lue à l'ouverture \
                 (quarantaine) ; la réponse serait partielle, elle est refusée"
            );
        }
        let mut lancees: HashMap<Uuid, Vec<Lancee<'_>>> = HashMap::new();
        for e in self.sessions.values() {
            let tache = e.parent.as_ref().and_then(|p| p.task_id);
            if let Some(tache) = tache.filter(|t| taches.contains(t)) {
                let enfants = self.enfants_de.get(&e.session.id).map_or(0, BTreeSet::len);
                let illisibles = self.enfants_illisibles.get(&e.session.id).unwrap_or(&0);
                lancees.entry(tache).or_default().push(Lancee {
                    session: &e.session,
                    noeud: e.noeud,
                    enfants: enfants + illisibles,
                });
            }
        }
        for siennes in lancees.values_mut() {
            siennes.sort_by_key(|l| (l.session.created_at, l.session.id));
        }
        Ok(lancees)
    }

    pub(super) fn noeud_de_segment(&self, id: &str) -> Option<NodeId> {
        let segments = self.segments.values();
        segments.filter_map(|s| s.get(id)).map(|e| e.noeud).next()
    }

    /// The segments that the boundaries of a conversation lead to, from this one of its segments.
    pub(super) fn segments_apres(&self, id: &str) -> Vec<NodeId> {
        let Some((conversation, segments)) = self.segments.iter().find(|(_, s)| s.contains_key(id))
        else {
            return Vec::new();
        };
        let frontieres = self.frontieres.get(conversation).into_iter();
        let apres = frontieres
            .flat_map(|f| f.values())
            .filter(|f| f.frontiere.from.as_str() == id);
        let apres = apres.filter_map(|f| segments.get(f.frontiere.to.as_str()));
        apres.map(|e| e.noeud).collect()
    }

    /// The node of a session this backend serves.
    pub(super) fn noeud_de_session(&self, id: Uuid) -> Option<NodeId> {
        self.sessions.get(&id).map(|e| e.noeud)
    }

    /// The node of the episode whose `id` is `episode` (the episode's own id, not its
    /// session's), for the `LIVED` edge of `agent.rs`. `None`: no such episode is held.
    pub(super) fn noeud_d_episode(&self, episode: Uuid) -> Option<NodeId> {
        self.episodes
            .values()
            .find(|e| e.episode.id == episode)
            .map(|e| e.noeud)
    }

    /// Every episode held, as `(episode id, node, agent id of its session)`, in id order:
    /// what `backfill_agents` reads (Neo4j reads the payload of every `SessionEpisode`).
    pub(super) fn episodes_et_agents(&self) -> Vec<(Uuid, NodeId, Option<Uuid>)> {
        let mut v: Vec<(Uuid, NodeId, Option<Uuid>)> = self
            .episodes
            .values()
            .map(|e| {
                (
                    e.episode.id,
                    e.noeud,
                    e.episode.session.as_ref().and_then(|s| s.agent_id),
                )
            })
            .collect();
        v.sort();
        v
    }
}

#[derive(Clone)]
struct EntreeFrontiere {
    noeud: NodeId,
    frontiere: Boundary,
}

#[derive(Clone)]
struct EntreeSegment {
    noeud: NodeId,
    segment: Segment,
}

/// The parent carried by the `spawned_by` JSON of a session, as the mock reads it.
fn parent_de(
    session: &ChatSessionNode,
) -> (Option<String>, Option<String>, Option<Uuid>, Option<Uuid>) {
    let value: Option<serde_json::Value> = session
        .spawned_by
        .as_deref()
        .and_then(|raw| serde_json::from_str(raw).ok());
    let text = |key: &str| {
        value
            .as_ref()
            .and_then(|v| v.get(key))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    (
        text("parent_session_id"),
        text("type"),
        text("run_id").and_then(|s| s.parse().ok()),
        text("task_id").and_then(|s| s.parse().ok()),
    )
}

impl EntreeSession {
    fn decoder(db: &ObrainDB, noeud: NodeId, parent: Option<Parentage>) -> Result<Self> {
        let get = lecteur(db, noeud)?;
        let session = lire_session(&get)?;
        Ok(Self {
            noeud,
            session,
            parent,
            shell_moved: get("shell_moved").and_then(|v| v.as_bool()),
            anchor_seq: non_signe(get("anchor_seq").and_then(|v| v.as_int64()).unwrap_or(0)),
            children_cost_usd: get("children_cost_usd")
                .and_then(|v| v.as_float64())
                .unwrap_or(0.0),
            resume_fingerprint: opt_non_vide(
                get("resume_fingerprint").and_then(|v| v.as_str().map(str::to_string)),
            ),
        })
    }
}

/// At open: a node left by an interrupted creation — its draft marker still set,
/// or neither property nor edge — is deleted (edges first) and counted. Returns
/// whether it was.
fn purger_brouillon(db: &ObrainDB, noeud: NodeId, rapport: &mut RapportOuverture) -> bool {
    let store = db.store();
    let Some(n) = db.get_node(noeud) else {
        return false;
    };
    let brouillon = n
        .get_property(BROUILLON)
        .is_some_and(|v| !matches!(v, Value::Null));
    if !brouillon && (!n.properties.is_empty() || store.out_degree(noeud) != 0) {
        return false;
    }
    for (_, arete) in store.edges_from(noeud, Direction::Outgoing) {
        db.delete_edge(arete);
    }
    for (_, arete) in store.edges_from(noeud, Direction::Incoming) {
        db.delete_edge(arete);
    }
    db.delete_node(noeud);
    rapport.brouillons_supprimes += 1;
    true
}

impl IndexChat {
    fn inscrire_session(&mut self, e: EntreeSession) {
        let id = e.session.id;
        if let Some(p) = &e.parent {
            self.enfants_de.entry(p.parent_id).or_default().insert(id);
        }
        if let Some(slug) = &e.session.project_slug {
            let siennes = self.par_projet.entry(slug.clone()).or_default();
            siennes.insert(Reverse((e.session.created_at, id)));
        }
        self.sessions.insert(id, e);
    }

    fn desinscrire_session(&mut self, id: Uuid) -> Option<EntreeSession> {
        let e = self.sessions.remove(&id)?;
        if let Some(p) = &e.parent {
            if let Some(s) = self.enfants_de.get_mut(&p.parent_id) {
                s.remove(&id);
                if s.is_empty() {
                    self.enfants_de.remove(&p.parent_id);
                }
            }
        }
        if let Some(slug) = &e.session.project_slug {
            if let Some(siennes) = self.par_projet.get_mut(slug) {
                siennes.remove(&Reverse((e.session.created_at, id)));
                if siennes.is_empty() {
                    self.par_projet.remove(slug);
                }
            }
        }
        Some(e)
    }

    /// Publish a new state of a session (after its durability step).
    fn publier_session(&mut self, e: EntreeSession) {
        self.desinscrire_session(e.session.id);
        self.inscrire_session(e);
    }

    /// Rebuild the index from the persisted nodes at open. A scan of each label.
    pub(super) fn reconstruire(db: &ObrainDB, rapport: &mut RapportOuverture) -> Result<Self> {
        let store = db.store();
        let mut index = Self::default();
        let mut vus: Vec<(NodeId, Option<Uuid>)> = Vec::new();
        // The deletions to finish: what these sessions held goes as it is met.
        let mut supprimees: HashMap<Uuid, NodeId> = HashMap::new();

        // Sessions, then their edges.
        for noeud in store.nodes_by_label(SESSION) {
            let Some(n) = db.get_node(noeud) else {
                rapport
                    .en_quarantaine
                    .push(format!("nœud ChatSession {noeud:?} : illisible"));
                continue;
            };
            let get = |cle: &str| {
                n.get_property(cle)
                    .filter(|v| !matches!(v, Value::Null))
                    .cloned()
            };
            if purger_brouillon(db, noeud, rapport) {
                continue;
            }
            let id = || get("id").and_then(|v| v.as_str().and_then(|t| t.parse::<Uuid>().ok()));
            if get(SUPPRESSION).is_some() {
                if let Some(id) = id() {
                    supprimees.insert(id, noeud);
                    continue;
                }
            }
            match EntreeSession::decoder(db, noeud, None) {
                Ok(e) => {
                    let id = e.session.id;
                    if index.sessions.contains_key(&id) {
                        rapport
                            .en_quarantaine
                            .push(format!("nœud ChatSession {noeud:?} : id déjà pris"));
                        vus.push((noeud, None));
                        continue;
                    }
                    index.inscrire_session(e);
                    vus.push((noeud, Some(id)));
                }
                Err(e) => {
                    index.reserves.extend(id());
                    vus.push((noeud, None));
                    rapport
                        .en_quarantaine
                        .push(format!("nœud ChatSession {noeud:?} : {e}"));
                    continue;
                }
            }
        }

        // Their edges, SPAWNED_BY re-linked after every session is indexed.
        let mut liens: Vec<(Uuid, Parentage)> = Vec::new();
        for (noeud, session) in vus {
            for (cible, arete) in store.edges_from(noeud, Direction::Outgoing) {
                // Type-only pre-filter before hydrating the edge record: the
                // walk enumerates millions of event edges, and only the types of
                // `ARETES_LUES` are consumed. Only a KNOWN type out of them is
                // skipped here. An indeterminate type, or an expected one,
                // falls through to the historical path (`get_edge` + the type
                // check below), so no lien can be lost.
                if ecarte_avant_hydratation(store.edge_type(arete).as_deref()) {
                    continue;
                }
                let Some(e) = db.get_edge(arete) else {
                    continue;
                };
                if [conversations::ASSOCIE, conversations::DU_RUN].contains(&&*e.edge_type) {
                    index.aretes.push(AreteDeSession {
                        session,
                        vers: cible,
                        arete,
                    });
                }
                if &*e.edge_type != ARETE_SPAWNED {
                    continue;
                }
                let texte = |cle: &str| {
                    e.get_property(cle)
                        .and_then(|v| v.as_str().map(str::to_string))
                        .filter(|s| !s.is_empty())
                };
                let task_id = texte("task_id").and_then(|s| s.parse().ok());
                let parent_id = db.get_node(cible).and_then(|n| {
                    let id = n.get_property("id")?.as_str()?.parse::<Uuid>().ok()?;
                    index.sessions.contains_key(&id).then_some(id)
                });
                let (Some(id), Some(parent_id)) = (session, parent_id) else {
                    index.taches_illisibles.extend(task_id);
                    if let Some(parent_id) = parent_id {
                        *index.enfants_illisibles.entry(parent_id).or_insert(0) += 1;
                    }
                    continue;
                };
                liens.push((
                    id,
                    Parentage {
                        arete,
                        parent_id,
                        spawn_type: texte("type"),
                        run_id: texte("run_id").and_then(|s| s.parse().ok()),
                        task_id,
                    },
                ));
            }
        }
        for (id, parentage) in liens {
            if let Some(mut e) = index.desinscrire_session(id) {
                e.parent = Some(parentage);
                index.inscrire_session(e);
            }
        }

        // Events.
        let mut evenements: Vec<(Uuid, EntreeEvenement)> = Vec::new();
        for noeud in store.nodes_by_label(EVENEMENT) {
            if purger_brouillon(db, noeud, rapport) {
                continue;
            }
            let Some(mut n) = db.get_node(noeud) else {
                continue;
            };
            if effort::achever(db, noeud, &|cle| n.get_property(cle).cloned()) {
                rapport.mises_a_jour_achevees += 1;
                let Some(achevee) = db.get_node(noeud) else {
                    continue;
                };
                n = achevee;
            }
            let get = |cle: &str| {
                n.get_property(cle)
                    .filter(|v| !matches!(v, Value::Null))
                    .cloned()
            };
            let mut illisible = |e: anyhow::Error| {
                rapport
                    .en_quarantaine
                    .push(format!("nœud ChatEvent {noeud:?} : {e}"));
            };
            match lire_evenement(&get) {
                Ok(ev) if supprimees.contains_key(&ev.session_id) => {
                    supprimer_a_l_ouverture(db, noeud);
                }
                Ok(evenement) => {
                    let tour = effort::lire_tour(&get).unwrap_or_else(|e| {
                        index.tours.illisibles += 1;
                        illisible(e);
                        None
                    });
                    let session = evenement.session_id;
                    let entree = EntreeEvenement {
                        noeud,
                        evenement,
                        tour,
                    };
                    evenements.push((session, entree));
                }
                Err(e) => {
                    index.tours.illisibles += usize::from(effort::a_un_tour(&get));
                    illisible(e);
                }
            }
        }
        evenements.sort_by(|a, b| a.1.evenement.seq.cmp(&b.1.evenement.seq));
        for (sid, e) in evenements {
            if let Some(tour) = &e.tour {
                index.tours.ajouter(tour);
            }
            index.evenements.entry(sid).or_default().push(e);
        }

        // LlmSetting.
        for noeud in store.nodes_by_label(REGLAGE) {
            if purger_brouillon(db, noeud, rapport) {
                continue;
            }
            let Some(n) = db.get_node(noeud) else {
                continue;
            };
            let get = |cle: &str| {
                n.get_property(cle)
                    .filter(|v| !matches!(v, Value::Null))
                    .cloned()
            };
            let texte = |cle: &str| get(cle).and_then(|v| v.as_str().map(str::to_string));
            // `value` is required: a setting read back `""` would be a value nobody
            // wrote (Neo4j writes the three in one `MERGE … SET`).
            let (Some(scope), Some(key), Some(valeur)) =
                (texte("scope"), texte("key"), texte("value"))
            else {
                rapport.en_quarantaine.push(format!(
                    "nœud LlmSetting {noeud:?} : sans scope, key ou value"
                ));
                continue;
            };
            index
                .reglages
                .insert((scope, key), EntreeReglage { noeud, valeur });
        }

        // Episodes.
        for noeud in store.nodes_by_label(EPISODE) {
            if purger_brouillon(db, noeud, rapport) {
                continue;
            }
            let Some(n) = db.get_node(noeud) else {
                continue;
            };
            let get = |cle: &str| {
                n.get_property(cle)
                    .filter(|v| !matches!(v, Value::Null))
                    .cloned()
            };
            let texte = |cle: &str| get(cle).and_then(|v| v.as_str().map(str::to_string));
            let (Some(sid), Some(payload)) = (texte("session_id"), texte("payload")) else {
                rapport
                    .en_quarantaine
                    .push(format!("nœud SessionEpisode {noeud:?} : incomplet"));
                continue;
            };
            let Ok(sid) = sid.parse::<Uuid>() else {
                rapport.en_quarantaine.push(format!(
                    "nœud SessionEpisode {noeud:?} : session_id illisible"
                ));
                continue;
            };
            if supprimees.contains_key(&sid) {
                supprimer_a_l_ouverture(db, noeud);
                continue;
            }
            match serde_json::from_str::<Episode>(&payload) {
                Ok(episode) => {
                    // The project is the payload's, not the `project_id` copy: a
                    // rewrite interrupted between the two cannot list the episode
                    // under a project its payload does not name.
                    index.episodes.insert(
                        sid,
                        EntreeEpisode {
                            noeud,
                            projet: episode.project_id,
                            episode,
                            vecteur: VecteurStocke::du_noeud(db, noeud, BLOC_EPISODE).0,
                        },
                    );
                }
                Err(e) => {
                    rapport
                        .en_quarantaine
                        .push(format!("nœud SessionEpisode {noeud:?} : {e}"));
                }
            }
        }

        // Anchors.
        let mut ancres: Vec<EntreeAncre> = Vec::new();
        for noeud in store.nodes_by_label(ANCRE) {
            if purger_brouillon(db, noeud, rapport) {
                continue;
            }
            let Some(n) = db.get_node(noeud) else {
                continue;
            };
            let get = |cle: &str| {
                n.get_property(cle)
                    .filter(|v| !matches!(v, Value::Null))
                    .cloned()
            };
            match lire_ancre(&get) {
                Ok(a) if supprimees.contains_key(&a.session_id) => {
                    supprimer_a_l_ouverture(db, noeud);
                }
                Ok(a) => ancres.push(EntreeAncre { noeud, ancre: a }),
                Err(e) => {
                    rapport
                        .en_quarantaine
                        .push(format!("nœud Anchor {noeud:?} : {e}"));
                }
            }
        }
        for e in ancres {
            index
                .ancres_par_session
                .entry(e.ancre.session_id)
                .or_default()
                .insert(e.ancre.id);
            index
                .ancres_par_cible
                .entry((
                    e.ancre.target_type.as_str().to_string(),
                    e.ancre.target_id.clone(),
                ))
                .or_default()
                .insert(e.ancre.id);
            index.ancres.insert(e.ancre.id, e);
        }

        // Anchor journal.
        let mut evt_ancres: Vec<EntreeEvenementAncre> = Vec::new();
        for noeud in store.nodes_by_label(EVENEMENT_ANCRE) {
            if purger_brouillon(db, noeud, rapport) {
                continue;
            }
            let Some(n) = db.get_node(noeud) else {
                continue;
            };
            let get = |cle: &str| {
                n.get_property(cle)
                    .filter(|v| !matches!(v, Value::Null))
                    .cloned()
            };
            match lire_evenement_ancre(&get) {
                Ok(ev) if supprimees.contains_key(&ev.session_id) => {
                    supprimer_a_l_ouverture(db, noeud);
                }
                Ok(ev) => evt_ancres.push(EntreeEvenementAncre {
                    noeud,
                    evenement: ev,
                }),
                Err(e) => {
                    rapport
                        .en_quarantaine
                        .push(format!("nœud AnchorEvent {noeud:?} : {e}"));
                }
            }
        }
        evt_ancres.sort_by(|a, b| {
            (a.evenement.seq, a.evenement.at, a.evenement.id).cmp(&(
                b.evenement.seq,
                b.evenement.at,
                b.evenement.id,
            ))
        });
        for e in evt_ancres {
            index
                .evenements_ancre
                .entry(e.evenement.session_id)
                .or_default()
                .push(e);
        }

        // Execution-place events.
        let mut lieux: Vec<EntreeLieu> = Vec::new();
        for noeud in store.nodes_by_label(LIEU) {
            if purger_brouillon(db, noeud, rapport) {
                continue;
            }
            let Some(n) = db.get_node(noeud) else {
                continue;
            };
            let get = |cle: &str| {
                n.get_property(cle)
                    .filter(|v| !matches!(v, Value::Null))
                    .cloned()
            };
            match lire_lieu(&get) {
                Ok(ev) => lieux.push(EntreeLieu { evenement: ev }),
                Err(e) => {
                    rapport
                        .en_quarantaine
                        .push(format!("nœud ExecutionPlaceEvent {noeud:?} : {e}"));
                }
            }
        }
        for e in lieux {
            index
                .evenements_lieu
                .entry(e.evenement.task_id)
                .or_default()
                .push(e);
        }

        // Segments.
        for noeud in store.nodes_by_label(SEGMENT) {
            if purger_brouillon(db, noeud, rapport) {
                continue;
            }
            let Some(n) = db.get_node(noeud) else {
                continue;
            };
            let get = |cle: &str| {
                n.get_property(cle)
                    .filter(|v| !matches!(v, Value::Null))
                    .cloned()
            };
            let texte = |cle: &str| get(cle).and_then(|v| v.as_str().map(str::to_string));
            let Some(conversation) = texte("conversation") else {
                rapport.en_quarantaine.push(format!(
                    "nœud ConversationSegment {noeud:?} : sans conversation"
                ));
                continue;
            };
            // An unreadable segment is an ERROR for its conversation, never a
            // silently shorter history (as `get_segments_impl` on Neo4j).
            let lu = texte("id")
                .zip(texte("json"))
                .ok_or_else(|| anyhow!("sans id ou json"))
                .and_then(|(id, json)| Ok((id, serde_json::from_str::<Segment>(&json)?)));
            match lu {
                Ok((id, segment)) => {
                    index
                        .segments
                        .entry(conversation)
                        .or_default()
                        .insert(id, EntreeSegment { noeud, segment });
                }
                Err(e) => {
                    rapport.en_quarantaine.push(format!(
                        "nœud ConversationSegment {noeud:?} ({conversation}) : {e}"
                    ));
                    index
                        .segments_illisibles
                        .entry(conversation)
                        .or_default()
                        .push(noeud);
                }
            }
        }

        // Boundaries.
        for noeud in store.nodes_by_label(FRONTIERE) {
            if purger_brouillon(db, noeud, rapport) {
                continue;
            }
            let Some(n) = db.get_node(noeud) else {
                continue;
            };
            let get = |cle: &str| {
                n.get_property(cle)
                    .filter(|v| !matches!(v, Value::Null))
                    .cloned()
            };
            let texte = |cle: &str| get(cle).and_then(|v| v.as_str().map(str::to_string));
            let Some(conversation) = texte("conversation") else {
                rapport.en_quarantaine.push(format!(
                    "nœud ConversationBoundary {noeud:?} : sans conversation"
                ));
                continue;
            };
            let lu = texte("json")
                .ok_or_else(|| anyhow!("sans json"))
                .and_then(|json| Ok(serde_json::from_str::<Boundary>(&json)?));
            match lu {
                Ok(frontiere) => {
                    let cle = format!("{}#{}", frontiere.dimension.as_str(), frontiere.at_turn);
                    index
                        .frontieres
                        .entry(conversation)
                        .or_default()
                        .insert(cle, EntreeFrontiere { noeud, frontiere });
                }
                Err(e) => {
                    rapport.en_quarantaine.push(format!(
                        "nœud ConversationBoundary {noeud:?} ({conversation}) : {e}"
                    ));
                    index
                        .frontieres_illisibles
                        .entry(conversation)
                        .or_default()
                        .push(noeud);
                }
            }
        }

        // Agent identity root.
        for noeud in store.nodes_by_label(RACINE_AGENT) {
            if purger_brouillon(db, noeud, rapport) {
                continue;
            }
            let Some(n) = db.get_node(noeud) else {
                continue;
            };
            let Some(ns) = n
                .get_property("namespace")
                .and_then(|v| v.as_str().and_then(|t| t.parse::<Uuid>().ok()))
            else {
                continue;
            };
            index.racine_agent = Some(ns);
            index.noeud_racine_agent = Some(noeud);
            break;
        }

        // Last: until then, the marker says that something is left to delete.
        rapport.suppressions_achevees += supprimees.len();
        for noeud in supprimees.into_values() {
            supprimer_a_l_ouverture(db, noeud);
        }

        Ok(index)
    }
}

// ============================================================================
// Helpers on the store
// ============================================================================

impl ObrainGraphStore {
    fn entree_session_de(w: &Ecriture<'_>, id: Uuid) -> Result<Option<EntreeSession>> {
        Ok(w.index()?.chat.sessions.get(&id).cloned())
    }

    fn relire_session(w: &Ecriture<'_>, e: &EntreeSession) -> Result<EntreeSession> {
        w.apres_ecriture(EntreeSession::decoder(w.db, e.noeud, e.parent.clone()))
    }

    fn noeud_session(w: &Ecriture<'_>, id: Uuid) -> Result<Option<NodeId>> {
        Ok(w.index()?.chat.sessions.get(&id).map(|e| e.noeud))
    }
}

/// Create a node the way a creation must (see the module doc): the draft marker
/// first, the properties, the marker removed last (the commit point). A step
/// before each engine write, for the interruption tests.
fn creer_noeud(
    w: &mut Ecriture<'_>,
    etiquette: &'static str,
    proprietes: Vec<(&'static str, Value)>,
) -> Result<NodeId> {
    let noeud = w.db.create_node(&[etiquette]);
    w.etape()?;
    w.poser(noeud, BROUILLON, Value::from(true));
    for (cle, valeur) in proprietes {
        w.etape()?;
        w.poser(noeud, cle, valeur);
    }
    w.etape()?;
    w.db.remove_node_property(noeud, BROUILLON);
    Ok(noeud)
}

/// Write properties of an existing node, a step before each.
fn poser(
    w: &mut Ecriture<'_>,
    noeud: NodeId,
    proprietes: Vec<(&'static str, Value)>,
) -> Result<()> {
    for (cle, valeur) in proprietes {
        w.etape()?;
        w.poser(noeud, cle, valeur);
    }
    Ok(())
}

/// The bare edge of a session to the one that started it.
fn relier_au_parent(
    w: &mut Ecriture<'_>,
    session: NodeId,
    (parent_id, parent): (Uuid, NodeId),
) -> Result<Parentage> {
    let arete = w.db.create_edge(session, parent, ARETE_SPAWNED);
    w.etape()?;
    w.poser_arete(arete, "created_at", Value::from(Utc::now().to_rfc3339()));
    Ok(Parentage {
        arete,
        parent_id,
        spawn_type: None,
        run_id: None,
        task_id: None,
    })
}

/// DETACH DELETE of a node: its edges go first, then the node itself.
fn detacher(w: &mut Ecriture<'_>, noeud: NodeId) -> Result<()> {
    let aretes: Vec<EdgeId> =
        w.db.store()
            .edges_from(noeud, Direction::Outgoing)
            .into_iter()
            .chain(w.db.store().edges_from(noeud, Direction::Incoming))
            .map(|(_, a)| a)
            .collect();
    for a in aretes {
        w.etape()?;
        w.db.delete_edge(a);
    }
    w.etape()?;
    if !w.db.delete_node(noeud) {
        w.interne
            .indetermine
            .store(true, std::sync::atomic::Ordering::Release);
        bail!(
            "obrain a refusé la suppression du nœud {noeud:?} APRÈS la suppression de ses \
             arêtes : base indéterminée, redémarrer"
        );
    }
    Ok(())
}

// ============================================================================
// ChatStore
// ============================================================================

/// The ported core of `ChatStore`. The name of the trait method is the name of
/// its refusal, so a refusal is findable by grepping the contract.
#[async_trait]
impl ChatStore for ObrainGraphStore {
    // ------------------------------------------------------------------
    // Sessions
    // ------------------------------------------------------------------

    async fn create_chat_session(&self, session: &ChatSessionNode) -> Result<()> {
        let n = session.clone();
        self.ecrire(
            move || n,
            move |n, w: &mut Ecriture<'_>| {
                {
                    let etat = w.index()?;
                    if etat.chat.sessions.contains_key(&n.id) {
                        bail!("une session d'id {} existe déjà", n.id);
                    }
                    if etat.chat.reserves.contains(&n.id) {
                        bail!(
                            "l'id {} est réservé : un nœud ChatSession de cet id est sur disque, \
                             illisible (quarantaine)",
                            n.id
                        );
                    }
                }
                let proprietes = proprietes_session(&n);
                let noeud = w.db.create_node(&[SESSION]);
                w.etape()?;
                w.poser(noeud, BROUILLON, Value::from(true));
                for (cle, valeur) in proprietes {
                    w.etape()?;
                    w.poser(noeud, cle, valeur);
                }
                // The lineage edge, from the `spawned_by` JSON (bare: created_at only).
                let parent = w.index()?.chat.parent_dit(&n);
                let parentage = parent.map(|parent| relier_au_parent(w, noeud, parent));
                let parentage = parentage.transpose()?;
                w.etape()?;
                w.db.remove_node_property(noeud, BROUILLON);
                let entree = EntreeSession::decoder(w.db, noeud, parentage).and_then(|e| {
                    if e.session.id == n.id {
                        Ok(e)
                    } else {
                        bail!("la session relue n'a pas l'id écrit")
                    }
                });
                let entree = w.apres_ecriture(entree)?;
                w.rendre_durable()?;
                w.index_mut()?.chat.publier_session(entree);
                Ok(())
            },
        )
        .await
    }

    async fn get_chat_session(&self, id: Uuid) -> Result<Option<ChatSessionNode>> {
        self.lire(|_, etat| Ok(etat.chat.sessions.get(&id).map(|e| e.session.clone())))
    }

    async fn list_chat_sessions(
        &self,
        project_slug: Option<&str>,
        workspace_slug: Option<&str>,
        limit: usize,
        offset: usize,
        include_detached: bool,
    ) -> Result<(Vec<ChatSessionNode>, usize)> {
        let ps = project_slug.map(str::to_string);
        let ws = workspace_slug.map(str::to_string);
        self.lire(move |_, etat| {
            let ws_project_slugs: HashSet<String> = if let Some(ws) = &ws {
                etat.espaces
                    .lignes_projets_espaces(&etat.projets)
                    .into_iter()
                    .filter(|r| &r.workspace_slug == ws)
                    .map(|r| r.project_slug)
                    .collect()
            } else {
                HashSet::new()
            };
            let mut filtree: Vec<ChatSessionNode> = etat
                .chat
                .sessions
                .values()
                .filter(|e| {
                    if !include_detached && (e.session.spawned_by.is_some() || e.parent.is_some()) {
                        return false;
                    }
                    if let Some(slug) = &ps {
                        e.session.project_slug.as_deref() == Some(slug.as_str())
                    } else if let Some(ws) = &ws {
                        e.session.workspace_slug.as_deref() == Some(ws.as_str())
                            || e.session
                                .project_slug
                                .as_deref()
                                .is_some_and(|p| ws_project_slugs.contains(p))
                    } else {
                        true
                    }
                })
                .map(|e| e.session.clone())
                .collect();
            filtree.sort_by(|a, b| b.updated_at.cmp(&a.updated_at).then(b.id.cmp(&a.id)));
            let total = filtree.len();
            let page = filtree.into_iter().skip(offset).take(limit).collect();
            Ok((page, total))
        })
    }

    async fn get_session_children(&self, parent_id: Uuid) -> Result<Vec<ChatSessionNode>> {
        self.lire(move |_, etat| {
            let parent_str = parent_id.to_string();
            // A parent that no longer exists has no children.
            if !etat.chat.sessions.contains_key(&parent_id) {
                return Ok(Vec::new());
            }
            let mut enfants: Vec<ChatSessionNode> = etat
                .chat
                .sessions
                .values()
                .filter(|e| parent_de(&e.session).0.as_deref() == Some(parent_str.as_str()))
                .map(|e| e.session.clone())
                .collect();
            enfants.sort_by(|a, b| a.created_at.cmp(&b.created_at).then(a.id.cmp(&b.id)));
            Ok(enfants)
        })
    }

    async fn create_spawned_by_relation(
        &self,
        child_session_id: &str,
        parent_session_id: &str,
        spawn_type: &str,
        run_id: Option<Uuid>,
        task_id: Option<Uuid>,
    ) -> Result<()> {
        let (cid, pid, st) = (
            child_session_id.to_string(),
            parent_session_id.to_string(),
            spawn_type.to_string(),
        );
        self.ecrire(
            move || (),
            move |(), w: &mut Ecriture<'_>| {
                let (Ok(cid), Ok(pid)) = (cid.parse::<Uuid>(), pid.parse::<Uuid>()) else {
                    return Ok(());
                };
                let (cnoeud, pnoeud, existant) = {
                    let etat = w.index()?;
                    let (Some(c), Some(p)) =
                        (etat.chat.sessions.get(&cid), etat.chat.sessions.get(&pid))
                    else {
                        return Ok(());
                    };
                    (
                        c.noeud,
                        p.noeud,
                        c.parent.as_ref().map(|x| (x.arete, x.parent_id)),
                    )
                };
                // The index holds ONE parent per session: an edge to another parent
                // is refused, never repointed in the index alone (see module doc).
                if let Some((_, autre)) = existant.filter(|(_, p)| *p != pid) {
                    bail!(
                        "la session {cid} a déjà un SPAWNED_BY vers {autre} : un second parent                          ({pid}) est refusé"
                    );
                }
                let arete = match existant {
                    Some((a, _)) => a,
                    None => {
                        let a = w.db.create_edge(cnoeud, pnoeud, ARETE_SPAWNED);
                        w.etape()?;
                        w.poser_arete(
                            a,
                            "created_at",
                            Value::from(Utc::now().to_rfc3339()),
                        );
                        a
                    }
                };
                let ancien = {
                    let etat = w.index()?;
                    etat.chat.sessions.get(&cid).and_then(|e| e.parent.clone())
                };
                // A call that carries a run is authoritative; one that does not only
                // fills what is missing.
                let type_final = if run_id.is_some() {
                    Some(st.clone())
                } else {
                    ancien
                        .as_ref()
                        .and_then(|p| p.spawn_type.clone())
                        .or_else(|| Some(st.clone()))
                };
                let run_final = run_id.or_else(|| ancien.as_ref().and_then(|p| p.run_id));
                let task_final = task_id.or_else(|| ancien.as_ref().and_then(|p| p.task_id));
                if let Some(t) = &type_final {
                    w.etape()?;
                    w.poser_arete(arete, "type", Value::from(t.clone()));
                }
                if let Some(r) = run_final {
                    w.etape()?;
                    w.poser_arete(arete, "run_id", Value::from(r.to_string()));
                }
                if let Some(k) = task_final {
                    w.etape()?;
                    w.poser_arete(arete, "task_id", Value::from(k.to_string()));
                }
                w.rendre_durable()?;
                let parentage = Parentage {
                    arete,
                    parent_id: pid,
                    spawn_type: type_final,
                    run_id: run_final,
                    task_id: task_final,
                };
                let mut etat = w.index_mut()?;
                if let Some(mut e) = etat.chat.desinscrire_session(cid) {
                    e.parent = Some(parentage);
                    etat.chat.inscrire_session(e);
                }
                Ok(())
            },
        )
        .await
    }

    async fn get_session_tree(&self, session_id: &str) -> Result<Vec<SessionTreeNode>> {
        let sid = session_id.to_string();
        self.lire(move |_, etat| {
            let sessions = &etat.chat.sessions;
            let Some(root) = sessions.values().find(|e| e.session.id.to_string() == sid) else {
                return Ok(Vec::new());
            };
            let node_of = |e: &EntreeSession, depth: u32| {
                let (parent, kind, run_id, task_id) = parent_de(&e.session);
                SessionTreeNode {
                    session_id: e.session.id.to_string(),
                    parent_session_id: if depth == 0 { None } else { parent },
                    spawn_type: if depth == 0 { None } else { kind },
                    run_id: if depth == 0 { None } else { run_id },
                    task_id: if depth == 0 { None } else { task_id },
                    depth,
                    created_at: Some(e.session.created_at),
                    provider_id: None,
                    model: None,
                    cost_usd: None,
                    subtree_cost_usd: None,
                    max_depth: None,
                    max_children: None,
                    status: "closed".to_string(),
                    routed_by: None,
                }
            };
            let mut nodes = vec![node_of(root, 0)];
            let mut frontier = vec![root.session.id.to_string()];
            let mut seen: HashSet<String> = frontier.iter().cloned().collect();
            let mut depth = 0u32;
            while !frontier.is_empty() && depth < 10 {
                depth += 1;
                let mut next = Vec::new();
                // The whole depth at once, ordered as Neo4j orders it:
                // `depth, created_at, id` (never by parent, never by map order).
                let parents: HashSet<&str> = frontier.iter().map(String::as_str).collect();
                let mut children: Vec<&EntreeSession> = sessions
                    .values()
                    .filter(|e| {
                        parent_de(&e.session)
                            .0
                            .as_deref()
                            .is_some_and(|p| parents.contains(p))
                    })
                    .filter(|e| !seen.contains(&e.session.id.to_string()))
                    .collect();
                children.sort_by_key(|e| (e.session.created_at, e.session.id));
                for child in children {
                    seen.insert(child.session.id.to_string());
                    nodes.push(node_of(child, depth));
                    next.push(child.session.id.to_string());
                }
                frontier = next;
            }
            Ok(nodes)
        })
    }

    async fn get_session_root(&self, session_id: &str) -> Result<Option<String>> {
        let sid = session_id.to_string();
        self.lire(move |_, etat| {
            let sessions = &etat.chat.sessions;
            let by_id = |id: &str| sessions.values().find(|e| e.session.id.to_string() == id);
            let Some(mut current) = by_id(&sid) else {
                return Ok(None);
            };
            let mut seen = HashSet::from([current.session.id.to_string()]);
            for _ in 0..10 {
                let Some(parent_id) = parent_de(&current.session).0 else {
                    break;
                };
                if !seen.insert(parent_id.clone()) {
                    break;
                }
                match by_id(&parent_id) {
                    Some(parent) => current = parent,
                    None => break,
                }
            }
            Ok(Some(current.session.id.to_string()))
        })
    }

    async fn get_run_sessions(&self, run_id: Uuid) -> Result<Vec<SessionInfo>> {
        self.lire(move |_, etat| {
            let mut out = Vec::new();
            for e in etat.chat.sessions.values() {
                if e.parent.as_ref().and_then(|p| p.run_id) == Some(run_id) {
                    out.push(SessionInfo {
                        session_id: e.session.id.to_string(),
                        title: e.session.title.clone(),
                        model: e.session.model.clone(),
                        spawn_type: e.parent.as_ref().and_then(|p| p.spawn_type.clone()),
                        task_id: e.parent.as_ref().and_then(|p| p.task_id),
                        created_at: e.session.created_at,
                    });
                }
            }
            out.sort_by(|a, b| {
                a.created_at
                    .cmp(&b.created_at)
                    .then(a.session_id.cmp(&b.session_id))
            });
            if !out.is_empty() {
                return Ok(out);
            }
            let rid = run_id.to_string();
            for e in etat.chat.sessions.values() {
                let sb = e.session.spawned_by.as_deref().unwrap_or_default();
                if !sb.is_empty() && sb.contains(&rid) {
                    out.push(SessionInfo {
                        session_id: e.session.id.to_string(),
                        title: e.session.title.clone(),
                        model: e.session.model.clone(),
                        spawn_type: Some("runner".to_string()),
                        task_id: parent_de(&e.session).3,
                        created_at: e.session.created_at,
                    });
                }
            }
            out.sort_by(|a, b| {
                a.created_at
                    .cmp(&b.created_at)
                    .then(a.session_id.cmp(&b.session_id))
            });
            Ok(out)
        })
    }

    async fn list_project_workspace_rows(&self) -> Result<Vec<ProjectWorkspaceRow>> {
        self.lire(|_, etat| Ok(etat.espaces.lignes_projets_espaces(&etat.projets)))
    }

    #[allow(clippy::too_many_arguments)]
    async fn update_chat_session(
        &self,
        id: Uuid,
        cli_session_id: Option<String>,
        title: Option<String>,
        message_count: Option<i64>,
        total_cost_usd: Option<f64>,
        conversation_id: Option<String>,
        preview: Option<String>,
    ) -> Result<Option<ChatSessionNode>> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(ancienne) = Self::entree_session_de(w, id)? else {
                    return Ok(None);
                };
                let noeud = ancienne.noeud;
                w.etape()?;
                w.poser(noeud, "updated_at", Value::from(Utc::now().to_rfc3339()));
                if let Some(v) = cli_session_id {
                    w.etape()?;
                    w.poser(noeud, "cli_session_id", Value::from(v));
                }
                if let Some(v) = title {
                    w.etape()?;
                    w.poser(noeud, "title", Value::from(v));
                }
                if let Some(v) = message_count {
                    w.etape()?;
                    w.poser(noeud, "message_count", Value::from(v));
                }
                if let Some(v) = total_cost_usd.filter(|v| v.is_finite()) {
                    w.etape()?;
                    w.poser(noeud, "total_cost_usd", Value::from(v));
                }
                if let Some(v) = conversation_id {
                    w.etape()?;
                    w.poser(noeud, "conversation_id", Value::from(v));
                }
                if let Some(v) = preview {
                    w.etape()?;
                    w.poser(noeud, "preview", Value::from(v));
                }
                let entree = Self::relire_session(w, &ancienne)?;
                w.rendre_durable()?;
                let session = entree.session.clone();
                w.index_mut()?.chat.publier_session(entree);
                Ok(Some(session))
            },
        )
        .await
    }

    async fn update_chat_session_owner(&self, id: Uuid, owner: &str) -> Result<bool> {
        let owner = owner.trim();
        if owner.is_empty() {
            return Err(anyhow!(
                "a session's owner is a person: a blank one is refused"
            ));
        }
        let proprietaire = owner.to_string();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(ancienne) = Self::entree_session_de(w, id)? else {
                    return Ok(false);
                };
                // Adoption orpheline, conditionnelle (parité avec le Neo4j SET gardé par
                // `WHERE s.owner IS NULL OR trim(s.owner) = ''`) : un propriétaire déjà posé
                // n'est jamais écrasé. On rend `false` quand rien n'a été écrit.
                if ancienne
                    .session
                    .owner
                    .as_deref()
                    .map(str::trim)
                    .filter(|o| !o.is_empty())
                    .is_some()
                {
                    return Ok(false);
                }
                let noeud = ancienne.noeud;
                w.etape()?;
                w.poser(noeud, "owner", Value::from(proprietaire.clone()));
                w.poser(noeud, "updated_at", Value::from(Utc::now().to_rfc3339()));
                let entree = Self::relire_session(w, &ancienne)?;
                w.rendre_durable()?;
                w.index_mut()?.chat.publier_session(entree);
                Ok(true)
            },
        )
        .await
    }

    async fn update_chat_session_permission_mode(&self, id: Uuid, mode: &str) -> Result<()> {
        let m = mode.to_string();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(noeud) = Self::noeud_session(w, id)? else {
                    return Ok(());
                };
                let maintenant = Utc::now();
                poser(
                    w,
                    noeud,
                    vec![
                        ("permission_mode", Value::from(m.clone())),
                        ("updated_at", Value::from(maintenant.to_rfc3339())),
                    ],
                )?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                if let Some(e) = etat.chat.sessions.get_mut(&id) {
                    e.session.permission_mode = if m.is_empty() { None } else { Some(m) };
                    e.session.updated_at = maintenant;
                }
                Ok(())
            },
        )
        .await
    }

    async fn bind_chat_session_project(&self, id: Uuid, project_slug: &str) -> Result<bool> {
        let slug = project_slug.to_string();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(ancienne) = Self::entree_session_de(w, id)? else {
                    return Ok(false);
                };
                if ancienne
                    .session
                    .project_slug
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty())
                {
                    return Ok(false);
                }
                w.etape()?;
                w.poser(ancienne.noeud, "project_slug", Value::from(slug.clone()));
                w.poser(
                    ancienne.noeud,
                    "updated_at",
                    Value::from(Utc::now().to_rfc3339()),
                );
                let entree = Self::relire_session(w, &ancienne)?;
                w.rendre_durable()?;
                w.index_mut()?.chat.publier_session(entree);
                Ok(true)
            },
        )
        .await
    }

    async fn add_chat_session_children_cost(&self, id: Uuid, delta_usd: f64) -> Result<f64> {
        let delta = if delta_usd.is_finite() && delta_usd > 0.0 {
            delta_usd
        } else {
            0.0
        };
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(noeud) = Self::noeud_session(w, id)? else {
                    return Ok(0.0);
                };
                let ancien = w
                    .index()?
                    .chat
                    .sessions
                    .get(&id)
                    .map(|e| e.children_cost_usd)
                    .unwrap_or(0.0);
                let total = ancien + delta;
                w.etape()?;
                w.poser(noeud, "children_cost_usd", Value::from(total));
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                if let Some(e) = etat.chat.sessions.get_mut(&id) {
                    e.children_cost_usd = total;
                }
                Ok(total)
            },
        )
        .await
    }

    async fn get_chat_session_children_cost(&self, id: Uuid) -> Result<f64> {
        self.lire(|_, etat| {
            Ok(etat
                .chat
                .sessions
                .get(&id)
                .map(|e| e.children_cost_usd)
                .unwrap_or(0.0))
        })
    }

    async fn update_chat_session_file_scope_lifted(&self, id: Uuid, lifted: bool) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(noeud) = Self::noeud_session(w, id)? else {
                    return Ok(());
                };
                let maintenant = Utc::now();
                poser(
                    w,
                    noeud,
                    vec![
                        ("file_scope_lifted", Value::from(lifted)),
                        ("updated_at", Value::from(maintenant.to_rfc3339())),
                    ],
                )?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                if let Some(e) = etat.chat.sessions.get_mut(&id) {
                    e.session.file_scope_lifted = lifted;
                    e.session.updated_at = maintenant;
                }
                Ok(())
            },
        )
        .await
    }

    async fn update_chat_session_model(&self, id: Uuid, model: &str) -> Result<()> {
        let m = model.to_string();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(noeud) = Self::noeud_session(w, id)? else {
                    return Ok(());
                };
                let maintenant = Utc::now();
                poser(
                    w,
                    noeud,
                    vec![
                        ("model", Value::from(m.clone())),
                        ("updated_at", Value::from(maintenant.to_rfc3339())),
                    ],
                )?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                if let Some(e) = etat.chat.sessions.get_mut(&id) {
                    e.session.model = m;
                    e.session.updated_at = maintenant;
                }
                Ok(())
            },
        )
        .await
    }

    async fn update_chat_session_routing(
        &self,
        id: Uuid,
        routing_mode: Option<&str>,
        routing_pool: Option<&str>,
        routed_by: Option<&str>,
    ) -> Result<bool> {
        let (rm, rp, rb) = (
            routing_mode.unwrap_or_default().to_string(),
            routing_pool.unwrap_or_default().to_string(),
            routed_by.unwrap_or_default().to_string(),
        );
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(noeud) = Self::noeud_session(w, id)? else {
                    return Ok(false);
                };
                let maintenant = Utc::now();
                poser(
                    w,
                    noeud,
                    vec![
                        ("routing_mode", Value::from(rm.clone())),
                        ("routing_pool", Value::from(rp.clone())),
                        ("routed_by", Value::from(rb.clone())),
                        ("updated_at", Value::from(maintenant.to_rfc3339())),
                    ],
                )?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                if let Some(e) = etat.chat.sessions.get_mut(&id) {
                    e.session.routing_mode = if rm.is_empty() { None } else { Some(rm) };
                    e.session.routing_pool = if rp.is_empty() { None } else { Some(rp) };
                    e.session.routed_by = if rb.is_empty() { None } else { Some(rb) };
                    e.session.updated_at = maintenant;
                }
                Ok(true)
            },
        )
        .await
    }

    async fn update_chat_session_effort(&self, id: Uuid, effort: Option<&str>) -> Result<bool> {
        self.choisir_l_effort(id, effort).await
    }

    async fn set_chat_session_effort_applied(&self, id: Uuid, applied: Option<&str>) -> Result<()> {
        self.noter_l_effort_applique(id, applied).await
    }

    async fn record_turn_effort(
        &self,
        session_id: Uuid,
        seq: i64,
        turn: &TurnEffort,
    ) -> Result<()> {
        self.noter_l_effort_du_tour(session_id, seq, turn).await
    }

    async fn turn_effort_stalls(&self) -> Result<Vec<EffortStallRow>> {
        self.tours_par_effort()
    }

    async fn update_chat_session_provider(
        &self,
        id: Uuid,
        provider_id: &str,
        model: &str,
        routed_by: &str,
        engine: &str,
    ) -> Result<bool> {
        let (pid, m, rb, eng) = (
            provider_id.to_string(),
            model.to_string(),
            routed_by.to_string(),
            engine.to_string(),
        );
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(noeud) = Self::noeud_session(w, id)? else {
                    return Ok(false);
                };
                let maintenant = Utc::now();
                // The resume handles of the old provider go FIRST: an interruption
                // never leaves them under the new provider (see module doc).
                poser(
                    w,
                    noeud,
                    vec![
                        ("resume_token", Value::from("")),
                        ("capabilities", Value::from("")),
                        ("cli_session_id", Value::from("")),
                        ("provider_id", Value::from(pid.clone())),
                        ("model", Value::from(m.clone())),
                        ("routed_by", Value::from(rb.clone())),
                        ("engine", Value::from(eng.clone())),
                        ("updated_at", Value::from(maintenant.to_rfc3339())),
                    ],
                )?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                if let Some(e) = etat.chat.sessions.get_mut(&id) {
                    // `""` is written, `None` is what a re-read serves: publish that.
                    e.session.provider_id = opt_non_vide(Some(pid));
                    e.session.model = m;
                    e.session.routed_by = opt_non_vide(Some(rb));
                    e.session.resume_token = None;
                    e.session.capabilities = None;
                    e.session.cli_session_id = None;
                    e.session.engine = opt_non_vide(Some(eng));
                    e.session.updated_at = maintenant;
                }
                Ok(true)
            },
        )
        .await
    }

    async fn restore_chat_session_provider(
        &self,
        node: &ChatSessionNode,
        provider_id: &str,
    ) -> Result<bool> {
        let (pid, n) = (provider_id.to_string(), node.clone());
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(noeud) = Self::noeud_session(w, n.id)? else {
                    return Ok(false);
                };
                let maintenant = Utc::now();
                // The provider first, its resume handles LAST: an interruption never
                // leaves a handle under a provider it does not belong to.
                poser(
                    w,
                    noeud,
                    vec![
                        ("provider_id", Value::from(pid.clone())),
                        ("model", Value::from(n.model.clone())),
                        (
                            "routed_by",
                            Value::from(n.routed_by.clone().unwrap_or_default()),
                        ),
                        ("engine", Value::from(n.engine.clone().unwrap_or_default())),
                        ("updated_at", Value::from(maintenant.to_rfc3339())),
                        (
                            "capabilities",
                            Value::from(n.capabilities.clone().unwrap_or_default()),
                        ),
                        (
                            "cli_session_id",
                            Value::from(n.cli_session_id.clone().unwrap_or_default()),
                        ),
                        (
                            "resume_token",
                            Value::from(n.resume_token.clone().unwrap_or_default()),
                        ),
                    ],
                )?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                if let Some(e) = etat.chat.sessions.get_mut(&n.id) {
                    e.session.provider_id = opt_non_vide(Some(pid));
                    e.session.model = n.model.clone();
                    e.session.routed_by = opt_non_vide(n.routed_by.clone());
                    e.session.resume_token = opt_non_vide(n.resume_token.clone());
                    e.session.capabilities = opt_non_vide(n.capabilities.clone());
                    e.session.cli_session_id = opt_non_vide(n.cli_session_id.clone());
                    e.session.engine = opt_non_vide(n.engine.clone());
                    e.session.updated_at = maintenant;
                }
                Ok(true)
            },
        )
        .await
    }

    async fn get_llm_setting(&self, scope: &str, key: &str) -> Result<Option<String>> {
        let (s, k) = (scope.to_string(), key.to_string());
        self.lire(move |_, etat| Ok(etat.chat.reglages.get(&(s, k)).map(|e| e.valeur.clone())))
    }

    async fn put_llm_setting(&self, scope: &str, key: &str, value: &str) -> Result<()> {
        let (s, k, v) = (scope.to_string(), key.to_string(), value.to_string());
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let existant = w
                    .index()?
                    .chat
                    .reglages
                    .get(&(s.clone(), k.clone()))
                    .map(|e| e.noeud);
                let valeur = vec![
                    ("value", Value::from(v.clone())),
                    ("updated_at", Value::from(Utc::now().to_rfc3339())),
                ];
                // A creation is a draft until its value is written: an interruption
                // never leaves a setting that reads back `""`.
                let noeud = match existant {
                    Some(n) => {
                        poser(w, n, valeur)?;
                        n
                    }
                    None => {
                        let mut proprietes = vec![
                            ("scope", Value::from(s.clone())),
                            ("key", Value::from(k.clone())),
                        ];
                        proprietes.extend(valeur);
                        creer_noeud(w, REGLAGE, proprietes)?
                    }
                };
                w.rendre_durable()?;
                w.index_mut()?
                    .chat
                    .reglages
                    .insert((s, k), EntreeReglage { noeud, valeur: v });
                Ok(())
            },
        )
        .await
    }

    async fn delete_llm_setting(&self, scope: &str, key: &str) -> Result<bool> {
        let (s, k) = (scope.to_string(), key.to_string());
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(noeud) = w
                    .index()?
                    .chat
                    .reglages
                    .get(&(s.clone(), k.clone()))
                    .map(|e| e.noeud)
                else {
                    return Ok(false);
                };
                detacher(w, noeud)?;
                w.rendre_durable()?;
                w.index_mut()?.chat.reglages.remove(&(s, k));
                Ok(true)
            },
        )
        .await
    }

    async fn list_llm_settings(&self, scope: &str, prefix: &str) -> Result<Vec<(String, String)>> {
        let (s, p) = (scope.to_string(), prefix.to_string());
        self.lire(move |_, etat| {
            let mut out: Vec<(String, String)> = etat
                .chat
                .reglages
                .iter()
                .filter(|((sc, k), _)| *sc == s && k.starts_with(&p))
                .map(|((_, k), e)| (k.clone(), e.valeur.clone()))
                .collect();
            out.sort_by(|a, b| a.0.cmp(&b.0));
            Ok(out)
        })
    }

    async fn update_chat_session_harness(
        &self,
        id: Uuid,
        capabilities: Option<&str>,
        resume_token: Option<&str>,
    ) -> Result<()> {
        let (cap, tok) = (
            capabilities.map(str::to_string),
            resume_token.map(str::to_string),
        );
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(noeud) = Self::noeud_session(w, id)? else {
                    return Ok(());
                };
                let maintenant = Utc::now();
                let mut proprietes = Vec::new();
                if let Some(c) = &cap {
                    proprietes.push(("capabilities", Value::from(c.clone())));
                }
                if let Some(t) = &tok {
                    proprietes.push(("resume_token", Value::from(t.clone())));
                }
                proprietes.push(("updated_at", Value::from(maintenant.to_rfc3339())));
                poser(w, noeud, proprietes)?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                if let Some(e) = etat.chat.sessions.get_mut(&id) {
                    if let Some(c) = cap {
                        e.session.capabilities = if c.is_empty() { None } else { Some(c) };
                    }
                    if let Some(t) = tok {
                        e.session.resume_token = if t.is_empty() { None } else { Some(t) };
                    }
                    e.session.updated_at = maintenant;
                }
                Ok(())
            },
        )
        .await
    }

    async fn set_chat_session_fingerprint(&self, id: Uuid, fingerprint: &str) -> Result<()> {
        let fp = fingerprint.to_string();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(noeud) = Self::noeud_session(w, id)? else {
                    return Ok(());
                };
                let maintenant = Utc::now();
                poser(
                    w,
                    noeud,
                    vec![
                        ("resume_fingerprint", Value::from(fp.clone())),
                        ("updated_at", Value::from(maintenant.to_rfc3339())),
                    ],
                )?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                if let Some(e) = etat.chat.sessions.get_mut(&id) {
                    e.resume_fingerprint = if fp.is_empty() { None } else { Some(fp) };
                    // Written above, so published: `list_chat_sessions` sorts on it.
                    e.session.updated_at = maintenant;
                }
                Ok(())
            },
        )
        .await
    }

    async fn get_chat_session_fingerprint(&self, id: Uuid) -> Result<Option<String>> {
        self.lire(|_, etat| {
            Ok(etat
                .chat
                .sessions
                .get(&id)
                .and_then(|e| e.resume_fingerprint.clone()))
        })
    }

    async fn set_chat_session_shell_moved(&self, id: Uuid) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(noeud) = Self::noeud_session(w, id)? else {
                    return Ok(());
                };
                w.etape()?;
                w.poser(noeud, "shell_moved", Value::from(true));
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                if let Some(e) = etat.chat.sessions.get_mut(&id) {
                    e.shell_moved = Some(true);
                }
                Ok(())
            },
        )
        .await
    }

    async fn get_chat_session_shell_moved(&self, id: Uuid) -> Result<Option<bool>> {
        self.lire(|_, etat| Ok(etat.chat.sessions.get(&id).and_then(|e| e.shell_moved)))
    }

    async fn backfill_chat_session_previews(&self) -> Result<usize> {
        use crate::chat::session_record::title_and_preview;
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let mut a_remplir: Vec<(Uuid, String, String)> = Vec::new();
                {
                    let etat = w.index()?;
                    for (sid, e) in &etat.chat.sessions {
                        if e.session.preview.as_deref().is_some_and(|p| !p.is_empty()) {
                            continue;
                        }
                        let Some(evts) = etat.chat.evenements.get(sid) else {
                            continue;
                        };
                        let Some(premier) = evts
                            .iter()
                            .find(|ev| ev.evenement.event_type == "user_message")
                        else {
                            continue;
                        };
                        if let Ok(data) =
                            serde_json::from_str::<serde_json::Value>(&premier.evenement.data)
                        {
                            if let Some((title, preview)) = data
                                .get("content")
                                .and_then(|v| v.as_str())
                                .and_then(title_and_preview)
                            {
                                a_remplir.push((*sid, title, preview));
                            }
                        }
                    }
                }
                let count = a_remplir.len();
                let mut publiees = Vec::new();
                for (sid, title, preview) in &a_remplir {
                    let Some(ancienne) = Self::entree_session_de(w, *sid)? else {
                        continue;
                    };
                    w.etape()?;
                    w.poser(ancienne.noeud, "title", Value::from(title.clone()));
                    w.poser(ancienne.noeud, "preview", Value::from(preview.clone()));
                    w.poser(
                        ancienne.noeud,
                        "updated_at",
                        Value::from(Utc::now().to_rfc3339()),
                    );
                    let entree = Self::relire_session(w, &ancienne)?;
                    publiees.push(entree);
                }
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                for e in publiees {
                    etat.chat.publier_session(e);
                }
                Ok(count)
            },
        )
        .await
    }

    async fn delete_chat_session(&self, id: Uuid) -> Result<bool> {
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let Some(entree) = Self::entree_session_de(w, id)? else {
                return Ok(false);
            };
            let noeud = entree.noeud;
            let (ancres, restes, enfants) = {
                let etat = w.index()?;
                let idx = &etat.chat;
                let siennes = idx.ancres_par_session.get(&id).into_iter().flatten();
                let siennes = siennes.filter_map(|aid| idx.ancres.get(aid));
                let (mut ancres, mut restes) = (Vec::new(), Vec::new());
                for e in siennes {
                    let cible = e.ancre.target_type.as_str().to_string();
                    ancres.push((e.ancre.id, (cible, e.ancre.target_id.clone())));
                    restes.push(e.noeud);
                }
                let journal = idx.evenements_ancre.get(&id).into_iter().flatten();
                restes.extend(journal.map(|e| e.noeud));
                restes.extend(idx.episodes.get(&id).map(|e| e.noeud));
                let evenements = idx.evenements.get(&id).into_iter().flatten();
                restes.extend(evenements.map(|e| e.noeud));
                let enfants: Vec<Uuid> = idx
                    .enfants_de
                    .get(&id)
                    .into_iter()
                    .flatten()
                    .copied()
                    .collect();
                (ancres, restes, enfants)
            };
            w.verifier_vivants(&[noeud], &format!("suppression de la session {id}"))?;
            // The marker, what the session holds, then the session. Its links go with it,
            // and the SPAWNED_BY edge of its children (DETACH DELETE).
            ecritures(w, |w| {
                w.etape()?;
                w.poser(noeud, SUPPRESSION, Value::from(true));
                for reste in restes {
                    detacher(w, reste)?;
                }
                detacher(w, noeud)
            })?;
            w.rendre_durable()?;
            let mut etat = w.index_mut()?;
            etat.conversations.oublier_session(id);
            let idx = &mut etat.chat;
            for eid in enfants {
                if let Some(mut e) = idx.desinscrire_session(eid) {
                    e.parent = None;
                    idx.inscrire_session(e);
                }
            }
            idx.desinscrire_session(id);
            idx.ancres_par_session.remove(&id);
            // Only THIS session's anchors leave the target pages, by their key.
            for (aid, cible) in ancres {
                idx.ancres.remove(&aid);
                if let Some(s) = idx.ancres_par_cible.get_mut(&cible) {
                    s.remove(&aid);
                    if s.is_empty() {
                        idx.ancres_par_cible.remove(&cible);
                    }
                }
            }
            idx.evenements_ancre.remove(&id);
            idx.oublier_les_tours(id);
            idx.evenements.remove(&id);
            idx.episodes.remove(&id);
            Ok(true)
        })
        .await
    }

    // ------------------------------------------------------------------
    // Anchors
    // ------------------------------------------------------------------

    async fn apply_anchor_op(
        &self,
        session_id: Uuid,
        op: crate::chat::anchor::AnchorOp,
    ) -> Result<crate::chat::anchor::AnchorChange> {
        Ok(self.apply_anchor_op_if(session_id, op, None).await?.change)
    }

    async fn apply_anchor_op_if(
        &self,
        session_id: Uuid,
        op: crate::chat::anchor::AnchorOp,
        if_match: Option<u64>,
    ) -> Result<AnchorSetChange> {
        use crate::chat::anchor::apply_op;
        self.ecrire(
            move || (),
            move |(), w: &mut Ecriture<'_>| {
                let (noeud_session, current) = {
                    let etat = w.index()?;
                    let Some(e) = etat.chat.sessions.get(&session_id) else {
                        return Err(anyhow::Error::new(AnchorError::SessionNotFound(session_id)));
                    };
                    (e.noeud, e.anchor_seq)
                };
                if let Some(expected) = if_match.filter(|v| *v != current) {
                    return Err(anyhow::Error::new(AnchorError::SetVersionConflict {
                        expected,
                        actual: current,
                    }));
                }
                let seq = current + 1;
                let existing: Vec<Anchor> = {
                    let etat = w.index()?;
                    let mut v: Vec<Anchor> = etat
                        .chat
                        .ancres_par_session
                        .get(&session_id)
                        .into_iter()
                        .flatten()
                        .filter_map(|aid| etat.chat.ancres.get(aid).map(|e| e.ancre.clone()))
                        .collect();
                    v.sort_by(|a, b| (a.created_at, a.id).cmp(&(b.created_at, b.id)));
                    v
                };
                let mut change = apply_op(session_id, &existing, op, Utc::now())?;
                if let Some(ev) = change.event.as_mut() {
                    ev.seq = seq;
                }
                // `anchor_seq` FIRST: an interruption leaves a gap in the numbering,
                // never two journal entries with the same `seq` (see module doc).
                if change.event.is_some() {
                    w.etape()?;
                    w.poser(noeud_session, "anchor_seq", Value::from(seq as i64));
                }
                let mut noeud_ancre: Option<NodeId> = None;
                if change.deleted {
                    let cible = w
                        .index()?
                        .chat
                        .ancres
                        .get(&change.anchor.id)
                        .map(|e| e.noeud);
                    if let Some(n) = cible {
                        detacher(w, n)?;
                    }
                } else if change.event.is_some() {
                    let a = &change.anchor;
                    let existant = w.index()?.chat.ancres.get(&a.id).map(|e| e.noeud);
                    let noeud = match existant {
                        Some(n) => {
                            poser(w, n, proprietes_ancre(a))?;
                            n
                        }
                        None => creer_noeud(w, ANCRE, proprietes_ancre(a))?,
                    };
                    noeud_ancre = Some(noeud);
                }
                let mut entree_journal: Option<EntreeEvenementAncre> = None;
                if let Some(ev) = &change.event {
                    let noeud = creer_noeud(w, EVENEMENT_ANCRE, proprietes_evenement_ancre(ev))?;
                    entree_journal = Some(EntreeEvenementAncre {
                        noeud,
                        evenement: ev.clone(),
                    });
                }
                w.rendre_durable()?;
                {
                    let mut etat = w.index_mut()?;
                    let idx = &mut etat.chat;
                    if change.event.is_some() {
                        if let Some(e) = idx.sessions.get_mut(&session_id) {
                            e.anchor_seq = seq;
                        }
                    }
                    // The journal entry is published with the change it records:
                    // `seq` grows under the writer lock, so appending keeps the order.
                    if let Some(entree) = entree_journal {
                        idx.evenements_ancre
                            .entry(session_id)
                            .or_default()
                            .push(entree);
                    }
                    if change.deleted {
                        idx.oublier_l_ancre(&change.anchor);
                    } else if let Some(noeud) = noeud_ancre {
                        let ancre = change.anchor.clone();
                        idx.ancres.insert(
                            ancre.id,
                            EntreeAncre {
                                noeud,
                                ancre: ancre.clone(),
                            },
                        );
                        idx.ancres_par_session
                            .entry(session_id)
                            .or_default()
                            .insert(ancre.id);
                        idx.ancres_par_cible
                            .entry((
                                ancre.target_type.as_str().to_string(),
                                ancre.target_id.clone(),
                            ))
                            .or_default()
                            .insert(ancre.id);
                    }
                }
                let version = if change.event.is_some() { seq } else { current };
                Ok(AnchorSetChange { change, version })
            },
        )
        .await
    }

    async fn get_anchor_set(&self, session_id: Uuid) -> Result<Option<AnchorSet>> {
        self.lire(move |_, etat| {
            let Some(e) = etat.chat.sessions.get(&session_id) else {
                return Ok(None);
            };
            let mut ancres: Vec<Anchor> = etat
                .chat
                .ancres_par_session
                .get(&session_id)
                .into_iter()
                .flatten()
                .filter_map(|aid| etat.chat.ancres.get(aid).map(|e| e.ancre.clone()))
                .collect();
            ancres.sort_by(|a, b| (a.created_at, a.id).cmp(&(b.created_at, b.id)));
            Ok(Some(AnchorSet {
                version: e.anchor_seq,
                anchors: ancres,
            }))
        })
    }

    async fn add_anchor(
        &self,
        session_id: Uuid,
        new: crate::chat::anchor::NewAnchor,
    ) -> Result<crate::chat::anchor::Anchor> {
        Ok(self
            .apply_anchor_op(session_id, crate::chat::anchor::AnchorOp::Add(new))
            .await?
            .anchor)
    }

    async fn promote_anchor_role(
        &self,
        session_id: Uuid,
        anchor_id: Uuid,
        role: AnchorRole,
        expected_version: u64,
        by: AnchorActor,
        actor: &str,
    ) -> Result<Anchor> {
        Ok(self
            .apply_anchor_op(
                session_id,
                AnchorOp::Promote {
                    anchor_id,
                    role,
                    expected_version,
                    by,
                    actor: actor.to_string(),
                },
            )
            .await?
            .anchor)
    }

    async fn demote_anchor_role(
        &self,
        session_id: Uuid,
        anchor_id: Uuid,
        role: AnchorRole,
        expected_version: u64,
        by: AnchorActor,
        actor: &str,
    ) -> Result<Anchor> {
        Ok(self
            .apply_anchor_op(
                session_id,
                AnchorOp::Demote {
                    anchor_id,
                    role,
                    expected_version,
                    by,
                    actor: actor.to_string(),
                },
            )
            .await?
            .anchor)
    }

    async fn remove_anchor(
        &self,
        session_id: Uuid,
        anchor_id: Uuid,
        expected_version: u64,
        by: AnchorActor,
        actor: &str,
    ) -> Result<()> {
        self.apply_anchor_op(
            session_id,
            AnchorOp::Remove {
                anchor_id,
                expected_version,
                by,
                actor: actor.to_string(),
            },
        )
        .await?;
        Ok(())
    }

    async fn set_anchor_state(
        &self,
        session_id: Uuid,
        anchor_id: Uuid,
        state: AnchorState,
        expected_version: Option<u64>,
        by: AnchorActor,
        actor: &str,
    ) -> Result<Anchor> {
        Ok(self
            .apply_anchor_op(
                session_id,
                AnchorOp::SetState {
                    anchor_id,
                    state,
                    expected_version,
                    by,
                    actor: actor.to_string(),
                },
            )
            .await?
            .anchor)
    }

    async fn list_session_anchors(&self, session_id: Uuid) -> Result<Vec<Anchor>> {
        self.lire(move |_, etat| {
            let mut ancres: Vec<Anchor> = etat
                .chat
                .ancres_par_session
                .get(&session_id)
                .into_iter()
                .flatten()
                .filter_map(|aid| etat.chat.ancres.get(aid).map(|e| e.ancre.clone()))
                .collect();
            ancres.sort_by(|a, b| (a.created_at, a.id).cmp(&(b.created_at, b.id)));
            Ok(ancres)
        })
    }

    async fn list_sessions_for_target(
        &self,
        target_type: AnchorTargetType,
        target_id: &str,
        state: Option<AnchorState>,
        limit: usize,
        cursor: Option<&str>,
    ) -> Result<AnchorPage> {
        let limit = limit.clamp(1, 200);
        let tid = target_id.to_string();
        let cur = cursor.map(str::to_string);
        self.lire(move |_, etat| {
            let cle = (target_type.as_str().to_string(), tid);
            let mut items: Vec<Anchor> = etat
                .chat
                .ancres_par_cible
                .get(&cle)
                .into_iter()
                .flatten()
                .filter_map(|aid| etat.chat.ancres.get(aid).map(|e| e.ancre.clone()))
                .filter(|a| state.is_none_or(|s| a.state == s))
                .filter(|a| cur.as_deref().is_none_or(|c| a.id.to_string().as_str() > c))
                .collect();
            items.sort_by(|a, b| a.id.cmp(&b.id));
            let next_cursor = if items.len() > limit {
                items.truncate(limit);
                items.last().map(|a| a.id.to_string())
            } else {
                None
            };
            Ok(AnchorPage { items, next_cursor })
        })
    }

    async fn list_anchor_events(&self, session_id: Uuid) -> Result<Vec<AnchorEvent>> {
        self.lire(move |_, etat| {
            Ok(etat
                .chat
                .evenements_ancre
                .get(&session_id)
                .into_iter()
                .flatten()
                .map(|e| e.evenement.clone())
                .collect())
        })
    }

    async fn create_execution_place_event(&self, event: &ExecutionPlaceEvent) -> Result<()> {
        let e = event.clone();
        self.ecrire(
            move || e,
            move |mut e, w: &mut Ecriture<'_>| {
                creer_noeud(w, LIEU, proprietes_lieu(&e))?;
                w.rendre_durable()?;
                // What is published is what a re-read serves: `at` to the microsecond.
                e.at = parse_ts(&format_lieu_at(e.at))?;
                w.index_mut()?
                    .chat
                    .evenements_lieu
                    .entry(e.task_id)
                    .or_default()
                    .push(EntreeLieu { evenement: e });
                Ok(())
            },
        )
        .await
    }

    async fn list_execution_place_events(&self, task_id: Uuid) -> Result<Vec<ExecutionPlaceEvent>> {
        self.lire(move |_, etat| {
            let mut v: Vec<ExecutionPlaceEvent> = etat
                .chat
                .evenements_lieu
                .get(&task_id)
                .into_iter()
                .flatten()
                .map(|e| e.evenement.clone())
                .collect();
            v.sort_by(|a, b| a.at.cmp(&b.at).then(a.id.cmp(&b.id)));
            Ok(v)
        })
    }

    async fn mark_anchors_dangling(
        &self,
        target_type: AnchorTargetType,
        target_id: &str,
    ) -> Result<usize> {
        use crate::chat::anchor::DANGLING_ACTOR;
        let tt = target_type;
        let tid = target_id.to_string();
        let todo: Vec<(Uuid, Uuid)> = self.lire(move |_, etat| {
            let cle = (tt.as_str().to_string(), tid);
            Ok(etat
                .chat
                .ancres_par_cible
                .get(&cle)
                .into_iter()
                .flatten()
                .filter_map(|aid| {
                    etat.chat
                        .ancres
                        .get(aid)
                        .map(|e| (e.ancre.session_id, e.ancre.id))
                })
                .filter(|(_, aid)| {
                    etat.chat
                        .ancres
                        .get(aid)
                        .is_some_and(|e| e.ancre.state != AnchorState::Dangling)
                })
                .collect())
        })?;
        let mut changed = 0usize;
        for (session_id, anchor_id) in todo {
            let op = AnchorOp::SetState {
                anchor_id,
                state: AnchorState::Dangling,
                expected_version: None,
                by: AnchorActor::System,
                actor: DANGLING_ACTOR.to_string(),
            };
            match self.apply_anchor_op(session_id, op).await {
                Ok(c) if c.event.is_some() => changed += 1,
                Ok(_) => {}
                Err(e) => match e.downcast_ref::<AnchorError>() {
                    Some(AnchorError::NotFound(_) | AnchorError::SessionNotFound(_)) => {}
                    _ => return Err(e),
                },
            }
        }
        Ok(changed)
    }

    // ------------------------------------------------------------------
    // Events
    // ------------------------------------------------------------------

    async fn store_chat_events(
        &self,
        session_id: Uuid,
        events: Vec<ChatEventRecord>,
    ) -> Result<()> {
        if events.is_empty() {
            return Ok(());
        }
        self.ecrire(
            move || events,
            move |events, w: &mut Ecriture<'_>| {
                let existe = w.index()?.chat.sessions.contains_key(&session_id);
                if !existe {
                    return Ok(());
                }
                let mut nouvelles = Vec::with_capacity(events.len());
                for ev in &events {
                    let noeud = creer_noeud(w, EVENEMENT, proprietes_evenement(session_id, ev))?;
                    nouvelles.push(EntreeEvenement {
                        noeud,
                        evenement: ev.clone(),
                        tour: None,
                    });
                }
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                let vec = etat.chat.evenements.entry(session_id).or_default();
                vec.extend(nouvelles);
                vec.sort_by(|a, b| a.evenement.seq.cmp(&b.evenement.seq));
                Ok(())
            },
        )
        .await
    }

    /// The record and its provenance are properties of ONE node, set between the
    /// `BROUILLON` marker and its removal by the same `creer_noeud`, then made durable
    /// by the same `rendre_durable` and indexed by the same step as `store_chat_events`.
    /// An interruption leaves a draft (purged when the store reopens) or the whole line.
    async fn store_attributed_chat_event(
        &self,
        session_id: Uuid,
        event: crate::chat::provenance::AttributedChatEvent,
    ) -> Result<()> {
        self.ecrire(
            move || event,
            move |event, w: &mut Ecriture<'_>| {
                let existe = w.index()?.chat.sessions.contains_key(&session_id);
                if !existe {
                    return Ok(());
                }
                let mut proprietes = proprietes_evenement(session_id, &event.record);
                proprietes.push((
                    crate::chat::provenance::PROVENANCE_ACTOR_KEY,
                    Value::from(event.provenance.actor.to_string()),
                ));
                proprietes.push((
                    crate::chat::provenance::PROVENANCE_VISIBLE_TEXT_KEY,
                    Value::from(event.visible_text.clone()),
                ));
                let noeud = creer_noeud(w, EVENEMENT, proprietes)?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                let vec = etat.chat.evenements.entry(session_id).or_default();
                vec.push(EntreeEvenement {
                    noeud,
                    evenement: event.record,
                    tour: None,
                });
                vec.sort_by(|a, b| a.evenement.seq.cmp(&b.evenement.seq));
                Ok(())
            },
        )
        .await
    }

    /// Private read, scoped to `(session, event)`: the properties are read from the
    /// node itself, never from the indexed record, so the ordinary readers stay blind.
    /// Two lines of the pair are ambiguous and refused; the decoding is the shared one
    /// (`decode_stored_provenance`: absent, valid, or refused).
    async fn get_chat_event_provenance(
        &self,
        session_id: Uuid,
        event_id: Uuid,
    ) -> Result<Option<crate::chat::provenance::StoredProvenance>> {
        use crate::chat::provenance::{
            decode_stored_provenance, RawProp, PROVENANCE_ACTOR_KEY, PROVENANCE_VISIBLE_TEXT_KEY,
        };
        self.lire(move |db, etat| {
            let lignes: Vec<&EntreeEvenement> = etat
                .chat
                .evenements
                .get(&session_id)
                .into_iter()
                .flatten()
                .filter(|e| e.evenement.id == event_id)
                .collect();
            let entree = match lignes.as_slice() {
                [] => return Ok(None),
                [entree] => *entree,
                _ => {
                    return Err(anyhow!(
                        "{} lignes portent l'événement {event_id} de la session {session_id} : ambigu, refusé",
                        lignes.len()
                    ))
                }
            };
            let n = db.get_node(entree.noeud).ok_or_else(|| {
                anyhow!("nœud indexé {:?} mais absent de la base", entree.noeud)
            })?;
            let brut = |cle: &str| match n.get_property(cle) {
                None | Some(Value::Null) => RawProp::Absent,
                Some(v) => v
                    .as_str()
                    .map(|s| RawProp::Text(s.to_string()))
                    .unwrap_or(RawProp::NotText),
            };
            decode_stored_provenance(
                &entree.evenement.event_type,
                brut(PROVENANCE_ACTOR_KEY),
                brut(PROVENANCE_VISIBLE_TEXT_KEY),
            )
        })
    }

    async fn get_chat_events(
        &self,
        session_id: Uuid,
        after_seq: i64,
        limit: i64,
    ) -> Result<Vec<ChatEventRecord>> {
        self.lire(move |_, etat| {
            let mut v: Vec<ChatEventRecord> = etat
                .chat
                .evenements
                .get(&session_id)
                .into_iter()
                .flatten()
                .filter(|e| e.evenement.seq > after_seq)
                .map(|e| e.evenement.clone())
                .collect();
            v.sort_by(|a, b| a.seq.cmp(&b.seq));
            // `LIMIT 0` is no row, as on Neo4j (a negative limit too: see module doc).
            v.truncate(usize::try_from(limit).unwrap_or(0));
            Ok(v)
        })
    }

    async fn get_chat_events_paginated(
        &self,
        session_id: Uuid,
        offset: i64,
        limit: i64,
    ) -> Result<Vec<ChatEventRecord>> {
        self.lire(move |_, etat| {
            let mut v: Vec<ChatEventRecord> = etat
                .chat
                .evenements
                .get(&session_id)
                .into_iter()
                .flatten()
                .map(|e| e.evenement.clone())
                .collect();
            v.sort_by(|a, b| a.seq.cmp(&b.seq));
            let o = offset.max(0) as usize;
            let l = limit.max(0) as usize;
            Ok(v.into_iter().skip(o).take(l).collect())
        })
    }

    async fn count_chat_events(&self, session_id: Uuid) -> Result<i64> {
        self.lire(|_, etat| {
            Ok(etat
                .chat
                .evenements
                .get(&session_id)
                .map(|v| v.len() as i64)
                .unwrap_or(0))
        })
    }

    async fn get_attention_events(&self, session_ids: &[Uuid]) -> Result<Vec<ChatEventRecord>> {
        let ids: HashSet<Uuid> = session_ids.iter().copied().collect();
        const TYPES: [&str; 5] = [
            "permission_request",
            "permission_decision",
            "ask_user_question",
            "user_message",
            "session_error",
        ];
        self.lire(move |_, etat| {
            let mut v: Vec<ChatEventRecord> = Vec::new();
            for sid in &ids {
                if let Some(evts) = etat.chat.evenements.get(sid) {
                    for e in evts {
                        if TYPES.contains(&e.evenement.event_type.as_str()) {
                            let mut ev = e.evenement.clone();
                            if ev.event_type == "user_message" {
                                ev.data = String::new();
                            }
                            v.push(ev);
                        }
                    }
                }
            }
            v.sort_by(|a, b| (a.session_id, a.seq).cmp(&(b.session_id, b.seq)));
            Ok(v)
        })
    }

    async fn get_latest_chat_event_seq(&self, session_id: Uuid) -> Result<i64> {
        self.lire(|_, etat| {
            Ok(etat
                .chat
                .evenements
                .get(&session_id)
                .into_iter()
                .flatten()
                .map(|e| e.evenement.seq)
                .max()
                .unwrap_or(0))
        })
    }

    async fn delete_chat_events(&self, session_id: Uuid) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let noeuds: Vec<NodeId> = w
                    .index()?
                    .chat
                    .evenements
                    .get(&session_id)
                    .into_iter()
                    .flatten()
                    .map(|e| e.noeud)
                    .collect();
                for n in noeuds {
                    detacher(w, n)?;
                }
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                etat.chat.oublier_les_tours(session_id);
                etat.chat.evenements.remove(&session_id);
                Ok(())
            },
        )
        .await
    }

    // ------------------------------------------------------------------
    // Episodes
    // ------------------------------------------------------------------

    async fn save_session_episode(&self, episode: &Episode) -> Result<bool> {
        let Some(session) = episode.session.as_ref() else {
            return Ok(false);
        };
        let mut sans_vecteur = episode.clone();
        let vecteur = sans_vecteur.embedding.take().filter(|v| !v.is_empty());
        let vecteur = vecteur.map(|v| Embedding::nouveau(v.into())).transpose();
        let vecteur = vecteur.with_context(|| format!("épisode {}", episode.id))?;
        let payload = serde_json::to_string(&sans_vecteur)?;
        let sid = session.session_id;
        let pid = episode.project_id;
        let at = episode.collected_at;
        let eid = episode.id;
        let ecrit = self.ecrire(
            move || (),
            move |(), w: &mut Ecriture<'_>| {
                let existe = w.index()?.chat.sessions.contains_key(&sid);
                if !existe {
                    return Ok(false);
                }
                let tenu = w.index()?.chat.episodes.get(&sid).cloned();
                let mut proprietes = vec![
                    ("id", Value::from(eid.to_string())),
                    ("project_id", Value::from(pid.to_string())),
                    ("collected_at", Value::from(at.to_rfc3339())),
                    ("session_id", Value::from(sid.to_string())),
                    ("payload", Value::from(payload)),
                ];
                // Without a new one it keeps the one that it had, as on Neo4j.
                let bloc = vecteur.as_ref().map(|v| v.bloc(String::new()));
                proprietes.extend(bloc.map(|bloc| (BLOC_EPISODE, bloc)));
                let vecteur = match (vecteur, &tenu) {
                    (Some(vecteur), _) => VecteurStocke::Present(vecteur),
                    (None, Some(tenu)) => tenu.vecteur.clone(),
                    (None, None) => VecteurStocke::Absent,
                };
                let existant = tenu.map(|e| e.noeud);
                let noeud = match existant {
                    Some(n) => {
                        poser(w, n, proprietes)?;
                        n
                    }
                    None => creer_noeud(w, EPISODE, proprietes)?,
                };
                w.rendre_durable()?;
                // What was written, so what a re-read serves: no vector.
                w.index_mut()?.chat.episodes.insert(
                    sid,
                    EntreeEpisode {
                        noeud,
                        projet: pid,
                        episode: sans_vecteur,
                        vecteur,
                    },
                );
                Ok(true)
            },
        );
        if !ecrit.await? {
            return Ok(false);
        }
        // Whoever lived it: an episode is worth more than the edge that names its agent.
        if let Some(agent) = session.agent_id {
            if let Err(e) = self.ensure_agent(agent, None).await {
                tracing::warn!(error = %e, "le nœud de l'agent d'un épisode n'a pas pu être écrit");
            }
            if let Err(e) = self.link_agent_lived(agent, eid).await {
                tracing::warn!(error = %e, "l'épisode n'a pas pu être donné à son agent");
            }
        }
        Ok(true)
    }

    async fn list_session_episodes(&self, project_id: Uuid, limit: usize) -> Result<Vec<Episode>> {
        self.lire(move |_, etat| {
            let mut v: Vec<Episode> = etat
                .chat
                .episodes
                .values()
                .filter(|e| e.projet == project_id)
                .map(|e| e.episode.clone())
                .collect();
            v.sort_by(|a, b| b.collected_at.cmp(&a.collected_at).then(b.id.cmp(&a.id)));
            v.truncate(limit);
            Ok(v)
        })
    }

    async fn agent_identity_namespace(&self) -> Result<Uuid> {
        if let Some(ns) = self.lire(|_, etat| Ok(etat.chat.racine_agent))? {
            return Ok(ns);
        }
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                if let Some(ns) = w.index()?.chat.racine_agent {
                    return Ok(ns);
                }
                let ns = Uuid::new_v4();
                // A draft until its namespace is written: an interruption never
                // leaves a root that reads as absent and makes the next call create
                // a second one.
                let noeud = creer_noeud(
                    w,
                    RACINE_AGENT,
                    vec![
                        ("key", Value::from("root")),
                        ("namespace", Value::from(ns.to_string())),
                    ],
                )?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                etat.chat.racine_agent = Some(ns);
                etat.chat.noeud_racine_agent = Some(noeud);
                Ok(ns)
            },
        )
        .await
    }

    // ------------------------------------------------------------------
    // Segments
    // ------------------------------------------------------------------

    async fn put_segments(&self, conversation: &str, segments: &[Segment]) -> Result<()> {
        let conversation = conversation.to_string();
        let segments = segments.to_vec();
        self.ecrire(
            move || (),
            move |(), w: &mut Ecriture<'_>| {
                let mut ecrites: Vec<(String, NodeId, Segment)> = Vec::new();
                for segment in &segments {
                    let json = serde_json::to_string(segment)?;
                    let id = segment.id.as_str().to_string();
                    let existant = w
                        .index()?
                        .chat
                        .segments
                        .get(&conversation)
                        .and_then(|m| m.get(&id).map(|e| e.noeud));
                    let proprietes = vec![
                        ("conversation", Value::from(conversation.clone())),
                        ("id", Value::from(id.clone())),
                        ("dimension", Value::from(segment.dimension.as_str())),
                        ("start_turn", Value::from(i64::from(segment.start_turn))),
                        ("json", Value::from(json)),
                    ];
                    let noeud = match existant {
                        Some(n) => {
                            poser(w, n, proprietes)?;
                            n
                        }
                        None => creer_noeud(w, SEGMENT, proprietes)?,
                    };
                    ecrites.push((id, noeud, segment.clone()));
                }
                // prune what the conversation no longer has
                let ids: HashSet<String> =
                    segments.iter().map(|s| s.id.as_str().to_string()).collect();
                let a_supprimer: Vec<NodeId> = w
                    .index()?
                    .chat
                    .segments
                    .get(&conversation)
                    .into_iter()
                    .flat_map(|m| m.iter())
                    .filter(|(id, _)| !ids.contains(*id))
                    .map(|(_, e)| e.noeud)
                    .collect();
                // The unreadable nodes of the conversation go too: `put` replaces the
                // set, and these were in it (healed, as Neo4j's MERGE would).
                let illisibles: Vec<NodeId> = w
                    .index()?
                    .chat
                    .segments_illisibles
                    .get(&conversation)
                    .cloned()
                    .unwrap_or_default();
                let a_supprimer: Vec<NodeId> = a_supprimer.into_iter().chain(illisibles).collect();
                for n in a_supprimer {
                    detacher(w, n)?;
                }
                w.rendre_durable()?;
                let carte: BTreeMap<String, EntreeSegment> = ecrites
                    .into_iter()
                    .map(|(id, noeud, segment)| (id, EntreeSegment { noeud, segment }))
                    .collect();
                let mut etat = w.index_mut()?;
                etat.chat.segments_illisibles.remove(&conversation);
                etat.chat.segments.insert(conversation, carte);
                Ok(())
            },
        )
        .await
    }

    async fn get_segments(&self, conversation: &str) -> Result<Vec<Segment>> {
        let c = conversation.to_string();
        self.lire(move |_, etat| {
            if let Some(n) = etat.chat.segments_illisibles.get(&c) {
                bail!(
                    "conversation {c} : {} segment(s) illisible(s) en quarantaine ; un historique \
                     tronqué n'est jamais servi",
                    n.len()
                );
            }
            let mut v: Vec<Segment> = etat
                .chat
                .segments
                .get(&c)
                .into_iter()
                .flat_map(|m| m.values())
                .map(|e| e.segment.clone())
                .collect();
            v.sort_by(|a, b| (a.dimension, a.start_turn).cmp(&(b.dimension, b.start_turn)));
            Ok(v)
        })
    }

    async fn put_boundaries(&self, conversation: &str, boundaries: &[Boundary]) -> Result<()> {
        let conversation = conversation.to_string();
        let boundaries = boundaries.to_vec();
        self.ecrire(
            move || (),
            move |(), w: &mut Ecriture<'_>| {
                let mut ecrites: Vec<(String, NodeId, Boundary)> = Vec::new();
                for frontiere in &boundaries {
                    let json = serde_json::to_string(frontiere)?;
                    let cle = format!("{}#{}", frontiere.dimension.as_str(), frontiere.at_turn);
                    let existant = w
                        .index()?
                        .chat
                        .frontieres
                        .get(&conversation)
                        .and_then(|m| m.get(&cle).map(|e| e.noeud));
                    let proprietes = vec![
                        ("conversation", Value::from(conversation.clone())),
                        ("dimension", Value::from(frontiere.dimension.as_str())),
                        ("at_turn", Value::from(i64::from(frontiere.at_turn))),
                        ("from", Value::from(frontiere.from.as_str().to_string())),
                        ("to", Value::from(frontiere.to.as_str().to_string())),
                        ("json", Value::from(json)),
                    ];
                    let noeud = match existant {
                        Some(n) => {
                            poser(w, n, proprietes)?;
                            n
                        }
                        None => creer_noeud(w, FRONTIERE, proprietes)?,
                    };
                    ecrites.push((cle, noeud, frontiere.clone()));
                }
                let keys: HashSet<String> = boundaries
                    .iter()
                    .map(|b| format!("{}#{}", b.dimension.as_str(), b.at_turn))
                    .collect();
                let a_supprimer: Vec<NodeId> = w
                    .index()?
                    .chat
                    .frontieres
                    .get(&conversation)
                    .into_iter()
                    .flat_map(|m| m.iter())
                    .filter(|(k, _)| !keys.contains(*k))
                    .map(|(_, e)| e.noeud)
                    .collect();
                let illisibles: Vec<NodeId> = w
                    .index()?
                    .chat
                    .frontieres_illisibles
                    .get(&conversation)
                    .cloned()
                    .unwrap_or_default();
                let a_supprimer: Vec<NodeId> = a_supprimer.into_iter().chain(illisibles).collect();
                for n in a_supprimer {
                    detacher(w, n)?;
                }
                w.rendre_durable()?;
                let carte: BTreeMap<String, EntreeFrontiere> = ecrites
                    .into_iter()
                    .map(|(cle, noeud, frontiere)| (cle, EntreeFrontiere { noeud, frontiere }))
                    .collect();
                let mut etat = w.index_mut()?;
                etat.chat.frontieres_illisibles.remove(&conversation);
                etat.chat.frontieres.insert(conversation, carte);
                Ok(())
            },
        )
        .await
    }

    async fn get_boundaries(&self, conversation: &str) -> Result<Vec<Boundary>> {
        let c = conversation.to_string();
        self.lire(move |_, etat| {
            if let Some(n) = etat.chat.frontieres_illisibles.get(&c) {
                bail!(
                    "conversation {c} : {} frontière(s) illisible(s) en quarantaine ; une liste \
                     tronquée n'est jamais servie",
                    n.len()
                );
            }
            let mut v: Vec<Boundary> = etat
                .chat
                .frontieres
                .get(&c)
                .into_iter()
                .flat_map(|m| m.values())
                .map(|e| e.frontiere.clone())
                .collect();
            v.sort_by(|a, b| (a.at_turn, a.dimension).cmp(&(b.at_turn, b.dimension)));
            Ok(v)
        })
    }

    // ------------------------------------------------------------------
    // What links a session to the work (`conversations.rs`)
    // ------------------------------------------------------------------

    async fn link_session_to_run(
        &self,
        session_id: &str,
        run_id: Uuid,
        plan_id: Option<Uuid>,
        task_id: Option<Uuid>,
    ) -> Result<bool> {
        self.lier_au_run(session_id, run_id, plan_id, task_id).await
    }

    async fn create_associated_with(
        &self,
        session_id: Uuid,
        entity_type: &str,
        entity_id: Uuid,
        source: &str,
    ) -> Result<bool> {
        self.associer(session_id, entity_type, entity_id, source)
            .await
    }

    async fn get_session_links(&self, session_id: Uuid) -> Result<LinkedSessionInfo> {
        self.liens_de_session(session_id)
    }

    async fn get_session_links_batch(
        &self,
        session_ids: &[Uuid],
    ) -> Result<HashMap<Uuid, LinkedSessionInfo>> {
        self.liens_des_sessions(session_ids)
    }

    async fn get_session_link_rows(&self, session_ids: &[Uuid]) -> Result<Vec<SessionLinkRow>> {
        self.lignes_de_liens(session_ids)
    }

    async fn get_sessions_for_plan(&self, plan_id: Uuid) -> Result<Vec<SessionWithLinks>> {
        self.sessions_du_plan(plan_id)
    }

    async fn get_sessions_for_task(&self, task_id: Uuid) -> Result<Vec<SessionWithLinks>> {
        self.sessions_de_la_tache(task_id)
    }

    async fn get_task_plan_id(&self, task_id: Uuid) -> Result<Option<Uuid>> {
        self.plan_de_la_tache(task_id)
    }

    async fn get_plans_task_graph(&self, plan_ids: &[Uuid]) -> Result<PlansTaskGraph> {
        self.graphe_des_plans(plan_ids)
    }

    async fn add_discussed(
        &self,
        session_id: Uuid,
        entities: &[(String, String)],
    ) -> Result<usize> {
        self.discuter(session_id, entities).await
    }

    async fn get_session_entities(
        &self,
        session_id: Uuid,
        project_id: Option<Uuid>,
    ) -> Result<Vec<DiscussedEntity>> {
        self.entites_discutees(session_id, project_id).await
    }

    async fn get_discussed_co_changers(
        &self,
        project_id: Uuid,
        max_sessions: i64,
        max_results: i64,
    ) -> Result<Vec<CoChanger>> {
        self.changent_avec_les_discussions(project_id, max_sessions, max_results)
            .await
    }

    async fn backfill_discussed(&self) -> Result<(usize, usize, usize)> {
        self.relire_les_discussions().await
    }

    // ------------------------------------------------------------------
    // Sweeps, never run at startup
    // ------------------------------------------------------------------

    async fn backfill_project_anchors(&self) -> Result<BackfillReport> {
        let par_projet: Vec<(Option<ProjectNode>, Vec<Uuid>)> = self.lire(|_, etat| {
            let siennes = etat.chat.par_projet.iter().map(|(slug, siennes)| {
                let projet = etat.projets.id_du_slug(slug);
                let projet = projet.and_then(|id| etat.projets.projet(id));
                let siennes = siennes.iter().map(|Reverse((_, id))| *id);
                (projet.cloned(), siennes.collect())
            });
            Ok(siennes.collect())
        })?;
        let mut rapport = BackfillReport::default();
        for (projet, sessions) in par_projet {
            let Some(projet) = projet else {
                rapport.skipped_unresolved += sessions.len();
                continue;
            };
            for session in sessions {
                let ancre = AnchorOp::Add(anchor::backfill_new_anchor(&projet));
                rapport.count(self.apply_anchor_op(session, ancre).await)?;
            }
        }
        Ok(rapport)
    }

    async fn backfill_spawned_by_edges(&self) -> Result<usize> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let sans_lien: Vec<(Uuid, NodeId, (Uuid, NodeId))> = {
                    let etat = w.index()?;
                    let sessions = etat.chat.sessions.values();
                    let sans_lien = sessions.filter(|e| e.parent.is_none());
                    let sans_lien = sans_lien.filter_map(|e| {
                        let parent = etat.chat.parent_dit(&e.session)?;
                        Some((e.session.id, e.noeud, parent))
                    });
                    sans_lien.collect()
                };
                let mut liees = Vec::with_capacity(sans_lien.len());
                ecritures(w, |w| {
                    for (id, noeud, parent) in sans_lien {
                        w.etape()?;
                        liees.push((id, relier_au_parent(w, noeud, parent)?));
                    }
                    Ok(())
                })?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                let nombre = liees.len();
                for (id, parentage) in liees {
                    if let Some(mut e) = etat.chat.desinscrire_session(id) {
                        e.parent = Some(parentage);
                        etat.chat.inscrire_session(e);
                    }
                }
                Ok(nombre)
            },
        )
        .await
    }

    async fn revert_inferred_anchors(&self) -> Result<usize> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                // What the sweep added and nobody touched since: the anchor, unless a revert that was
                // cut took it already, and the journal entry that says it.
                let mut inferees: Vec<(Option<(NodeId, Anchor)>, NodeId, AnchorEvent)> = Vec::new();
                {
                    let etat = w.index()?;
                    for journal in etat.chat.evenements_ancre.values() {
                        for entree in journal {
                            let ajout = &entree.evenement;
                            let par_le_balayage = ajout.actor == anchor::BACKFILL_ACTOR;
                            if ajout.kind != AnchorEventKind::Added || !par_le_balayage {
                                continue;
                            }
                            let ancre = etat.chat.ancres.get(&ajout.anchor_id);
                            let intacte = match ancre {
                                Some(a) => {
                                    anchor::is_revertible_backfill(&a.ancre, Some(&ajout.actor))
                                }
                                None => {
                                    let suite = journal.iter().map(|e| &e.evenement);
                                    let mut suite =
                                        suite.filter(|e| e.anchor_id == ajout.anchor_id);
                                    suite.all(|e| e.id == ajout.id)
                                }
                            };
                            if intacte {
                                let ancre = ancre.map(|a| (a.noeud, a.ancre.clone()));
                                inferees.push((ancre, entree.noeud, ajout.clone()));
                            }
                        }
                    }
                }
                ecritures(w, |w| {
                    for (ancre, entree, _) in &inferees {
                        if let Some((noeud, _)) = ancre {
                            detacher(w, *noeud)?;
                        }
                        detacher(w, *entree)?;
                    }
                    Ok(())
                })?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                let mut retirees = 0;
                for (ancre, _, ajout) in inferees {
                    if let Some((_, ancre)) = ancre {
                        etat.chat.oublier_l_ancre(&ancre);
                        retirees += 1;
                    }
                    let journal = etat.chat.evenements_ancre.get_mut(&ajout.session_id);
                    if let Some(journal) = journal {
                        journal.retain(|e| e.evenement.id != ajout.id);
                    }
                }
                Ok(retirees)
            },
        )
        .await
    }

    async fn search_episodes_by_embedding(
        &self,
        project_id: Uuid,
        embedding: &[f32],
        limit: usize,
    ) -> Result<Vec<(Episode, f64)>> {
        if embedding.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let vecteur = Embedding::nouveau(embedding.into())?;
        self.lire(move |_, etat| {
            let mut scores = Vec::new();
            for (session, e) in &etat.chat.episodes {
                if e.projet != project_id {
                    continue;
                }
                let sien = e.vecteur.lu(|| format!("l'épisode {}", e.episode.id))?;
                let score = sien.and_then(|sien| sien.score(&vecteur));
                scores.extend(score.map(|score| ((e.episode.id, *session), score)));
            }
            let proches = plus_proches(scores, limit).into_iter();
            let montrer = |((_, session), score): ((Uuid, Uuid), f64)| {
                (etat.chat.episodes[&session].episode.clone(), score)
            };
            Ok(proches.map(montrer).collect())
        })
    }
}

#[cfg(test)]
mod tests {
    //! Each test names the finding of the post-merge review of #1193 it proves
    //! (B = blocking, C = to fix, M = minor).
    use super::*;

    /// Témoin du préfiltre : un type INDÉTERMINÉ doit conserver le lien que
    /// `get_edge` rendrait encore. Avec l'ancien `None => continue`, cette
    /// assertion aurait été fausse (None était écarté) — le test aurait échoué.
    #[test]
    fn un_type_indetermine_ne_perd_pas_un_lien_que_get_edge_rendrait() {
        assert!(
            !ecarte_avant_hydratation(None),
            "un type indetermine doit suivre le chemin historique, pas etre ecarte"
        );
        assert!(
            !ecarte_avant_hydratation(Some(ARETE_SPAWNED)),
            "le type attendu suit le chemin historique, inchange"
        );
        assert!(
            ecarte_avant_hydratation(Some("CONTAINS")),
            "un type connu different est ecarte avant hydratation"
        );
    }
    use crate::chat::anchor::NewAnchor;
    use crate::chat::provider::cognitive::segment::{
        Dimension, Fingerprint, Observation, SegmentPolicy, Segmenter,
    };
    use crate::chat::types::SpawnedBy;
    use crate::episodes::models::{
        FeedbackType, Outcome, Process, SessionTrace, Stimulus, StimulusTrigger, Validation,
    };
    use crate::obrain::{Creation, Interruption};
    use std::path::Path;

    fn session(id: Uuid) -> ChatSessionNode {
        let now = Utc::now();
        ChatSessionNode {
            effort: None,
            effort_applied: None,
            id,
            cli_session_id: None,
            project_slug: Some("p".to_string()),
            workspace_slug: None,
            cwd: "/tmp".to_string(),
            title: None,
            model: "sonnet".to_string(),
            created_at: now,
            updated_at: now,
            message_count: 0,
            total_cost_usd: None,
            conversation_id: None,
            preview: None,
            permission_mode: None,
            add_dirs: None,
            spawned_by: None,
            provider_id: None,
            routed_by: None,
            routing_mode: None,
            routing_pool: None,
            capabilities: None,
            engine: None,
            resume_token: None,
            execution_place: ExecutionPlace::Project,
            project_inferred: false,
            access: SessionAccess::Normal,
            owner: None,
            file_scope_lifted: false,
            mirror_of: None,
        }
    }

    fn enfant_de(id: Uuid, parent: Uuid, created_at: DateTime<Utc>) -> ChatSessionNode {
        let mut s = session(id);
        s.created_at = created_at;
        s.spawned_by = Some(
            SpawnedBy::Conversation {
                parent_session_id: parent,
                tool_use_id: None,
            }
            .to_json_string(),
        );
        s
    }

    fn ouvrir(chemin: &Path) -> ObrainGraphStore {
        ObrainGraphStore::open(chemin, Creation::Permise).unwrap()
    }

    fn ancre(cible: &str) -> NewAnchor {
        NewAnchor::new(
            AnchorTargetType::File,
            cible,
            [AnchorRole::Focus],
            AnchorActor::User,
            "moi",
        )
    }

    fn evenement(session_id: Uuid, seq: i64) -> ChatEventRecord {
        ChatEventRecord {
            id: Uuid::new_v4(),
            session_id,
            seq,
            event_type: "user_message".to_string(),
            data: r#"{"content":"bonjour"}"#.to_string(),
            created_at: Utc::now(),
        }
    }

    fn noeuds(store: &ObrainGraphStore, etiquette: &str) -> usize {
        store.interne.db.store().nodes_by_label(etiquette).len()
    }

    fn segmentation() -> Segmenter {
        let obs = |turn: u32, id: &str| Observation {
            turn,
            prints: [(Dimension::Harness, Fingerprint::new([id]))]
                .into_iter()
                .collect(),
        };
        Segmenter::replay(
            SegmentPolicy::default(),
            7,
            &[obs(0, "deepseek"), obs(1, "claude-code")],
        )
        .unwrap()
    }

    /// B1: deleting a session takes ITS anchors out of the target pages, and
    /// only them.
    #[tokio::test]
    async fn b1_supprimer_une_session_garde_les_ancres_des_autres_sur_la_cible() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let (a, b) = (Uuid::new_v4(), Uuid::new_v4());
        for id in [a, b] {
            store.create_chat_session(&session(id)).await.unwrap();
            store.add_anchor(id, ancre("src/main.rs")).await.unwrap();
        }
        assert!(store.delete_chat_session(b).await.unwrap());
        let page = store
            .list_sessions_for_target(AnchorTargetType::File, "src/main.rs", None, 50, None)
            .await
            .unwrap();
        let sessions: Vec<Uuid> = page.items.iter().map(|x| x.session_id).collect();
        assert_eq!(sessions, vec![a]);
        // The deleted session's anchors left the index, not only its pages.
        assert_eq!(store.interne.etat.read().unwrap().chat.ancres.len(), 1);
        assert_eq!(
            store
                .mark_anchors_dangling(AnchorTargetType::File, "src/main.rs")
                .await
                .unwrap(),
            1
        );
    }

    /// B2: the anchor journal is served as soon as the change it records.
    #[tokio::test]
    async fn b2_journal_d_ancre_lu_sans_reouverture() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let s = Uuid::new_v4();
        store.create_chat_session(&session(s)).await.unwrap();
        let a = store.add_anchor(s, ancre("src/lib.rs")).await.unwrap();
        let journal = store.list_anchor_events(s).await.unwrap();
        assert_eq!(journal.len(), 1);
        assert_eq!(
            (journal[0].seq, journal[0].anchor_id, journal[0].kind),
            (1, a.id, AnchorEventKind::Added)
        );
        store
            .set_anchor_state(
                s,
                a.id,
                AnchorState::Dangling,
                None,
                AnchorActor::User,
                "moi",
            )
            .await
            .unwrap();
        let seqs: Vec<u64> = store
            .list_anchor_events(s)
            .await
            .unwrap()
            .iter()
            .map(|e| e.seq)
            .collect();
        assert_eq!(seqs, vec![1, 2]);
    }

    /// B2: the journal of a deleted session is deleted with it (on disk too).
    #[tokio::test]
    async fn b2_journal_d_ancre_supprime_avec_sa_session_apres_reouverture() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let store = ouvrir(&base);
        let s = Uuid::new_v4();
        store.create_chat_session(&session(s)).await.unwrap();
        store.add_anchor(s, ancre("src/lib.rs")).await.unwrap();
        assert!(store.delete_chat_session(s).await.unwrap());
        assert!(store.list_anchor_events(s).await.unwrap().is_empty());
        store.close().await.unwrap();
        drop(store);
        let store = ouvrir(&base);
        assert!(store.list_anchor_events(s).await.unwrap().is_empty());
        assert_eq!(noeuds(&store, EVENEMENT_ANCRE), 0);
    }

    /// C1: an event whose creation was interrupted is never replayed with
    /// default values; it is absent, or whole.
    #[tokio::test]
    async fn c1_evenement_interrompu_absent_ou_entier() {
        let dir = tempfile::tempdir().unwrap();
        let mut atteints = 0;
        for k in 1..=20 {
            let base = dir.path().join(format!("b{k}"));
            let store = ouvrir(&base);
            let s = Uuid::new_v4();
            store.create_chat_session(&session(s)).await.unwrap();
            store.interrompre_au_prochain(Interruption::AvantEtape(k));
            let issue = store.store_chat_events(s, vec![evenement(s, 1)]).await;
            store.close().await.unwrap();
            drop(store);
            if issue.is_ok() {
                break;
            }
            atteints += 1;
            let store = ouvrir(&base);
            assert!(
                store.rapport_d_ouverture().en_quarantaine.is_empty(),
                "k={k} : {:?}",
                store.rapport_d_ouverture().en_quarantaine
            );
            let evts = store.get_chat_events(s, 0, 10).await.unwrap();
            assert!(
                evts.is_empty() || evts[0].event_type == "user_message",
                "k={k} : {evts:?}"
            );
            assert_eq!(store.count_chat_events(s).await.unwrap(), evts.len() as i64);
            store.close().await.unwrap();
        }
        assert!(atteints >= 7, "{atteints} points atteints");
    }

    fn attribue(
        session_id: Uuid,
        seq: i64,
        actor: Uuid,
        texte: &str,
    ) -> crate::chat::provenance::AttributedChatEvent {
        crate::chat::provenance::AttributedChatEvent::new(
            evenement(session_id, seq),
            crate::chat::provenance::TurnProvenance { actor },
            texte.to_string(),
        )
        .unwrap()
    }

    /// P1: the provenance of an attributed line is private (no ordinary reader carries
    /// it), durable (read back after the store was closed and reopened), scoped to the
    /// `(session, event)` pair, and `None` for a line stored without one (the history).
    #[tokio::test]
    async fn p1_provenance_privee_durable_et_bornee_a_la_session() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let store = ouvrir(&base);
        let s = Uuid::new_v4();
        let autre = Uuid::new_v4();
        let acteur = Uuid::new_v4();
        store.create_chat_session(&session(s)).await.unwrap();
        store.create_chat_session(&session(autre)).await.unwrap();
        let attribuee = attribue(s, 1, acteur, "texte-visible-p1");
        let id_attribuee = attribuee.record.id;
        store
            .store_attributed_chat_event(s, attribuee)
            .await
            .unwrap();
        let historique = evenement(s, 2);
        let id_historique = historique.id;
        store.store_chat_events(s, vec![historique]).await.unwrap();
        store.close().await.unwrap();
        drop(store);

        let store = ouvrir(&base);
        assert!(store.rapport_d_ouverture().en_quarantaine.is_empty());
        let lue = store
            .get_chat_event_provenance(s, id_attribuee)
            .await
            .unwrap()
            .expect("the provenance survives the reopening");
        assert_eq!(lue.provenance.actor, acteur);
        assert_eq!(lue.visible_text, "texte-visible-p1");
        assert!(
            store
                .get_chat_event_provenance(s, id_historique)
                .await
                .unwrap()
                .is_none(),
            "a line stored without provenance reads back None"
        );
        assert!(
            store
                .get_chat_event_provenance(autre, id_attribuee)
                .await
                .unwrap()
                .is_none(),
            "scoped to the session: another session's pair answers None"
        );
        assert!(store
            .get_chat_event_provenance(s, Uuid::new_v4())
            .await
            .unwrap()
            .is_none());
        // No ordinary reader carries it.
        let evts = store.get_chat_events(s, 0, 10).await.unwrap();
        assert_eq!(evts.len(), 2);
        let vu = format!("{evts:?}");
        assert!(!vu.contains("texte-visible-p1"), "{vu}");
        assert!(!vu.contains(&acteur.to_string()), "{vu}");
        store.close().await.unwrap();
    }

    /// P2 — INJECTED interruption then CLEAN close (not a process kill): an attributed line
    /// whose creation stopped before each write step is absent, or whole WITH its
    /// provenance, once the store reopens. The record and the provenance are properties of
    /// one node written under one draft marker. A SIGKILL of the process is T4's witness,
    /// separate from this one.
    #[tokio::test]
    async fn p2_interruption_injectee_puis_close_evenement_attribue_jamais_sans_provenance() {
        let dir = tempfile::tempdir().unwrap();
        let acteur = Uuid::new_v4();
        let mut atteints = 0;
        for k in 1..=30 {
            let base = dir.path().join(format!("p{k}"));
            let store = ouvrir(&base);
            let s = Uuid::new_v4();
            store.create_chat_session(&session(s)).await.unwrap();
            let ev = attribue(s, 1, acteur, "texte-visible-p2");
            let id = ev.record.id;
            store.interrompre_au_prochain(Interruption::AvantEtape(k));
            let issue = store.store_attributed_chat_event(s, ev).await;
            store.close().await.unwrap();
            drop(store);
            if issue.is_ok() {
                break;
            }
            atteints += 1;
            let store = ouvrir(&base);
            assert!(
                store.rapport_d_ouverture().en_quarantaine.is_empty(),
                "k={k} : {:?}",
                store.rapport_d_ouverture().en_quarantaine
            );
            let evts = store.get_chat_events(s, 0, 10).await.unwrap();
            assert!(evts.len() <= 1, "k={k} : {evts:?}");
            if let Some(e) = evts.first() {
                assert_eq!(e.id, id, "k={k}");
                let lue = store.get_chat_event_provenance(s, id).await.unwrap();
                assert_eq!(
                    lue.map(|p| (p.provenance.actor, p.visible_text)),
                    Some((acteur, "texte-visible-p2".to_string())),
                    "k={k} : a visible line without its provenance"
                );
            }
            store.close().await.unwrap();
        }
        assert!(atteints >= 9, "{atteints} points atteints");
    }

    /// P3: two lines of the same `(session, event id)` make the private read ambiguous:
    /// refused, never one of them picked.
    #[tokio::test]
    async fn p3_deux_lignes_du_meme_evenement_refusees_comme_ambigues() {
        let dir = tempfile::tempdir().unwrap();
        let store = ouvrir(&dir.path().join("base"));
        let s = Uuid::new_v4();
        store.create_chat_session(&session(s)).await.unwrap();
        let premiere = attribue(s, 1, Uuid::new_v4(), "a");
        let id = premiere.record.id;
        let mut seconde = attribue(s, 2, Uuid::new_v4(), "b");
        seconde.record.id = id;
        store
            .store_attributed_chat_event(s, premiere)
            .await
            .unwrap();
        store.store_attributed_chat_event(s, seconde).await.unwrap();
        assert!(store.get_chat_event_provenance(s, id).await.is_err());
        store.close().await.unwrap();
    }

    /// P4: deleting the events of a session deletes their provenance with their nodes,
    /// now and after the store reopens.
    #[tokio::test]
    async fn p4_suppression_des_evenements_emporte_la_provenance() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let store = ouvrir(&base);
        let s = Uuid::new_v4();
        store.create_chat_session(&session(s)).await.unwrap();
        let ev = attribue(s, 1, Uuid::new_v4(), "a");
        let id = ev.record.id;
        store.store_attributed_chat_event(s, ev).await.unwrap();
        assert!(store
            .get_chat_event_provenance(s, id)
            .await
            .unwrap()
            .is_some());
        store.delete_chat_events(s).await.unwrap();
        assert!(store
            .get_chat_event_provenance(s, id)
            .await
            .unwrap()
            .is_none());
        store.close().await.unwrap();
        drop(store);
        let store = ouvrir(&base);
        assert!(store
            .get_chat_event_provenance(s, id)
            .await
            .unwrap()
            .is_none());
        store.close().await.unwrap();
    }

    /// P5: an attachment-only turn has an authentically empty typed text: it reads back
    /// `Some("")` after reopening, distinct from a historical line (`None`).
    #[tokio::test]
    async fn p5_texte_tape_vide_relu_vide_distinct_de_l_historique() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let store = ouvrir(&base);
        let s = Uuid::new_v4();
        store.create_chat_session(&session(s)).await.unwrap();
        let ev = attribue(s, 1, Uuid::new_v4(), "");
        let id = ev.record.id;
        store.store_attributed_chat_event(s, ev).await.unwrap();
        store.close().await.unwrap();
        drop(store);
        let store = ouvrir(&base);
        let lue = store
            .get_chat_event_provenance(s, id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(lue.visible_text, "");
        store.close().await.unwrap();
    }

    /// C2: a setting whose creation was interrupted never reads back `""`.
    #[tokio::test]
    async fn c2_reglage_interrompu_jamais_lu_vide() {
        let dir = tempfile::tempdir().unwrap();
        let mut atteints = 0;
        for k in 1..=20 {
            let base = dir.path().join(format!("b{k}"));
            let store = ouvrir(&base);
            store.interrompre_au_prochain(Interruption::AvantEtape(k));
            let issue = store.put_llm_setting("global", "cle", "valeur").await;
            store.close().await.unwrap();
            drop(store);
            if issue.is_ok() {
                break;
            }
            atteints += 1;
            let store = ouvrir(&base);
            assert!(
                store.rapport_d_ouverture().en_quarantaine.is_empty(),
                "k={k}"
            );
            let lu = store.get_llm_setting("global", "cle").await.unwrap();
            assert!(
                lu.is_none() || lu.as_deref() == Some("valeur"),
                "k={k} : {lu:?}"
            );
            store.close().await.unwrap();
        }
        assert!(atteints >= 2, "{atteints} points atteints");
    }

    /// C3 (a): a provider change interrupted at any write never leaves the old
    /// resume handles under the new provider; a restore interrupted never leaves
    /// the restored handles under the provider it replaces.
    #[tokio::test]
    async fn c3_changement_de_fournisseur_interrompu_sans_jeton_d_une_autre_famille() {
        let dir = tempfile::tempdir().unwrap();
        let mut ancienne = session(Uuid::new_v4());
        ancienne.provider_id = Some("ancien".to_string());
        ancienne.resume_token = Some("jeton-ancien".to_string());
        ancienne.cli_session_id = Some("cli-ancien".to_string());
        let mut atteints = 0;
        for k in 1..=20 {
            let base = dir.path().join(format!("u{k}"));
            let store = ouvrir(&base);
            store.create_chat_session(&ancienne).await.unwrap();
            store.interrompre_au_prochain(Interruption::AvantEtape(k));
            let issue = store
                .update_chat_session_provider(ancienne.id, "nouveau", "m2", "r", "e")
                .await;
            store.close().await.unwrap();
            drop(store);
            if issue.is_ok() {
                break;
            }
            atteints += 1;
            let store = ouvrir(&base);
            let s = store.get_chat_session(ancienne.id).await.unwrap().unwrap();
            if s.provider_id.as_deref() == Some("nouveau") {
                assert_eq!((s.resume_token, s.cli_session_id), (None, None), "k={k}");
            }
            store.close().await.unwrap();
        }
        assert!(atteints >= 8, "{atteints} points atteints (changement)");
        let mut atteints = 0;
        for k in 1..=20 {
            let base = dir.path().join(format!("r{k}"));
            let store = ouvrir(&base);
            store.create_chat_session(&ancienne).await.unwrap();
            store
                .update_chat_session_provider(ancienne.id, "nouveau", "m2", "r", "e")
                .await
                .unwrap();
            store.interrompre_au_prochain(Interruption::AvantEtape(k));
            let issue = store
                .restore_chat_session_provider(&ancienne, "ancien")
                .await;
            store.close().await.unwrap();
            drop(store);
            if issue.is_ok() {
                break;
            }
            atteints += 1;
            let store = ouvrir(&base);
            let s = store.get_chat_session(ancienne.id).await.unwrap().unwrap();
            if s.resume_token.is_some() || s.cli_session_id.is_some() {
                assert_eq!(s.provider_id.as_deref(), Some("ancien"), "k={k}");
            }
            store.close().await.unwrap();
        }
        assert!(atteints >= 8, "{atteints} points atteints (restauration)");
    }

    /// C3 (b): an anchor operation interrupted at any write never leaves two
    /// journal entries with the same `seq`.
    #[tokio::test]
    async fn c3_operation_d_ancre_interrompue_sans_seq_en_double() {
        let dir = tempfile::tempdir().unwrap();
        let mut atteints = 0;
        for k in 1..=60 {
            let base = dir.path().join(format!("b{k}"));
            let store = ouvrir(&base);
            let s = Uuid::new_v4();
            store.create_chat_session(&session(s)).await.unwrap();
            store.add_anchor(s, ancre("a.rs")).await.unwrap();
            store.interrompre_au_prochain(Interruption::AvantEtape(k));
            let issue = store.add_anchor(s, ancre("b.rs")).await;
            store.close().await.unwrap();
            drop(store);
            if issue.is_ok() {
                break;
            }
            atteints += 1;
            let store = ouvrir(&base);
            assert!(
                store.rapport_d_ouverture().en_quarantaine.is_empty(),
                "k={k} : {:?}",
                store.rapport_d_ouverture().en_quarantaine
            );
            store.add_anchor(s, ancre("c.rs")).await.unwrap();
            let seqs: Vec<u64> = store
                .list_anchor_events(s)
                .await
                .unwrap()
                .iter()
                .map(|e| e.seq)
                .collect();
            let uniques: BTreeSet<u64> = seqs.iter().copied().collect();
            assert_eq!(uniques.len(), seqs.len(), "k={k} : {seqs:?}");
            store.close().await.unwrap();
        }
        assert!(atteints >= 10, "{atteints} points atteints");
    }

    /// C4: an unreadable segment or boundary fails the read of its conversation
    /// (never a shorter history), is quarantined, and a `put` heals it.
    #[tokio::test]
    async fn c4_segment_et_frontiere_illisibles_refusent_la_lecture() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let seg = segmentation();
        let (segments, frontieres) = (seg.segments(), seg.boundaries().to_vec());
        assert!(!frontieres.is_empty());
        let store = ouvrir(&base);
        store.put_segments("conv", &segments).await.unwrap();
        store.put_boundaries("conv", &frontieres).await.unwrap();
        // What a corruption leaves: a node of the conversation whose JSON is unreadable.
        {
            let db = &store.interne.db;
            let n = db.create_node(&[SEGMENT]);
            // hors-poser: test fixture writing a raw node on purpose (hostile or hand-made data)
            db.set_node_property(n, "conversation", Value::from("conv"));
            // hors-poser: test fixture writing a raw node on purpose (hostile or hand-made data)
            db.set_node_property(n, "id", Value::from("abime"));
            // hors-poser: test fixture writing a raw node on purpose (hostile or hand-made data)
            db.set_node_property(n, "json", Value::from("{pas du json"));
            let f = db.create_node(&[FRONTIERE]);
            // hors-poser: test fixture writing a raw node on purpose (hostile or hand-made data)
            db.set_node_property(f, "conversation", Value::from("conv"));
            // hors-poser: test fixture writing a raw node on purpose (hostile or hand-made data)
            db.set_node_property(f, "dimension", Value::from("topic"));
        }
        store.close().await.unwrap();
        drop(store);
        let store = ouvrir(&base);
        let quarantaine = &store.rapport_d_ouverture().en_quarantaine;
        assert!(
            quarantaine
                .iter()
                .any(|q| q.contains("ConversationSegment"))
                && quarantaine
                    .iter()
                    .any(|q| q.contains("ConversationBoundary")),
            "{quarantaine:?}"
        );
        assert!(store.get_segments("conv").await.is_err());
        assert!(store.get_boundaries("conv").await.is_err());
        assert!(store.get_segments("autre").await.unwrap().is_empty());
        // `put` replaces the set: the unreadable nodes go with it.
        store.put_segments("conv", &segments).await.unwrap();
        store.put_boundaries("conv", &frontieres).await.unwrap();
        assert_eq!(store.get_segments("conv").await.unwrap(), segments);
        assert_eq!(store.get_boundaries("conv").await.unwrap(), frontieres);
        store.close().await.unwrap();
        drop(store);
        let store = ouvrir(&base);
        assert!(store.rapport_d_ouverture().en_quarantaine.is_empty());
        assert_eq!(store.get_segments("conv").await.unwrap(), segments);
        assert_eq!(store.get_boundaries("conv").await.unwrap(), frontieres);
    }

    /// P11b sur obrain : le propriétaire s'écrit **une seule fois**, sur une session qui
    /// n'en nomme aucun, et un propriétaire blanc est refusé — c'est une personne, pas une
    /// chaîne. Même règle que le store Neo4j ; le port de #1411 n'avait pas de test.
    #[tokio::test]
    async fn p11b_le_proprietaire_s_ecrit_une_fois_et_jamais_blanc() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let store = ouvrir(&base);
        let s = session(Uuid::new_v4());
        store.create_chat_session(&s).await.unwrap();

        // Une personne reprend une session sans propriétaire : elle devient sienne.
        assert!(
            store
                .update_chat_session_owner(s.id, "alice")
                .await
                .unwrap(),
            "the first person to resume an ownerless session becomes its owner"
        );
        assert_eq!(
            store
                .get_chat_session(s.id)
                .await
                .unwrap()
                .unwrap()
                .owner
                .as_deref(),
            Some("alice")
        );

        // Une seconde ne la lui prend pas en silence.
        assert!(
            !store.update_chat_session_owner(s.id, "bob").await.unwrap(),
            "a session that already names somebody keeps its owner"
        );
        assert_eq!(
            store
                .get_chat_session(s.id)
                .await
                .unwrap()
                .unwrap()
                .owner
                .as_deref(),
            Some("alice")
        );

        // Un propriétaire blanc n'est pas un propriétaire.
        assert!(
            store.update_chat_session_owner(s.id, "   ").await.is_err(),
            "a blank owner is refused, not written"
        );
    }

    /// C5: the `updated_at` a fingerprint write puts on disk is the one served,
    /// before and after a restart.
    #[tokio::test]
    async fn c5_empreinte_publie_le_updated_at_ecrit() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let store = ouvrir(&base);
        let s = session(Uuid::new_v4());
        store.create_chat_session(&s).await.unwrap();
        let avant = store
            .get_chat_session(s.id)
            .await
            .unwrap()
            .unwrap()
            .updated_at;
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        store
            .set_chat_session_fingerprint(s.id, "fp")
            .await
            .unwrap();
        let publie = store
            .get_chat_session(s.id)
            .await
            .unwrap()
            .unwrap()
            .updated_at;
        assert!(publie > avant);
        store.update_chat_session_model(s.id, "opus").await.unwrap();
        let publie = store
            .get_chat_session(s.id)
            .await
            .unwrap()
            .unwrap()
            .updated_at;
        store.close().await.unwrap();
        drop(store);
        let store = ouvrir(&base);
        assert_eq!(
            store
                .get_chat_session(s.id)
                .await
                .unwrap()
                .unwrap()
                .updated_at,
            publie
        );
    }

    /// C6: an empty `routed_by` / `engine` is served `None`, as a re-read does.
    #[tokio::test]
    async fn c6_fournisseur_chaines_vides_servies_none() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let store = ouvrir(&base);
        let s = session(Uuid::new_v4());
        store.create_chat_session(&s).await.unwrap();
        store
            .update_chat_session_provider(s.id, "p", "m", "", "")
            .await
            .unwrap();
        let publie = store.get_chat_session(s.id).await.unwrap().unwrap();
        assert_eq!(
            (publie.routed_by.clone(), publie.engine.clone()),
            (None, None)
        );
        store.close().await.unwrap();
        drop(store);
        let store = ouvrir(&base);
        assert_eq!(store.get_chat_session(s.id).await.unwrap().unwrap(), publie);
    }

    /// C7: the episode served is the one written: without its vector.
    #[tokio::test]
    async fn c7_episode_servi_sans_le_vecteur_non_ecrit() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let s = Uuid::new_v4();
        store.create_chat_session(&session(s)).await.unwrap();
        let projet = Uuid::new_v4();
        let episode = Episode {
            id: Uuid::new_v4(),
            project_id: projet,
            stimulus: Stimulus {
                request: "r".to_string(),
                trigger: StimulusTrigger::UserRequest,
                timestamp: Utc::now(),
                context_hash: None,
            },
            process: Process {
                reasoning_tree_id: None,
                states_visited: vec![],
                state_visits: vec![],
                duration_ms: None,
            },
            outcome: Outcome {
                note_ids: vec![],
                decision_ids: vec![],
                commit_shas: vec![],
                files_modified: 0,
            },
            validation: Validation {
                feedback_type: FeedbackType::None,
                score: None,
                evidence_count: 0,
            },
            lesson: None,
            collected_at: Utc::now(),
            source_run_id: None,
            session: Some(SessionTrace {
                session_id: s,
                message_count: 1,
                close_reason: "closed".to_string(),
                total_cost_usd: None,
                agent_id: None,
            }),
            embedding: Some(vec![0.5; 4]),
        };
        assert!(store.save_session_episode(&episode).await.unwrap());
        let liste = store.list_session_episodes(projet, 10).await.unwrap();
        assert_eq!(liste.len(), 1);
        assert_eq!(liste[0].embedding, None);
    }

    /// M2: a lineage edge to another parent is refused, never repointed in the
    /// index alone.
    #[tokio::test]
    async fn m2_spawned_by_vers_un_autre_parent_refuse() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let (a, b, c) = (Uuid::new_v4(), Uuid::new_v4(), Uuid::new_v4());
        store.create_chat_session(&session(a)).await.unwrap();
        store.create_chat_session(&session(b)).await.unwrap();
        store
            .create_chat_session(&enfant_de(c, a, Utc::now()))
            .await
            .unwrap();
        let run = Uuid::new_v4();
        assert!(store
            .create_spawned_by_relation(&c.to_string(), &b.to_string(), "runner", Some(run), None)
            .await
            .is_err());
        assert!(store.get_run_sessions(run).await.unwrap().is_empty());
        // The same parent still fills the edge.
        store
            .create_spawned_by_relation(&c.to_string(), &a.to_string(), "runner", Some(run), None)
            .await
            .unwrap();
        assert_eq!(store.get_run_sessions(run).await.unwrap().len(), 1);
    }

    /// M3: the tree is ordered `depth, created_at, id` across the whole depth.
    #[tokio::test]
    async fn m3_arbre_ordonne_par_profondeur_date_puis_id() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let t = Utc::now();
        let s = |n: i64| t + chrono::Duration::seconds(n);
        let (r, c1, c2, g1, g2) = (
            Uuid::new_v4(),
            Uuid::new_v4(),
            Uuid::new_v4(),
            Uuid::new_v4(),
            Uuid::new_v4(),
        );
        store.create_chat_session(&session(r)).await.unwrap();
        store
            .create_chat_session(&enfant_de(c1, r, s(2)))
            .await
            .unwrap();
        store
            .create_chat_session(&enfant_de(c2, r, s(1)))
            .await
            .unwrap();
        // g1 is younger than g2 but hangs under the later parent.
        store
            .create_chat_session(&enfant_de(g1, c1, s(3)))
            .await
            .unwrap();
        store
            .create_chat_session(&enfant_de(g2, c2, s(4)))
            .await
            .unwrap();
        let ordre: Vec<String> = store
            .get_session_tree(&r.to_string())
            .await
            .unwrap()
            .into_iter()
            .map(|n| n.session_id)
            .collect();
        let attendu: Vec<String> = [r, c2, c1, g1, g2].iter().map(Uuid::to_string).collect();
        assert_eq!(ordre, attendu);
    }

    /// M4: `limit = 0` is no row, as Neo4j's `LIMIT 0`.
    #[tokio::test]
    async fn m4_get_chat_events_limit_zero_ne_rend_rien() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let s = Uuid::new_v4();
        store.create_chat_session(&session(s)).await.unwrap();
        store
            .store_chat_events(s, vec![evenement(s, 1), evenement(s, 2)])
            .await
            .unwrap();
        assert!(store.get_chat_events(s, 0, 0).await.unwrap().is_empty());
        assert_eq!(store.get_chat_events(s, 0, 1).await.unwrap().len(), 1);
    }

    /// M5: an execution-place event's `at` is written as Neo4j writes it
    /// (microseconds, `Z`), and served as a re-read serves it.
    #[tokio::test]
    async fn m5_lieu_at_a_la_microseconde() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let store = ouvrir(&base);
        let at = DateTime::parse_from_rfc3339("2026-01-02T03:04:05.123456789+00:00")
            .unwrap()
            .with_timezone(&Utc);
        let e = ExecutionPlaceEvent {
            id: Uuid::new_v4(),
            placement_id: Uuid::new_v4(),
            kind: ExecutionPlaceEventKind::Requested,
            task_id: Uuid::new_v4(),
            plan_id: Uuid::new_v4(),
            requested_by: "person:moi".to_string(),
            owner: "moi".to_string(),
            actor: None,
            session_id: None,
            path: "/x".to_string(),
            repository: "r".to_string(),
            base_ref: "main".to_string(),
            base_sha: "abc".to_string(),
            branch: "b".to_string(),
            detail: None,
            at,
        };
        store.create_execution_place_event(&e).await.unwrap();
        let attendu = DateTime::parse_from_rfc3339("2026-01-02T03:04:05.123456Z")
            .unwrap()
            .with_timezone(&Utc);
        let publie = store.list_execution_place_events(e.task_id).await.unwrap();
        assert_eq!(publie[0].at, attendu);
        let brut = store
            .interne
            .db
            .store()
            .nodes_by_label(LIEU)
            .into_iter()
            .next()
            .and_then(|n| store.interne.db.get_node(n))
            .and_then(|n| {
                n.get_property("at")
                    .and_then(|v| v.as_str().map(str::to_string))
            })
            .unwrap();
        assert_eq!(brut, "2026-01-02T03:04:05.123456Z");
        store.close().await.unwrap();
        drop(store);
        let store = ouvrir(&base);
        assert_eq!(
            store.list_execution_place_events(e.task_id).await.unwrap(),
            publie
        );
    }

    /// M7: an agent root whose creation was interrupted never makes the next
    /// call create a second one.
    #[tokio::test]
    async fn m7_racine_d_agent_interrompue_reste_unique() {
        let dir = tempfile::tempdir().unwrap();
        let mut atteints = 0;
        for k in 1..=10 {
            let base = dir.path().join(format!("b{k}"));
            let store = ouvrir(&base);
            store.interrompre_au_prochain(Interruption::AvantEtape(k));
            let issue = store.agent_identity_namespace().await;
            store.close().await.unwrap();
            drop(store);
            if issue.is_ok() {
                break;
            }
            atteints += 1;
            let store = ouvrir(&base);
            assert!(store.rapport_d_ouverture().en_quarantaine.is_empty());
            let ns = store.agent_identity_namespace().await.unwrap();
            store.close().await.unwrap();
            drop(store);
            let store = ouvrir(&base);
            assert_eq!(noeuds(&store, RACINE_AGENT), 1, "k={k}");
            assert_eq!(store.agent_identity_namespace().await.unwrap(), ns, "k={k}");
            store.close().await.unwrap();
        }
        assert!(atteints >= 1);
    }
}
