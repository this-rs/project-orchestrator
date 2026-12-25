//! Neo4j persistence of the epistemic model (`crate::epistemic`).
//!
//! ```text
//!   (:Source)<-[:EXTRACTED_FROM]-(:Observation)-[:INGESTED_BY]->(:Ingestion)
//!   (:Ingestion)-[:OF]->(:Source)
//!   (:Observation | :Deduction)-[:CONTRADICTS]-(:Observation | :Deduction)
//!   (:Source)-[:MOTIVATED_BY]->(:ChatSession)
//!   (:Deduction)-[:DERIVED_FROM]->(:Observation | :Deduction)
//!   (:Deduction)-[:PRODUCED_BY]->(:ChatSession)
//!   (:ConsultRun)-[:MOTIVATED_BY]->(:ChatSession)
//!   (:ConsultRun)-[:CONSULTED]->(:Persona | :Project | :Workspace)
//!   (:ConsultRun)-[:ACTIVATED]->(:PersistedReasoningTree)
//!   (:ConsultRun)-[:VOICED_BY]->(:ChatSession)
//! ```
//!
//! A source of kind `graph_node` (a graph node cited by a consultation)
//! carries the cited node's `node_type` and `node_id`; its `sha256` is the
//! hash of the node's content as read.
//!
//! Every write is a `MERGE` on the node id, so a retried ingestion converges.
//! A deduction whose premise is not in the graph is refused before anything is
//! written: a conclusion that rests on nothing stored must not exist.
//!
//! The period a statement holds is a pair of properties (`valid_from`,
//! `valid_to`) rather than an edge: there is no period node to point at.
//!
//! The standing of a node is never stored. It is read from the current
//! `retracted` flags and open `CONTRADICTS` edges over its support, so undoing
//! either restores it. Each change leaves a `(:RevisionEntry)`.

use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use neo4rs::query;
use uuid::Uuid;

use crate::epistemic::model::{
    non_finite_spend, CitedNode, ConsultBudget, ConsultRun, ConsultRunUpdate, ConsultScope,
    ConsultStatus, ConsultTrace, ScopeEntities, TracedDeduction, VoiceSpend,
};
use crate::epistemic::{
    Change, Deduction, EpistemicStatus, Ingestion, Observation, ObservationFlag, RevisionError,
    RevisionRecord, Source, SourceKind, Standing,
};
use crate::neo4j::client::Neo4jClient;

/// The final statuses of a run, as stored.
const FINAL_CONSULT_STATUSES: [&str; 3] = ["completed", "refused", "failed"];

/// Every project a decision is attached to: the projects of each of its
/// tasks' plans, and the projects it is attached to directly. Expects `d`
/// bound, and carries the variables of `carry` (`"a, b,"` or `""`); leaves
/// `d, <carry> attached_projects`.
fn decision_projects(carry: &str) -> String {
    format!(
        r#"
    OPTIONAL MATCH (t:Task)-[:INFORMED_BY]->(d)
    OPTIONAL MATCH (proj:Project)-[:HAS_PLAN]->(:Plan)-[:HAS_TASK]->(t)
    WITH d, {carry} collect(DISTINCT proj.id) AS via_task
    OPTIONAL MATCH (direct:Project)-[:HAS_DECISION]->(d)
    WITH d, {carry} via_task, collect(DISTINCT direct.id) AS via_direct
    WITH d, {carry} via_task + via_direct AS attached_projects
"#
    )
}

fn scope_label(scope: &ConsultScope) -> &'static str {
    match scope {
        ConsultScope::Persona(_) => "Persona",
        ConsultScope::Project(_) => "Project",
        ConsultScope::Workspace(_) => "Workspace",
    }
}

fn uuid_strings(ids: &[Uuid]) -> Vec<String> {
    ids.iter().map(Uuid::to_string).collect()
}

fn parse_sorted_uuids(raw: Vec<String>) -> Result<Vec<Uuid>> {
    let mut ids = raw
        .iter()
        .map(|s| s.parse::<Uuid>())
        .collect::<Result<Vec<_>, _>>()?;
    ids.sort();
    ids.dedup();
    Ok(ids)
}

pub(crate) fn flag_str(flag: ObservationFlag) -> &'static str {
    match flag {
        ObservationFlag::ContainsDirective => "contains_directive",
    }
}

pub(crate) fn kind_str(kind: &SourceKind) -> &'static str {
    match kind {
        SourceKind::Page => "page",
        SourceKind::Summary => "summary",
        SourceKind::Document => "document",
        SourceKind::GraphNode { .. } => "graph_node",
    }
}

/// The cited node of a `graph_node` source, `(None, None)` for any other kind.
pub(crate) fn graph_node_of(kind: &SourceKind) -> (Option<String>, Option<String>) {
    match kind {
        SourceKind::GraphNode {
            entity_type,
            entity_id,
        } => (Some(entity_type.clone()), Some(entity_id.clone())),
        SourceKind::Page | SourceKind::Summary | SourceKind::Document => (None, None),
    }
}

pub(crate) fn status_str(status: EpistemicStatus) -> &'static str {
    match status {
        EpistemicStatus::Relu => "relu",
        EpistemicStatus::Mesure => "mesure",
        EpistemicStatus::Suppose => "suppose",
    }
}

impl Neo4jClient {
    /// Write a [`Source`], and its link to the conversation that motivated it.
    pub async fn create_epistemic_source(&self, source: &Source) -> Result<()> {
        let q = query(
            r#"
            MERGE (s:Source {id: $id})
            SET s.kind = $kind,
                s.node_type = $node_type,
                s.node_id = $node_id,
                s.url = $url,
                s.sha256 = $sha256,
                s.retrieved_at = datetime($retrieved_at),
                s.motivated_by = $motivated_by
            "#,
        )
        .param("id", source.id.to_string())
        .param("kind", kind_str(&source.kind))
        .param("node_type", graph_node_of(&source.kind).0)
        .param("node_id", graph_node_of(&source.kind).1)
        .param("url", source.url.clone())
        .param("sha256", source.sha256.clone())
        .param("retrieved_at", source.retrieved_at.to_rfc3339())
        .param("motivated_by", source.motivated_by.map(|id| id.to_string()));
        self.graph
            .run(q)
            .await
            .with_context(|| format!("failed to write source {}", source.id))?;

        if let Some(session) = source.motivated_by {
            let link = query(
                r#"
                MATCH (s:Source {id: $source_id})
                MATCH (c:ChatSession {id: $session_id})
                MERGE (s)-[:MOTIVATED_BY]->(c)
                "#,
            )
            .param("source_id", source.id.to_string())
            .param("session_id", session.to_string());
            self.graph.run(link).await?;
        }
        Ok(())
    }

    /// Write an [`Ingestion`] of a source that must already exist.
    pub async fn create_ingestion(&self, ingestion: &Ingestion) -> Result<()> {
        let q = query(
            r#"
            MATCH (s:Source {id: $source_id})
            MERGE (i:Ingestion {id: $id})
            SET i.actor = $actor, i.at = datetime($at), i.source_id = $source_id
            MERGE (i)-[:OF]->(s)
            RETURN i.id AS id
            "#,
        )
        .param("id", ingestion.id.to_string())
        .param("source_id", ingestion.source_id.to_string())
        .param("actor", ingestion.actor.clone())
        .param("at", ingestion.at.to_rfc3339());
        let mut rows = self.graph.execute(q).await?;
        if rows.next().await?.is_none() {
            bail!(
                "ingestion {} not written: source {} is not in the graph",
                ingestion.id,
                ingestion.source_id
            );
        }
        Ok(())
    }

    /// Write an [`Observation`] whose source and ingestion must already exist.
    pub async fn create_observation(&self, observation: &Observation) -> Result<()> {
        let t = &observation.time;
        let q = query(
            r#"
            MATCH (i:Ingestion {id: $ingestion_id})-[:OF]->(s:Source {id: $source_id})
            MERGE (o:Observation {id: $id})
            SET o.valid_from = datetime($valid_from),
                o.valid_to = datetime($valid_to),
                o.statement = $statement,
                o.locator = $locator,
                o.status = $status,
                o.flags = $flags,
                o.event_time = datetime($event_time),
                o.published_at = datetime($published_at),
                o.ingested_at = datetime($ingested_at),
                o.requested_at = datetime($requested_at)
            MERGE (o)-[:EXTRACTED_FROM]->(s)
            MERGE (o)-[:INGESTED_BY]->(i)
            RETURN o.id AS id
            "#,
        )
        .param("source_id", observation.source_id.to_string())
        .param("id", observation.id.to_string())
        .param("ingestion_id", observation.ingestion_id.to_string())
        .param("valid_from", observation.valid_from.map(|d| d.to_rfc3339()))
        .param("valid_to", observation.valid_to.map(|d| d.to_rfc3339()))
        .param("statement", observation.statement.clone())
        .param("locator", observation.locator.clone())
        .param("status", status_str(observation.status))
        .param(
            "flags",
            observation
                .flags
                .iter()
                .map(|f| flag_str(*f))
                .collect::<Vec<_>>(),
        )
        .param("event_time", t.event_time.map(|d| d.to_rfc3339()))
        .param("published_at", t.published_at.map(|d| d.to_rfc3339()))
        .param("ingested_at", t.ingested_at.to_rfc3339())
        .param("requested_at", t.requested_at.map(|d| d.to_rfc3339()));

        let mut rows = self
            .graph
            .execute(q)
            .await
            .with_context(|| format!("failed to write observation {}", observation.id))?;
        if rows.next().await?.is_none() {
            bail!(
                "observation {} not written: ingestion {} of source {} is not in the graph",
                observation.id,
                observation.ingestion_id,
                observation.source_id
            );
        }
        Ok(())
    }

    /// Write a [`Deduction`] resting on premises that must already be in the graph.
    pub async fn create_deduction(&self, deduction: &Deduction) -> Result<()> {
        let premises: Vec<String> = deduction.premises.iter().map(Uuid::to_string).collect();

        // Refuse before writing: every premise must be an observation or a deduction. Each is looked for under its
        // label, where there is an index: without one, a premise is a reading of the whole base.
        let check = query(
            r#"
            UNWIND $premises AS pid
            OPTIONAL MATCH (o:Observation {id: pid})
            OPTIONAL MATCH (e:Deduction {id: pid})
            WITH pid, coalesce(o, e) AS p
            WHERE p IS NULL
            RETURN DISTINCT pid
            "#,
        )
        .param("premises", premises.clone());
        let mut rows = self.graph.execute(check).await?;
        let mut missing: Vec<Uuid> = Vec::new();
        while let Some(row) = rows.next().await? {
            missing.push(row.get::<String>("pid")?.parse()?);
        }
        if !missing.is_empty() {
            missing.sort();
            bail!(RevisionError::MissingPremises(missing));
        }
        if let Some(session) = deduction.produced_by {
            if !self.chat_session_exists(session).await? {
                bail!(RevisionError::MissingProducer(session));
            }
        }

        // One statement: the producer and every premise are matched first
        // and guard the whole write (a session or a premise gone since the
        // checks above writes nothing, so no deduction is left without its
        // premises); a replay with another producer replaces the edge rather
        // than adding one.
        let mut distinct = premises.clone();
        distinct.sort();
        distinct.dedup();
        let q = query(
            r#"
            OPTIONAL MATCH (c:ChatSession {id: $session_id})
            WITH c WHERE $session_id IS NULL OR c IS NOT NULL
            UNWIND $premises AS pid
            OPTIONAL MATCH (o:Observation {id: pid})
            OPTIONAL MATCH (e:Deduction {id: pid})
            WITH c, collect(DISTINCT coalesce(o, e)) AS found
            WHERE size(found) = size($premises)
            MERGE (d:Deduction {id: $id})
            SET d.statement = $statement,
                d.rule = $rule,
                d.rule_version = $rule_version,
                d.status = $status
            WITH d, c, found
            OPTIONAL MATCH (d)-[old:PRODUCED_BY]->(prev)
            WHERE c IS NOT NULL AND prev <> c
            DELETE old
            WITH DISTINCT d, c, found
            FOREACH (_ IN CASE WHEN c IS NULL THEN [] ELSE [1] END |
                MERGE (d)-[:PRODUCED_BY]->(c))
            WITH d, found
            UNWIND found AS p
            MERGE (d)-[:DERIVED_FROM]->(p)
            RETURN count(p) AS linked
            "#,
        )
        .param("id", deduction.id.to_string())
        .param("statement", deduction.statement.clone())
        .param("rule", deduction.rule.clone())
        .param("rule_version", i64::from(deduction.rule_version))
        .param("status", status_str(deduction.status()))
        .param("session_id", deduction.produced_by.map(|s| s.to_string()))
        .param("premises", distinct);
        let mut rows = self
            .graph
            .execute(q)
            .await
            .with_context(|| format!("failed to write deduction {}", deduction.id))?;
        let linked = match rows.next().await? {
            Some(row) => row.get::<i64>("linked")?,
            None => 0,
        };
        if linked == 0 {
            bail!(
                "deduction {} not written: its producer or its premises left the graph meanwhile",
                deduction.id
            );
        }
        Ok(())
    }

    async fn chat_session_exists(&self, id: Uuid) -> Result<bool> {
        let q = query("MATCH (c:ChatSession {id: $id}) RETURN count(c) AS n")
            .param("id", id.to_string());
        let mut rows = self.graph.execute(q).await?;
        Ok(match rows.next().await? {
            Some(row) => row.get::<i64>("n")? > 0,
            None => false,
        })
    }

    // ------------------------------------------------------------------
    // Consultations
    // ------------------------------------------------------------------

    /// See [`crate::neo4j::traits::NoteStore::create_consult_run`].
    pub async fn create_consult_run(&self, run: &ConsultRun) -> Result<()> {
        if let Some(bad) = non_finite_spend(&run.spent) {
            bail!(
                "consult run {} refused: spend of voice {} is not finite ({})",
                run.id,
                bad.session_id,
                bad.cost_usd
            );
        }
        let cypher = format!(
            r#"
            MATCH (c:ChatSession {{id: $parent}})
            MATCH (t:{label} {{id: $target}})
            MERGE (r:ConsultRun {{id: $id}})
            ON CREATE SET r.fresh = true,
                r.question = $question,
                r.scope_kind = $scope_kind,
                r.scope_id = $target,
                r.scope_reason = $scope_reason,
                r.status = $status,
                r.budget_json = $budget,
                r.spent_json = $spent,
                r.digest_json = $digest,
                r.motivated_by = $parent,
                r.created_at = datetime($created_at),
                r.completed_at = datetime($completed_at)
            WITH r, c, t, coalesce(r.fresh, false) AS fresh
            REMOVE r.fresh
            FOREACH (_ IN CASE WHEN fresh THEN [1] ELSE [] END |
                MERGE (r)-[:MOTIVATED_BY]->(c)
                MERGE (r)-[:CONSULTED]->(t))
            RETURN r.id AS id
            "#,
            label = scope_label(&run.scope)
        );
        let q = query(&cypher)
            .param("id", run.id.to_string())
            .param("parent", run.motivated_by.to_string())
            .param("target", run.scope.id().to_string())
            .param("question", run.question.clone())
            .param("scope_kind", run.scope.kind())
            .param("scope_reason", run.scope_reason.clone())
            .param("status", run.status.as_str())
            .param("budget", serde_json::to_string(&run.budget)?)
            .param("spent", serde_json::to_string(&run.spent)?)
            .param(
                "digest",
                run.digest.as_ref().map(serde_json::to_string).transpose()?,
            )
            .param("created_at", run.created_at.to_rfc3339())
            .param("completed_at", run.completed_at.map(|d| d.to_rfc3339()));
        let mut rows = self
            .graph
            .execute(q)
            .await
            .with_context(|| format!("failed to write consult run {}", run.id))?;
        if rows.next().await?.is_none() {
            bail!(
                "consult run {} refused: parent session {} or {} {} is not in the graph",
                run.id,
                run.motivated_by,
                run.scope.kind(),
                run.scope.id()
            );
        }
        Ok(())
    }

    /// See [`crate::neo4j::traits::NoteStore::update_consult_run`].
    pub async fn update_consult_run(
        &self,
        id: Uuid,
        update: &ConsultRunUpdate,
    ) -> Result<ConsultRun> {
        if let Some(bad) = update.spent.as_deref().and_then(non_finite_spend) {
            bail!(
                "consult run {id}: spend of voice {} is not finite ({})",
                bad.session_id,
                bad.cost_usd
            );
        }
        // Refuse before writing anything.
        let q = query("MATCH (r:ConsultRun {id: $id}) RETURN r.status AS status")
            .param("id", id.to_string());
        let mut rows = self.graph.execute(q).await?;
        let Some(row) = rows.next().await? else {
            bail!("unknown consult run {id}");
        };
        let status: String = row.get("status")?;
        if FINAL_CONSULT_STATUSES.contains(&status.as_str()) {
            bail!("consult run {id} is {status}: a final status is never left");
        }
        if let Some(tree) = update.activated_tree {
            let q = query("MATCH (t:PersistedReasoningTree {id: $id}) RETURN count(t) AS n")
                .param("id", tree.to_string());
            let mut rows = self.graph.execute(q).await?;
            let found = match rows.next().await? {
                Some(row) => row.get::<i64>("n")? > 0,
                None => false,
            };
            if !found {
                bail!("consult run {id}: reasoning tree {tree} is not persisted");
            }
        }
        for voice in &update.add_voices {
            if !self.chat_session_exists(*voice).await? {
                bail!("consult run {id}: voice session {voice} is not in the graph");
            }
        }

        let q = query(
            r#"
            MATCH (r:ConsultRun {id: $id})
            // Take the run's write lock BEFORE reading its status (the
            // documented `SET _LOCK_` idiom, removed at once): two concurrent
            // updates then see each other's status, and a final status is
            // never left even under concurrency.
            SET r._lock = true
            REMOVE r._lock
            WITH r
            WHERE NOT r.status IN $final
            SET r.status = coalesce($status, r.status),
                r.spent_json = coalesce($spent, r.spent_json),
                r.digest_json = coalesce($digest, r.digest_json),
                r.completed_at = CASE WHEN $status IN $final THEN datetime($now)
                                      ELSE r.completed_at END
            WITH r
            OPTIONAL MATCH (r)-[old:ACTIVATED]->()
            WHERE $tree IS NOT NULL
            DELETE old
            WITH DISTINCT r
            OPTIONAL MATCH (t:PersistedReasoningTree {id: $tree})
            FOREACH (_ IN CASE WHEN t IS NULL THEN [] ELSE [1] END |
                MERGE (r)-[:ACTIVATED]->(t))
            WITH DISTINCT r
            OPTIONAL MATCH (v:ChatSession) WHERE v.id IN $voices
            FOREACH (_ IN CASE WHEN v IS NULL THEN [] ELSE [1] END |
                MERGE (r)-[:VOICED_BY]->(v))
            RETURN DISTINCT r.id AS id
            "#,
        )
        .param("id", id.to_string())
        .param("final", FINAL_CONSULT_STATUSES.to_vec())
        .param("now", Utc::now().to_rfc3339())
        .param("status", update.status.map(|s| s.as_str()))
        .param(
            "spent",
            update
                .spent
                .as_ref()
                .map(serde_json::to_string)
                .transpose()?,
        )
        .param(
            "digest",
            update
                .digest
                .as_ref()
                .map(serde_json::to_string)
                .transpose()?,
        )
        .param("tree", update.activated_tree.map(|t| t.to_string()))
        .param("voices", uuid_strings(&update.add_voices));
        let mut rows = self
            .graph
            .execute(q)
            .await
            .with_context(|| format!("failed to update consult run {id}"))?;
        if rows.next().await?.is_none() {
            bail!("consult run {id} reached a final status meanwhile: not updated");
        }
        match self.get_consult_trace(id).await? {
            Some(trace) => Ok(trace.run),
            None => bail!("consult run {id} vanished after its update"),
        }
    }

    /// See [`crate::neo4j::traits::NoteStore::get_consult_trace`].
    pub async fn get_consult_trace(&self, id: Uuid) -> Result<Option<ConsultTrace>> {
        let q = query(
            r#"
            MATCH (r:ConsultRun {id: $id})
            OPTIONAL MATCH (r)-[:MOTIVATED_BY]->(p:ChatSession)
            WITH r, head(collect(p.id)) AS parent
            OPTIONAL MATCH (r)-[:CONSULTED]->(t)
            WITH r, parent, head(collect(
                CASE WHEN t:Persona THEN 'persona'
                     WHEN t:Project THEN 'project'
                     WHEN t:Workspace THEN 'workspace' END)) AS consulted_kind,
                 head(collect(t.id)) AS consulted_id
            OPTIONAL MATCH (r)-[:ACTIVATED]->(tree:PersistedReasoningTree)
            WITH r, parent, consulted_kind, consulted_id, head(collect(tree.id)) AS tree
            OPTIONAL MATCH (r)-[:VOICED_BY]->(v:ChatSession)
            RETURN r.question AS question, r.scope_kind AS scope_kind, r.scope_id AS scope_id,
                   r.scope_reason AS scope_reason, r.status AS status,
                   r.budget_json AS budget, r.spent_json AS spent, r.digest_json AS digest,
                   r.motivated_by AS motivated_by,
                   toString(r.created_at) AS created_at,
                   toString(r.completed_at) AS completed_at,
                   parent, consulted_kind, consulted_id, tree,
                   collect(DISTINCT v.id) AS voices
            "#,
        )
        .param("id", id.to_string());
        let mut rows = self.graph.execute(q).await?;
        let Some(row) = rows.next().await? else {
            return Ok(None);
        };
        let opt = |key: &str| row.get::<String>(key).ok();
        let scope_kind: String = row.get("scope_kind")?;
        let scope_id: Uuid = row.get::<String>("scope_id")?.parse()?;
        let scope = ConsultScope::from_parts(&scope_kind, scope_id)
            .with_context(|| format!("consult run {id}: unreadable scope '{scope_kind}'"))?;
        let status: String = row.get("status")?;
        let budget: ConsultBudget = serde_json::from_str(&row.get::<String>("budget")?)?;
        let spent: Vec<VoiceSpend> = serde_json::from_str(&row.get::<String>("spent")?)?;
        let digest = opt("digest")
            .map(|d| serde_json::from_str::<serde_json::Value>(&d))
            .transpose()?;
        let run = ConsultRun {
            id,
            question: row.get("question")?,
            scope,
            scope_reason: row.get("scope_reason")?,
            status: ConsultStatus::parse(&status)
                .with_context(|| format!("consult run {id}: unreadable status '{status}'"))?,
            budget,
            spent,
            digest,
            motivated_by: row.get::<String>("motivated_by")?.parse()?,
            created_at: row.get::<String>("created_at")?.parse::<DateTime<Utc>>()?,
            completed_at: opt("completed_at")
                .map(|d| d.parse::<DateTime<Utc>>())
                .transpose()?,
        };
        let parent_session = opt("parent").map(|p| p.parse::<Uuid>()).transpose()?;
        let consulted = match (opt("consulted_kind"), opt("consulted_id")) {
            (Some(kind), Some(cid)) => ConsultScope::from_parts(&kind, cid.parse()?),
            _ => None,
        };
        let activated_tree = opt("tree").map(|t| t.parse::<Uuid>()).transpose()?;
        let voices = parse_sorted_uuids(row.get("voices")?)?;

        // The deductions PRODUCED_BY one of the voices, and their premises.
        let q = query(
            r#"
            MATCH (:ConsultRun {id: $id})-[:VOICED_BY]->(v:ChatSession)<-[:PRODUCED_BY]-(d:Deduction)
            OPTIONAL MATCH (d)-[:DERIVED_FROM]->(p)
            RETURN d.id AS id, d.statement AS statement, d.rule AS rule,
                   d.rule_version AS rule_version, v.id AS producer,
                   collect(DISTINCT p.id) AS premises
            "#,
        )
        .param("id", id.to_string());
        let mut rows = self.graph.execute(q).await?;
        let mut deductions = Vec::new();
        while let Some(row) = rows.next().await? {
            deductions.push(TracedDeduction {
                deduction: Deduction {
                    id: row.get::<String>("id")?.parse()?,
                    statement: row.get("statement")?,
                    rule: row.get("rule")?,
                    rule_version: u32::try_from(row.get::<i64>("rule_version")?)?,
                    premises: parse_sorted_uuids(row.get("premises")?)?,
                    produced_by: Some(row.get::<String>("producer")?.parse()?),
                },
                cited: Vec::new(),
            });
        }

        // The graph nodes they cite, through observations sourced from them.
        let q = query(
            r#"
            MATCH (:ConsultRun {id: $id})-[:VOICED_BY]->(:ChatSession)<-[:PRODUCED_BY]-(d:Deduction)
                  -[:DERIVED_FROM]->(o:Observation)-[:EXTRACTED_FROM]->(s:Source {kind: 'graph_node'})
            RETURN DISTINCT d.id AS deduction, o.id AS observation,
                   s.node_type AS entity_type, s.node_id AS entity_id, s.sha256 AS hash
            "#,
        )
        .param("id", id.to_string());
        let mut rows = self.graph.execute(q).await?;
        while let Some(row) = rows.next().await? {
            let deduction: Uuid = row.get::<String>("deduction")?.parse()?;
            let cited = CitedNode {
                observation_id: row.get::<String>("observation")?.parse()?,
                entity_type: row.get("entity_type")?,
                entity_id: row.get("entity_id")?,
                content_hash: row.get("hash")?,
            };
            if let Some(t) = deductions.iter_mut().find(|t| t.deduction.id == deduction) {
                t.cited.push(cited);
            }
        }
        for t in &mut deductions {
            t.cited.sort_by_key(|c| c.observation_id);
        }
        deductions.sort_by_key(|t| t.deduction.id);

        Ok(Some(ConsultTrace {
            run,
            parent_session,
            consulted,
            activated_tree,
            voices,
            deductions,
        }))
    }

    /// See [`crate::neo4j::traits::NoteStore::scope_entities`].
    pub async fn scope_entities(
        &self,
        scope: &ConsultScope,
        excluded_projects: &[Uuid],
    ) -> Result<ScopeEntities> {
        let excluded = uuid_strings(excluded_projects);
        let (notes_q, decisions_q) = match scope {
            ConsultScope::Persona(persona) => {
                let notes = query(
                    r#"
                    MATCH (:Persona {id: $persona})-[:KNOWS]->(x)
                    WHERE x:File OR x:Function
                    MATCH (n:Note)-[:LINKED_TO]->(x)
                    WITH DISTINCT n
                    OPTIONAL MATCH (n)-[:LINKED_TO]->(y)
                    WHERE y:File OR y:Function
                    WITH n, collect(y.project_id) AS via
                    WITH n, [p IN via + [n.project_id] WHERE p IS NOT NULL] AS attached
                    WHERE none(p IN attached WHERE p IN $excluded)
                    RETURN collect(DISTINCT n.id) AS ids
                    "#,
                )
                .param("persona", persona.to_string())
                .param("excluded", excluded.clone());
                let decisions = query(&format!(
                    r#"
                    MATCH (:Persona {{id: $persona}})-[:KNOWS]->(x)
                    WHERE x:File OR x:Function
                    MATCH (d:Decision)-[:AFFECTS]->(x)
                    WITH DISTINCT d
                    OPTIONAL MATCH (d)-[:AFFECTS]->(y)
                    WHERE y:File OR y:Function
                    WITH d, collect(y.project_id) AS via
                    {projects}
                    WITH d, [p IN via + attached_projects WHERE p IS NOT NULL] AS attached
                    WHERE none(p IN attached WHERE p IN $excluded)
                    RETURN collect(DISTINCT d.id) AS ids
                    "#,
                    projects = decision_projects("via,")
                ))
                .param("persona", persona.to_string())
                .param("excluded", excluded);
                (notes, decisions)
            }
            ConsultScope::Project(_) | ConsultScope::Workspace(_) => {
                let projects: Vec<String> = match scope {
                    ConsultScope::Workspace(ws) => {
                        let q = query(
                            r#"
                            MATCH (:Workspace {id: $ws})<-[:BELONGS_TO_WORKSPACE]-(p:Project)
                            RETURN collect(DISTINCT p.id) AS ids
                            "#,
                        )
                        .param("ws", ws.to_string());
                        let mut rows = self.graph.execute(q).await?;
                        match rows.next().await? {
                            Some(row) => row.get("ids")?,
                            None => Vec::new(),
                        }
                    }
                    _ => vec![scope.id().to_string()],
                };
                let projects: Vec<String> = projects
                    .into_iter()
                    .filter(|p| !excluded.contains(p))
                    .collect();
                let notes = query(
                    r#"
                    MATCH (n:Note) WHERE n.project_id IN $projects
                    OPTIONAL MATCH (n)-[:LINKED_TO]->(y)
                    WHERE y:File OR y:Function
                    WITH n, collect(y.project_id) AS via
                    WHERE none(p IN via WHERE p IN $excluded)
                    RETURN collect(DISTINCT n.id) AS ids
                    "#,
                )
                .param("projects", projects.clone())
                .param("excluded", excluded.clone());
                let decisions = query(&format!(
                    r#"
                    MATCH (scope:Project) WHERE scope.id IN $projects
                    OPTIONAL MATCH (scope)-[:HAS_PLAN]->(:Plan)-[:HAS_TASK]->(:Task)
                                   -[:INFORMED_BY]->(via_task:Decision)
                    OPTIONAL MATCH (scope)-[:HAS_DECISION]->(direct:Decision)
                    WITH collect(via_task) + collect(direct) AS candidates
                    UNWIND candidates AS d
                    WITH DISTINCT d
                    OPTIONAL MATCH (d)-[:AFFECTS]->(y)
                    WHERE y:File OR y:Function
                    WITH d, collect(y.project_id) AS via
                    {projects}
                    WHERE any(p IN attached_projects WHERE p IN $projects)
                      AND none(p IN attached_projects + via WHERE p IN $excluded)
                    RETURN collect(DISTINCT d.id) AS ids
                    "#,
                    projects = decision_projects("via,")
                ))
                .param("projects", projects)
                .param("excluded", excluded);
                (notes, decisions)
            }
        };
        let mut found = Vec::with_capacity(2);
        for q in [notes_q, decisions_q] {
            let mut rows = self.graph.execute(q).await?;
            let ids: Vec<String> = match rows.next().await? {
                Some(row) => row.get("ids")?,
                None => Vec::new(),
            };
            found.push(parse_sorted_uuids(ids)?);
        }
        let decisions = found.pop().unwrap_or_default();
        let notes = found.pop().unwrap_or_default();
        Ok(ScopeEntities { notes, decisions })
    }

    /// Withdraw (`true`) or give back (`false`) a node's support. Returns the
    /// deductions resting on it.
    pub async fn set_retracted(&self, id: Uuid, retracted: bool, cause: &str) -> Result<Vec<Uuid>> {
        let change = if retracted {
            Change::Retracted
        } else {
            Change::Restored
        };
        let q = query(
            r#"
            OPTIONAL MATCH (o:Observation {id: $id})
            OPTIONAL MATCH (e:Deduction {id: $id})
            WITH coalesce(o, e) AS n WHERE n IS NOT NULL
            SET n.retracted = $retracted
            CREATE (:RevisionEntry {node_id: $id, change: $change, cause: $cause,
                                    at: datetime($at)})
            RETURN n.id AS id
            "#,
        )
        .param("id", id.to_string())
        .param("retracted", retracted)
        .param("change", change.name())
        .param("cause", cause.to_owned())
        .param("at", Utc::now().to_rfc3339());
        let mut rows = self.graph.execute(q).await?;
        if rows.next().await?.is_none() {
            bail!(RevisionError::UnknownNode(id));
        }
        self.epistemic_dependents(&[id]).await
    }

    /// Open (`true`) or resolve (`false`) a contradiction between two nodes.
    /// Returns the deductions resting on either side.
    pub async fn set_contradiction(
        &self,
        a: Uuid,
        b: Uuid,
        open: bool,
        cause: &str,
    ) -> Result<Vec<Uuid>> {
        if a == b {
            bail!(RevisionError::SelfContradiction);
        }
        let (change, edit) = if open {
            (
                "contradiction_opened",
                "MERGE (a)-[:CONTRADICTS]-(b) WITH a, b",
            )
        } else {
            (
                "contradiction_resolved",
                "OPTIONAL MATCH (a)-[r:CONTRADICTS]-(b) DELETE r WITH DISTINCT a, b",
            )
        };
        let q = query(&format!(
            r#"
            OPTIONAL MATCH (oa:Observation {{id: $a}})
            OPTIONAL MATCH (da:Deduction {{id: $a}})
            OPTIONAL MATCH (ob:Observation {{id: $b}})
            OPTIONAL MATCH (db:Deduction {{id: $b}})
            WITH coalesce(oa, da) AS a, coalesce(ob, db) AS b
            WHERE a IS NOT NULL AND b IS NOT NULL
            {edit}
            CREATE (:RevisionEntry {{node_id: $a, other_id: $b, change: $change,
                                     cause: $cause, at: datetime($at)}})
            CREATE (:RevisionEntry {{node_id: $b, other_id: $a, change: $change,
                                     cause: $cause, at: datetime($at)}})
            RETURN a.id AS id
            "#
        ))
        .param("a", a.to_string())
        .param("b", b.to_string())
        .param("change", change)
        .param("cause", cause.to_owned())
        .param("at", Utc::now().to_rfc3339());
        let mut rows = self.graph.execute(q).await?;
        if rows.next().await?.is_none() {
            // Which one: the first of the two that is not there.
            self.epistemic_standing(a).await?;
            bail!(RevisionError::UnknownNode(b));
        }
        self.epistemic_dependents(&[a, b]).await
    }

    async fn epistemic_dependents(&self, ids: &[Uuid]) -> Result<Vec<Uuid>> {
        let q = query(
            r#"
            UNWIND $ids AS nid
            OPTIONAL MATCH (o:Observation {id: nid})
            OPTIONAL MATCH (e:Deduction {id: nid})
            WITH coalesce(o, e) AS n WHERE n IS NOT NULL
            MATCH (d:Deduction)-[:DERIVED_FROM*1..]->(n)
            RETURN DISTINCT d.id AS id
            "#,
        )
        .param("ids", ids.iter().map(Uuid::to_string).collect::<Vec<_>>());
        let mut rows = self.graph.execute(q).await?;
        let mut found = Vec::new();
        while let Some(row) = rows.next().await? {
            found.push(row.get::<String>("id")?.parse()?);
        }
        Ok(found)
    }

    /// Whether a node can currently be relied on.
    pub async fn epistemic_standing(&self, id: Uuid) -> Result<Standing> {
        let q = query(
            r#"
            OPTIONAL MATCH (o:Observation {id: $id})
            OPTIONAL MATCH (e:Deduction {id: $id})
            WITH coalesce(o, e) AS n WHERE n IS NOT NULL
            MATCH (n)-[:DERIVED_FROM*0..]->(p)
            WITH n, coalesce(p.retracted, false) OR EXISTS { (p)-[:CONTRADICTS]-() } AS unsettled
            RETURN coalesce(n.retracted, false) AS retracted,
                   max(CASE WHEN unsettled THEN 1 ELSE 0 END) AS unsettled
            "#,
        )
        .param("id", id.to_string());
        let mut rows = self.graph.execute(q).await?;
        let Some(row) = rows.next().await? else {
            bail!(RevisionError::UnknownNode(id));
        };
        Ok(if row.get::<bool>("retracted")? {
            Standing::Retracted
        } else if row.get::<i64>("unsettled")? > 0 {
            Standing::ToRevalidate
        } else {
            Standing::Valid
        })
    }

    /// Every recorded change to a node, oldest first.
    pub async fn revision_journal(&self, id: Uuid) -> Result<Vec<RevisionRecord>> {
        let q = query(
            r#"
            MATCH (e:RevisionEntry {node_id: $id})
            RETURN e.change AS change, e.other_id AS other_id, e.cause AS cause,
                   toString(e.at) AS at
            ORDER BY e.at
            "#,
        )
        .param("id", id.to_string());
        let mut rows = self.graph.execute(q).await?;
        let mut journal = Vec::new();
        while let Some(row) = rows.next().await? {
            let name: String = row.get("change")?;
            let other = row
                .get::<String>("other_id")
                .ok()
                .and_then(|s| s.parse().ok());
            let change = Change::from_stored(&name, other)
                .with_context(|| format!("unreadable revision entry '{name}'"))?;
            journal.push(RevisionRecord {
                node: id,
                change,
                cause: row.get("cause")?,
                at: row.get::<String>("at")?.parse::<DateTime<Utc>>()?,
            });
        }
        Ok(journal)
    }
}

#[cfg(test)]
mod tests {
    use crate::epistemic::TemporalFrame;
    use crate::neo4j::mock::MockGraphStore;
    use crate::neo4j::traits::NoteStore;

    use super::*;

    fn source() -> Source {
        Source {
            id: Uuid::new_v4(),
            kind: SourceKind::Page,
            url: Some("https://example.org/doc".into()),
            sha256: "00".into(),
            retrieved_at: Utc::now(),
            motivated_by: None,
        }
    }

    fn observation(ingestion: &Ingestion, statement: &str) -> Observation {
        let time = TemporalFrame {
            event_time: None,
            published_at: None,
            ingested_at: Utc::now(),
            requested_at: None,
        };
        Observation::new(ingestion, statement, EpistemicStatus::Relu, time).unwrap()
    }

    /// The whole life of a claim, against any store.
    async fn exercise(store: &dyn NoteStore) {
        let s = source();
        let i = Ingestion::new(&s, "test", Utc::now());
        let old = observation(&i, "le seuil est 3");
        let new = observation(&i, "le seuil est 5");

        // Nothing is written without what it stands on.
        assert!(store.create_ingestion(&i).await.is_err());
        store.create_epistemic_source(&s).await.unwrap();
        assert!(store.create_observation(&old).await.is_err());
        store.create_ingestion(&i).await.unwrap();
        store.create_observation(&old).await.unwrap();
        store.create_observation(&new).await.unwrap();
        let orphan = Deduction::new("c", "sum", 1, vec![Uuid::new_v4()]).unwrap();
        assert!(store.create_deduction(&orphan).await.is_err());

        let d1 = Deduction::new("atteint à 3", "compare", 1, vec![old.id]).unwrap();
        let d2 = Deduction::new("alerte à 3", "notify", 1, vec![d1.id]).unwrap();
        store.create_deduction(&d1).await.unwrap();
        store.create_deduction(&d2).await.unwrap();
        assert_eq!(
            store.epistemic_standing(d2.id).await.unwrap(),
            Standing::Valid
        );

        let hit = store
            .set_contradiction(old.id, new.id, true, "nouvelle mesure")
            .await
            .unwrap();
        assert!(hit.contains(&d1.id) && hit.contains(&d2.id));
        for id in [old.id, new.id, d1.id, d2.id] {
            assert_eq!(
                store.epistemic_standing(id).await.unwrap(),
                Standing::ToRevalidate
            );
        }
        store
            .set_contradiction(old.id, new.id, false, "tranché")
            .await
            .unwrap();
        assert_eq!(
            store.epistemic_standing(d2.id).await.unwrap(),
            Standing::Valid
        );

        store
            .set_retracted(old.id, true, "page retirée")
            .await
            .unwrap();
        assert_eq!(
            store.epistemic_standing(old.id).await.unwrap(),
            Standing::Retracted
        );
        assert_eq!(
            store.epistemic_standing(d2.id).await.unwrap(),
            Standing::ToRevalidate
        );
        store
            .set_retracted(old.id, false, "page revenue")
            .await
            .unwrap();
        assert_eq!(
            store.epistemic_standing(d2.id).await.unwrap(),
            Standing::Valid
        );

        let journal = store.revision_journal(old.id).await.unwrap();
        let causes: Vec<&str> = journal.iter().map(|e| e.cause.as_str()).collect();
        assert!(causes.ends_with(&["nouvelle mesure", "tranché", "page retirée", "page revenue"]));

        assert!(store
            .set_retracted(Uuid::new_v4(), true, "x")
            .await
            .is_err());
        assert!(store
            .set_contradiction(old.id, old.id, true, "x")
            .await
            .is_err());
    }

    #[tokio::test]
    async fn a_claim_lives_and_is_revised_in_memory() {
        exercise(&MockGraphStore::new()).await;
    }

    /// The same scenario against a real, disposable Neo4j. Coverage CI
    /// provides PARITY_NEO4J_* during the workspace lib suite; the ordinary
    /// unit job has no service, so only that job skips the real-store branch.
    #[tokio::test]
    async fn a_claim_lives_and_is_revised_in_neo4j() {
        let Some(uri) = std::env::var("PARITY_NEO4J_URI")
            .ok()
            .or_else(|| std::env::var("NEO4J_EPISTEMIC_TEST_URI").ok())
        else {
            return;
        };
        let user = std::env::var("PARITY_NEO4J_USER").unwrap_or_else(|_| "neo4j".into());
        let password =
            std::env::var("PARITY_NEO4J_PASSWORD").unwrap_or_else(|_| "disposable-test".into());
        let client = Neo4jClient::new(&uri, &user, &password).await.unwrap();
        exercise(&client).await;
    }
}
