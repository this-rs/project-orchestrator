//! Neo4j persistence of the epistemic model (`crate::epistemic`).
//!
//! ```text
//!   (:Source)<-[:EXTRACTED_FROM]-(:Observation)-[:INGESTED_BY]->(:Ingestion)
//!   (:Ingestion)-[:OF]->(:Source)
//!   (:Observation | :Deduction)-[:CONTRADICTS]-(:Observation | :Deduction)
//!   (:Source)-[:MOTIVATED_BY]->(:ChatSession)
//!   (:Deduction)-[:DERIVED_FROM]->(:Observation | :Deduction)
//! ```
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

use crate::epistemic::{
    Change, Deduction, EpistemicStatus, Ingestion, Observation, ObservationFlag, RevisionRecord,
    Source, SourceKind, Standing,
};
use crate::neo4j::client::Neo4jClient;

fn flag_str(flag: ObservationFlag) -> &'static str {
    match flag {
        ObservationFlag::ContainsDirective => "contains_directive",
    }
}

fn kind_str(kind: SourceKind) -> &'static str {
    match kind {
        SourceKind::Page => "page",
        SourceKind::Summary => "summary",
        SourceKind::Document => "document",
    }
}

fn status_str(status: EpistemicStatus) -> &'static str {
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
                s.url = $url,
                s.sha256 = $sha256,
                s.retrieved_at = datetime($retrieved_at),
                s.motivated_by = $motivated_by
            "#,
        )
        .param("id", source.id.to_string())
        .param("kind", kind_str(source.kind))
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

        // Refuse before writing: every premise must be an observation or a deduction.
        let check = query(
            r#"
            UNWIND $premises AS pid
            OPTIONAL MATCH (p {id: pid})
            WITH pid, p
            WHERE p IS NULL OR NOT (p:Observation OR p:Deduction)
            RETURN collect(pid) AS missing
            "#,
        )
        .param("premises", premises.clone());
        let mut rows = self.graph.execute(check).await?;
        let missing: Vec<String> = match rows.next().await? {
            Some(row) => row.get("missing").unwrap_or_default(),
            None => Vec::new(),
        };
        if !missing.is_empty() {
            bail!(
                "deduction {} refused: premises not in the graph: {}",
                deduction.id,
                missing.join(", ")
            );
        }

        let q = query(
            r#"
            MERGE (d:Deduction {id: $id})
            SET d.statement = $statement,
                d.rule = $rule,
                d.rule_version = $rule_version,
                d.status = $status
            WITH d
            UNWIND $premises AS pid
            MATCH (p {id: pid})
            WHERE p:Observation OR p:Deduction
            MERGE (d)-[:DERIVED_FROM]->(p)
            "#,
        )
        .param("id", deduction.id.to_string())
        .param("statement", deduction.statement.clone())
        .param("rule", deduction.rule.clone())
        .param("rule_version", i64::from(deduction.rule_version))
        .param("status", status_str(deduction.status()))
        .param("premises", premises);
        self.graph
            .run(q)
            .await
            .with_context(|| format!("failed to write deduction {}", deduction.id))?;
        Ok(())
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
            MATCH (n {id: $id}) WHERE n:Observation OR n:Deduction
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
            bail!("unknown node {id}");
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
            bail!("a contradiction needs two different nodes");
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
            MATCH (a {{id: $a}}), (b {{id: $b}})
            WHERE (a:Observation OR a:Deduction) AND (b:Observation OR b:Deduction)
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
            bail!("unknown node {a} or {b}");
        }
        self.epistemic_dependents(&[a, b]).await
    }

    async fn epistemic_dependents(&self, ids: &[Uuid]) -> Result<Vec<Uuid>> {
        let q = query(
            r#"
            MATCH (d:Deduction)-[:DERIVED_FROM*1..]->(n)
            WHERE n.id IN $ids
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
            MATCH (n {id: $id}) WHERE n:Observation OR n:Deduction
            MATCH (n)-[:DERIVED_FROM*0..]->(p)
            WITH n, coalesce(p.retracted, false) OR EXISTS { (p)-[:CONTRADICTS]-() } AS unsettled
            RETURN coalesce(n.retracted, false) AS retracted,
                   max(CASE WHEN unsettled THEN 1 ELSE 0 END) AS unsettled
            "#,
        )
        .param("id", id.to_string());
        let mut rows = self.graph.execute(q).await?;
        let Some(row) = rows.next().await? else {
            bail!("unknown node {id}");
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
