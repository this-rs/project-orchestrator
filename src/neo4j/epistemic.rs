//! Neo4j persistence of the epistemic model (`crate::epistemic`).
//!
//! ```text
//!   (:Source)<-[:EXTRACTED_FROM]-(:Observation)
//!   (:Source)-[:MOTIVATED_BY]->(:ChatSession)
//!   (:Deduction)-[:DERIVED_FROM]->(:Observation | :Deduction)
//! ```
//!
//! Every write is a `MERGE` on the node id, so a retried ingestion converges.
//! A deduction whose premise is not in the graph is refused before anything is
//! written: a conclusion that rests on nothing stored must not exist.

use anyhow::{bail, Context, Result};
use neo4rs::query;
use uuid::Uuid;

use crate::epistemic::{
    Deduction, EpistemicStatus, Observation, ObservationFlag, Source, SourceKind,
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

    /// Write an [`Observation`] read in a source that must already exist.
    pub async fn create_observation(&self, observation: &Observation) -> Result<()> {
        let t = &observation.time;
        let q = query(
            r#"
            MATCH (s:Source {id: $source_id})
            MERGE (o:Observation {id: $id})
            SET o.statement = $statement,
                o.locator = $locator,
                o.status = $status,
                o.flags = $flags,
                o.event_time = datetime($event_time),
                o.published_at = datetime($published_at),
                o.ingested_at = datetime($ingested_at),
                o.requested_at = datetime($requested_at)
            MERGE (o)-[:EXTRACTED_FROM]->(s)
            RETURN o.id AS id
            "#,
        )
        .param("source_id", observation.source_id.to_string())
        .param("id", observation.id.to_string())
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
                "observation {} not written: source {} is not in the graph",
                observation.id,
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
}

#[cfg(test)]
mod tests {
    use crate::epistemic::{EpistemicStatus, TemporalFrame};
    use crate::neo4j::mock::MockGraphStore;
    use crate::neo4j::traits::NoteStore;
    use chrono::Utc;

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

    fn frame() -> TemporalFrame {
        TemporalFrame {
            event_time: None,
            published_at: None,
            ingested_at: Utc::now(),
            requested_at: None,
        }
    }

    #[tokio::test]
    async fn an_observation_is_refused_when_its_source_is_absent() {
        let store = MockGraphStore::new();
        let s = source();
        let o = Observation::new(&s, "x", EpistemicStatus::Relu, frame()).unwrap();
        assert!(store.create_observation(&o).await.is_err());
        assert!(store.epistemic_observations.read().await.is_empty());
    }

    #[tokio::test]
    async fn a_deduction_is_refused_and_nothing_is_written_when_a_premise_is_absent() {
        let store = MockGraphStore::new();
        let d = Deduction::new("c", "sum", 1, vec![Uuid::new_v4()]).unwrap();
        assert!(store.create_deduction(&d).await.is_err());
        assert!(store.epistemic_deductions.read().await.is_empty());
    }

    #[tokio::test]
    async fn an_observation_then_a_deduction_are_written_in_order() {
        let store = MockGraphStore::new();
        let s = source();
        store.create_epistemic_source(&s).await.unwrap();
        let o = Observation::new(&s, "le seuil est 3", EpistemicStatus::Relu, frame()).unwrap();
        store.create_observation(&o).await.unwrap();
        let d = Deduction::new("le seuil est atteint à 3", "compare", 2, vec![o.id]).unwrap();
        store.create_deduction(&d).await.unwrap();

        let stored = store.epistemic_deductions.read().await;
        assert_eq!(
            stored.get(&d.id).map(|d| d.status()),
            Some(EpistemicStatus::Suppose)
        );
    }
}
