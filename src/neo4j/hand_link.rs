//! Taking away a link that was set by hand.
use super::client::Neo4jClient;
use crate::graph::links::{End, HandLink};
use anyhow::Result;
use neo4rs::query;

impl Neo4jClient {
    /// Takes the link away. Says whether it was there.
    pub async fn unlink(&self, link: &HandLink) -> Result<bool> {
        let (from, edge, to) = link.ends();
        let node = |end: &End, called: &str| match end.name {
            Some(_) => format!("(:{} {{{}: ${called}}})", end.label, end.key),
            None => format!("(:{})", end.label),
        };
        // The labels, the keys and the types are those of `HandLink`; what comes from outside is a parameter.
        let (source, target) = (node(&from, "from"), node(&to, "to"));
        let cypher = format!(
            "MATCH {source}-[link:{edge}]->{target} DELETE link RETURN count(link) AS taken"
        );
        let q = query(&cypher)
            .param("from", from.name.unwrap_or_default())
            .param("to", to.name.unwrap_or_default());
        let mut rows = self.graph.execute(q).await?;
        let taken = match rows.next().await? {
            Some(row) => row.get::<i64>("taken")?,
            None => 0,
        };
        // The write is kept once the answer is read to its end.
        while rows.next().await?.is_some() {}
        Ok(taken > 0)
    }
}
