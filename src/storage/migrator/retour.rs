//! The way back: what an obrain base holds, written in an empty Neo4j and an empty Meilisearch.
//!
//! The base is opened as PO opens it, so that a write that a stop cut is finished or undone first, and it
//! stays open, hence locked, until the end. Each node and each link is written as the Neo4j adapter would
//! have: [`forme`] says what differs. What obrain keeps for itself stays there: the properties whose name
//! starts with `_`, and the documents that are searched, which go to Meilisearch.
//!
//! Then Neo4j is read back whole and compared, label by label and type by type, with what was given: the
//! fingerprints are those of the copy the other way ([`Print`]).

use super::conv::{given_back, import_value};
use super::dates::{Dates, Place};
use super::target::{edge_print, node_print, Print, Prints, Props};
use super::{
    intern, is_a_date, props_of, ranges, read_ranges, DuringReturn, Losses, Tuning, RELS_BY_RANGE,
};
use crate::meilisearch::{Index, Indexes};
use crate::obrain::{etiquettes, tenus, Documents, ObrainGraphStore};
use crate::storage::migrate::{GivenBack, PerTypeCounts};
use anyhow::{ensure, Context, Result};
use neo4rs::{query, BoltMap, BoltType, Graph, Row};
use obrain_common::types::{NodeId, PropertyKey, Value};
use obrain_core::graph::lpg::Node;
use obrain_core::graph::Direction;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

mod forme;

/// The rows of one statement: so many, or so many bytes of text, whichever comes first.
const ROWS: usize = 5_000;
const BYTES: usize = 8 << 20;

/// Rows on their way to one statement.
#[derive(Default)]
struct Batch {
    rows: Vec<BoltType>,
    bytes: usize,
}

impl Batch {
    fn push(&mut self, row: BoltMap, bytes: usize) {
        self.rows.push(BoltType::Map(row));
        self.bytes += bytes;
    }
    fn is_full(&self) -> bool {
        self.rows.len() >= ROWS || self.bytes >= BYTES
    }
    fn take(&mut self) -> Vec<BoltType> {
        self.bytes = 0;
        std::mem::take(&mut self.rows)
    }
}

fn row<const N: usize>(fields: [(&str, BoltType); N]) -> BoltMap {
    let fields = fields.into_iter();
    fields.map(|(name, value)| (name.into(), value)).collect()
}

/// Runs a statement that answers one row per row given, and gives the pairs it answers.
async fn run(graph: &Graph, cypher: &str, rows: Vec<BoltType>) -> Result<Vec<(i64, i64)>> {
    let asked = rows.len();
    let mut stream = graph.execute(query(cypher).param("rows", rows)).await?;
    let mut pairs = Vec::with_capacity(asked);
    while let Some(row) = stream.next().await? {
        pairs.push((row.get("i")?, row.get("id")?));
    }
    ensure!(
        pairs.len() == asked,
        "Neo4j answered {} rows out of {asked} for « {cypher} »",
        pairs.len()
    );
    Ok(pairs)
}

fn quoted(name: &str) -> String {
    format!("`{}`", name.replace('`', "``"))
}

/// A node of the base, as Neo4j is given it.
struct Rendered {
    label: String,
    properties: BoltMap,
    /// The vector, and the name it has in Neo4j: written by the procedure that types it.
    vector: Option<(&'static str, BoltType)>,
    /// What the read-back must find.
    print: Props,
    bytes: usize,
}

/// The value as the copy the other way reads it, and its [`mark`] when it is a date: both sides of the
/// comparison have the two.
fn read_as(key: &str, value: &BoltType) -> Result<Props> {
    let read = import_value(key, value, &mut Losses::default());
    let read = read.map_err(|e| anyhow::anyhow!("property '{key}': {e}"))?;
    let mut print = vec![(intern(key), read)];
    print.extend(is_a_date(value).then(|| mark(key)));
    Ok(print)
}

/// What tells a date from the text that says it, which an obrain base does not.
fn mark(key: &str) -> (&'static str, Value) {
    (intern(&format!("{key} is a date")), Value::Bool(true))
}

/// The properties of a row of Neo4j, for the comparison.
fn printed(row: &Row) -> Result<Props> {
    let mut marks = Props::new();
    let mark = |key: &str, _: &Value, dated: bool| marks.extend(dated.then(|| mark(key)));
    let mut print = props_of(row, &mut Losses::default(), mark)?;
    print.extend(marks);
    Ok(print)
}

fn render(node: &Node, dates: &Dates) -> Result<Option<Rendered>> {
    // One that does not say its label, which PO cannot read either, is given that of the engine.
    let label = etiquettes::du_lu(node).or_else(|| node.labels.first().map(ToString::to_string));
    let label = label.context("a node without a label")?;
    if forme::is_internal(&label) {
        return Ok(None);
    }
    let held: BTreeMap<&str, &Value> = etiquettes::proprietes(node).collect();
    let vector = forme::vector(&label, &held)?;
    let mut rendered = Rendered {
        properties: BoltMap::default(),
        vector: None,
        print: Props::new(),
        bytes: 0,
        label,
    };
    let own = held.iter().filter(|(key, value)| {
        let replaced = vector.as_ref().is_some_and(|v| v.replaces(key));
        !key.starts_with('_') && !replaced && !forme::is_none(&rendered.label, key, value)
    });
    let mut give = |key: &str, value: &Value| -> Result<()> {
        let at = Place {
            of: &rendered.label,
            number: node.id.0,
            key,
        };
        let given = given_back(value, dates.is_of_node(at, value));
        let given = given.map_err(|e| anyhow::anyhow!("property '{key}': {e}"))?;
        if let Some(given) = given {
            rendered.print.extend(read_as(key, &given)?);
            rendered.bytes += forme::weight(value);
            rendered.properties.put(key.into(), given);
        }
        Ok(())
    };
    for (key, value) in own {
        give(key, value)?;
    }
    if let Some(vector) = vector {
        for (key, value) in &vector.beside {
            give(key, value)?;
        }
        let floats = Value::Vector(vector.values.clone());
        let given = given_back(&floats, false).map_err(anyhow::Error::msg)?;
        let given = given.context("an empty vector")?;
        rendered.print.extend(read_as(vector.key, &given)?);
        rendered.bytes += forme::weight(&floats);
        rendered.vector = Some((vector.key, given));
    }
    Ok(Some(rendered))
}

/// What was given, and where each node of the base is in Neo4j.
#[derive(Default)]
struct Given {
    prints: Prints,
    ids: HashMap<NodeId, i64>,
    /// The nodes that a link which obrain keeps as a name can lead to: by label, property and name.
    named: HashMap<((&'static str, &'static str), String), i64>,
    /// These links: which one, the node that holds it, and the name of the other end.
    said: Vec<(&'static tenus::Link, i64, String)>,
    /// The names of two segments that follow each other.
    follow: Vec<(String, String)>,
}

impl Given {
    fn count(prints: &BTreeMap<String, Print>) -> BTreeMap<String, usize> {
        let prints = prints.iter();
        prints
            .map(|(k, p)| (k.clone(), p.entities as usize))
            .collect()
    }
    fn counts(&self) -> PerTypeCounts {
        PerTypeCounts {
            nodes: Self::count(&self.prints.nodes),
            relationships: Self::count(&self.prints.relationships),
        }
    }
}

/// The nodes waiting for their statement, one batch a label.
struct Waiting {
    batch: Batch,
    nodes: Vec<(NodeId, Rendered)>,
}

/// Where a base goes.
pub(super) struct To<'a> {
    pub graph: &'a Graph,
    pub tuning: &'a Tuning,
    /// A Meilisearch and its key.
    pub search: Option<&'a (String, String)>,
    pub during: Option<&'a DuringReturn>,
}

impl To<'_> {
    fn after(&self, step: &str) -> Result<()> {
        self.during.map_or(Ok(()), |during| during(step))
    }
}

async fn give_nodes(
    to: &To<'_>,
    store: &ObrainGraphStore,
    dates: &Dates,
    given: &mut Given,
) -> Result<()> {
    let mut waiting: BTreeMap<String, Waiting> = BTreeMap::new();
    for id in store.moteur().store().node_ids() {
        let Some(node) = store.moteur().get_node(id) else {
            continue;
        };
        let rendered =
            render(&node, dates).with_context(|| format!("the node {id:?} of the base"))?;
        let Some(rendered) = rendered else { continue };
        let theirs = waiting.entry(rendered.label.clone());
        let theirs = theirs.or_insert_with(|| Waiting {
            batch: Batch::default(),
            nodes: Vec::new(),
        });
        let i = BoltType::from(theirs.nodes.len() as i64);
        let p = BoltType::Map(rendered.properties.clone());
        theirs.batch.push(row([("i", i), ("p", p)]), rendered.bytes);
        theirs.nodes.push((id, rendered));
        if theirs.batch.is_full() {
            let (batch, nodes) = (theirs.batch.take(), std::mem::take(&mut theirs.nodes));
            give_labelled(to.graph, batch, nodes, given).await?;
            to.after("a batch of nodes")?;
        }
    }
    for (_, mut last) in waiting {
        if !last.nodes.is_empty() {
            give_labelled(to.graph, last.batch.take(), last.nodes, given).await?;
            to.after("a batch of nodes")?;
        }
    }
    Ok(())
}

async fn give_labelled(
    graph: &Graph,
    batch: Vec<BoltType>,
    nodes: Vec<(NodeId, Rendered)>,
    given: &mut Given,
) -> Result<()> {
    let label = nodes[0].1.label.clone();
    let cypher = format!(
        "UNWIND $rows AS r CREATE (n:{}) SET n = r.p RETURN r.i AS i, id(n) AS id",
        quoted(&label)
    );
    let ids: HashMap<i64, i64> = run(graph, &cypher, batch).await?.into_iter().collect();
    let names = tenus::names_of(&label);
    let mut vectors: BTreeMap<&'static str, Batch> = BTreeMap::new();
    for (i, (noeud, rendered)) in nodes.into_iter().enumerate() {
        let id = *ids.get(&(i as i64)).context("a node was given no id")?;
        given.ids.insert(noeud, id);
        let print = node_print(&label, id as u64, &rendered.print);
        given
            .prints
            .nodes
            .entry(label.clone())
            .or_default()
            .add(print);
        let said = |key: &str| {
            let mut read = rendered.print.iter();
            let value = read.find(|(k, _)| *k == key).map(|(_, v)| v);
            value
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        };
        for of in &names {
            if let Some(name) = said(of.1) {
                given.named.insert((*of, name), id);
            }
        }
        if let Some(name) = forme::segment(&label, said) {
            given.named.insert((forme::SEGMENT, name), id);
        }
        given.follow.extend(forme::boundary(&label, said));
        for link in tenus::links_of(&label) {
            if let Some(name) = said(link.key) {
                given.said.push((link, id, name));
            }
        }
        if let Some((key, vector)) = rendered.vector {
            let of = vectors.entry(key).or_default();
            of.push(row([("id", id.into()), ("v", vector)]), 0);
        }
    }
    for (key, mut vectors) in vectors {
        let cypher = format!(
            "UNWIND $rows AS r MATCH (n) WHERE id(n) = r.id \
             CALL db.create.setNodeVectorProperty(n, '{key}', r.v) RETURN r.id AS i, id(n) AS id"
        );
        run(graph, &cypher, vectors.take()).await?;
    }
    Ok(())
}

/// The links waiting for their statement, one batch a type.
#[derive(Default)]
struct Links {
    waiting: BTreeMap<String, Batch>,
}

impl Links {
    async fn give(
        &mut self,
        graph: &Graph,
        given: &mut Given,
        (kind, from, to): (&str, i64, i64),
        properties: (BoltMap, Props, usize),
    ) -> Result<()> {
        let (p, print, bytes) = properties;
        let batch = self.waiting.entry(kind.to_string()).or_default();
        let ends = [
            ("s", from.into()),
            ("d", to.into()),
            ("p", BoltType::Map(p)),
        ];
        batch.push(row(ends), bytes);
        let (s, d) = (u32::try_from(from)?, u32::try_from(to)?);
        let print = edge_print(kind, s, d, &print);
        let of = given.prints.relationships.entry(kind.to_string());
        of.or_default().add(print);
        if batch.is_full() {
            let rows = batch.take();
            draw(graph, kind, rows).await?;
        }
        Ok(())
    }
}

async fn draw(graph: &Graph, kind: &str, rows: Vec<BoltType>) -> Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let cypher = format!(
        "UNWIND $rows AS r MATCH (s) WHERE id(s) = r.s MATCH (d) WHERE id(d) = r.d \
         CREATE (s)-[x:{}]->(d) SET x = r.p RETURN r.s AS i, r.d AS id",
        quoted(kind)
    );
    run(graph, &cypher, rows).await?;
    Ok(())
}

async fn give_links(
    to: &To<'_>,
    store: &ObrainGraphStore,
    dates: &Dates,
    given: &mut Given,
) -> Result<()> {
    let (graph, db) = (to.graph, store.moteur());
    let mut links = Links::default();
    // Those that the base draws and names both: the name does not draw them again.
    let mut drawn: HashSet<(String, i64, i64)> = HashSet::new();
    for noeud in db.store().node_ids() {
        let Some(from) = given.ids.get(&noeud).copied() else {
            continue;
        };
        for (_, link) in db.store().edges_from(noeud, Direction::Outgoing) {
            let Some(link) = db.store().get_edge(link) else {
                continue;
            };
            let Some(to) = given.ids.get(&link.dst).copied() else {
                continue;
            };
            let kind = link.edge_type.as_str();
            let ends = (etiquettes::de(db, link.src), etiquettes::de(db, link.dst));
            let (Some(source), Some(destination)) = ends else {
                continue;
            };
            let named = tenus::held_as_a_name(kind, &source, &destination);
            if let Some(named) = named.filter(|_| kind != tenus::DRAWN_TOO) {
                // It comes from the base that was copied, and obrain changes the name alone: once the name
                // says no one, or someone else, this link is no more.
                let (holder, other) = match named.towards_the_holder {
                    true => (link.dst, from),
                    false => (link.src, to),
                };
                let name = PropertyKey::new(named.key);
                let name = db.store().get_node_property(holder, &name);
                let name = name.as_ref().and_then(Value::as_str);
                let leads = |name: &str| given.named.get(&(named.other, name.to_string()));
                let gone = |name| leads(name).is_some_and(|leads| *leads != other);
                if name.is_some_and(|name| name.is_empty() || gone(name)) {
                    continue;
                }
            }
            if named.is_some() || kind == forme::PRECEDES {
                drawn.insert((kind.to_string(), from, to));
            }
            let of = || format!("a link {kind} of the base, from {source} to {destination}");
            let (mut p, mut print, mut bytes) = (BoltMap::default(), Props::new(), 0);
            for (key, value) in link.properties.iter() {
                let key = key.as_str();
                if key.starts_with('_') {
                    continue;
                }
                let at = Place {
                    of: kind,
                    number: link.id.0,
                    key,
                };
                let value_given = given_back(value, dates.is_of_link(at, value));
                let value_given = value_given.map_err(|e| anyhow::anyhow!("property '{key}': {e}"));
                if let Some(value_given) = value_given.with_context(of)? {
                    print.extend(read_as(key, &value_given).with_context(of)?);
                    bytes += forme::weight(value);
                    p.put(key.into(), value_given);
                }
            }
            let along = (kind, from, to);
            links.give(graph, given, along, (p, print, bytes)).await?;
        }
    }
    let named = std::mem::take(&mut given.named);
    let said = std::mem::take(&mut given.said).into_iter();
    let said = said.filter_map(|(link, holder, name)| {
        let other = *named.get(&(link.other, name))?;
        let (from, to) = match link.towards_the_holder {
            true => (other, holder),
            false => (holder, other),
        };
        Some((link.kind, from, to))
    });
    let follow = std::mem::take(&mut given.follow).into_iter();
    let follow = follow.filter_map(|(from, to)| {
        let segment = |name| named.get(&(forme::SEGMENT, name)).copied();
        Some((forme::PRECEDES, segment(from)?, segment(to)?))
    });
    for (kind, from, to) in said.chain(follow) {
        if drawn.insert((kind.to_string(), from, to)) {
            let nothing = (BoltMap::default(), Props::new(), 0);
            links.give(graph, given, (kind, from, to), nothing).await?;
        }
    }
    for (kind, mut last) in links.waiting {
        draw(graph, &kind, last.take()).await?;
        to.after("a batch of links")?;
    }
    Ok(())
}

/// Reads back all that Neo4j holds now, as the copy the other way reads it.
async fn read_back(graph: &Graph, tuning: &Tuning) -> Result<Prints> {
    let greatest = |cypher: &'static str| async move {
        let mut answer = graph.execute(query(cypher)).await?;
        let row = answer.next().await?.context("empty answer")?;
        let max: Option<i64> = row.get("m")?;
        anyhow::Ok(max)
    };
    let mut prints = Prints::default();
    let nodes = greatest("MATCH (n) RETURN max(id(n)) AS m").await?;
    let all = "UNWIND range($a,$b) AS i MATCH (n) WHERE id(n) = i \
               RETURN id(n) AS i, labels(n) AS l, properties(n) AS p";
    let read = Arc::new(|_: usize, rows: Vec<Row>| {
        let mut read: BTreeMap<String, Print> = BTreeMap::new();
        for row in &rows {
            let labels: Vec<String> = row.get("l")?;
            let number = row.get::<i64>("i")? as u64;
            let print = node_print(&labels.join(":"), number, &printed(row)?);
            read.entry(labels.join(":")).or_default().add(print);
        }
        Ok(read)
    });
    if let Some(max) = nodes {
        let ranges = ranges(max, tuning.width);
        let mut read = read_ranges(graph, all.to_string(), ranges, tuning.parallel, read);
        while let Some(read) = read.recv().await {
            for (label, print) in read? {
                prints.nodes.entry(label).or_default().add(print);
            }
        }
    }
    let links = greatest("MATCH ()-[r]->() RETURN max(id(r)) AS m").await?;
    let read = Arc::new(|_: usize, rows: Vec<Row>| {
        let mut read: BTreeMap<String, Print> = BTreeMap::new();
        for row in &rows {
            let kind: String = row.get("t")?;
            let (s, d): (i64, i64) = (row.get("s")?, row.get("d")?);
            let print = edge_print(&kind, u32::try_from(s)?, u32::try_from(d)?, &printed(row)?);
            read.entry(kind).or_default().add(print);
        }
        Ok(read)
    });
    if let Some(max) = links {
        let ranges = ranges(max, tuning.width * 4);
        let every = RELS_BY_RANGE.to_string();
        let mut read = read_ranges(graph, every, ranges, tuning.parallel, read);
        while let Some(read) = read.recv().await {
            for (kind, print) in read? {
                prints.relationships.entry(kind).or_default().add(print);
            }
        }
    }
    Ok(prints)
}

/// Creation dates of the indexes that received documents, keyed by their Meilisearch uid.
type IndexDates = BTreeMap<String, chrono::DateTime<chrono::Utc>>;

/// Gives what is searched and what was said in the conversations.
async fn give_documents(store: &ObrainGraphStore, to: &Indexes) -> Result<(usize, IndexDates)> {
    const AT_A_TIME: usize = 500;
    let search = store.recherche();
    let mut given: BTreeMap<Index, usize> = BTreeMap::new();
    for section in search.sections(AT_A_TIME)? {
        let (index, how_many) = match search.documents(&section)? {
            Documents::Code(page) => {
                to.add(Index::Code, &page).await?;
                (Index::Code, page.len())
            }
            Documents::Decisions(page) => {
                to.add(Index::Decisions, &page).await?;
                (Index::Decisions, page.len())
            }
            Documents::Notes(page) => {
                to.add(Index::Notes, &page).await?;
                (Index::Notes, page.len())
            }
            Documents::Messages(page) => {
                to.add(Index::Messages, &page).await?;
                (Index::Messages, page.len())
            }
        };
        *given.entry(index).or_default() += how_many;
    }
    let receipt = verify_documents(to, &given).await?;
    tracing::info!(?given, "storage way back: the search is given back");
    Ok(receipt)
}

/// Counts matter at handover. Only creation dates survive subsequent writes.
async fn verify_documents(
    to: &Indexes,
    given: &BTreeMap<Index, usize>,
) -> Result<(usize, IndexDates)> {
    let mut created = IndexDates::new();
    for index in Index::ALL {
        let (given, held) = (
            given.get(&index).copied().unwrap_or(0),
            to.held(index).await?,
        );
        ensure!(
            given == held,
            "Meilisearch holds {held} documents of {index:?} out of the {given} given"
        );
        if given > 0 {
            created.insert(index.name(), to.created_at(index).await?);
        }
    }
    Ok((given.values().sum(), created))
}

/// What tells this Neo4j from another.
async fn identity(graph: &Graph) -> Result<String> {
    let mut info = graph
        .execute(query("CALL db.info() YIELD id RETURN id"))
        .await?;
    Ok(info.next().await?.context("empty answer")?.get("id")?)
}

/// Check both destinations before serving, without rewriting the receipt.
pub(super) async fn was_given_here(to: &To<'_>, given: &serde_json::Value) -> Result<()> {
    let here = identity(to.graph).await?;
    let there = given["neo4j"].as_str().unwrap_or("unknown");
    ensure!(here == there, "this Neo4j is {here}, that one was {there}");
    check_search(to.search, given).await
}

async fn check_search(search: Option<&(String, String)>, given: &serde_json::Value) -> Result<()> {
    let documents = given["documents"]
        .as_u64()
        .context("missing or invalid document count in the return marker")?;
    let created = given
        .get("meili_created_at")
        .map(|dates| serde_json::from_value::<IndexDates>(dates.clone()))
        .transpose()
        .context("invalid Meilisearch index creation dates in the return marker")?;
    if let Some(dates) = &created {
        ensure!(
            dates.is_empty() == (documents == 0) && dates.len() as u64 <= documents,
            "inconsistent Meilisearch index creation dates in the return marker"
        );
    }
    if documents == 0 {
        return Ok(());
    }
    let (url, key) = search.context("the Meilisearch that received the documents must be named")?;
    let indexes = Indexes::at(url, key)?;
    if let Some(mut dates) = created {
        for index in Index::ALL {
            let name = index.name();
            if let Some(expected) = dates.remove(&name) {
                let seen = indexes.created_at(index).await?;
                ensure!(seen == expected,
                    "Meilisearch index {name} was created on {seen}, the one given the documents on {expected}");
            }
        }
        ensure!(
            dates.is_empty(),
            "unknown Meilisearch index in the return marker"
        );
        return Ok(());
    }

    // Older receipts recorded only the total. Keep their original check:
    // recording today's dates would falsely vouch for the current destination.
    tracing::warn!("storage way back: legacy return marker has no Meilisearch index creation dates, only a non-empty index can be checked");
    for index in Index::ALL {
        if indexes.held(index).await? > 0 {
            return Ok(());
        }
    }
    anyhow::bail!("the Meilisearch holds nothing, that one was given {documents} documents")
}

/// Gives all that the base `store` holds to this Neo4j and, when one is named, this Meilisearch: both must be
/// empty. Answers how many nodes and links Neo4j was given, and where it all is.
pub(super) async fn give_back(to: &To<'_>, store: &ObrainGraphStore) -> Result<GivenBack> {
    let mut held = to
        .graph
        .execute(query("MATCH (n) RETURN count(n) AS c"))
        .await?;
    let held: i64 = held.next().await?.context("empty answer")?.get("c")?;
    ensure!(
        held == 0,
        "the Neo4j that is named holds {held} nodes: what comes back goes into an empty one"
    );
    let search = match to.search {
        Some((url, key)) => Some(Indexes::empty_at(url, key).await?),
        None => None,
    };
    let quarantined = &store.rapport_d_ouverture().en_quarantaine;
    if !quarantined.is_empty() {
        tracing::warn!(
            ?quarantined,
            "storage way back: nodes that PO cannot read are given as they are"
        );
    }
    let mut given = Given::default();
    let dates = Dates::of(store.chemin())?;
    give_nodes(to, store, &dates, &mut given).await?;
    give_links(to, store, &dates, &mut given).await?;
    let read = read_back(to.graph, to.tuning).await?;
    if let Some(why) = given.prints.first_difference(&read) {
        anyhow::bail!("what Neo4j holds is not what it was given (« source »: given) — {why}");
    }
    to.after("the comparison")?;
    let (documents, meili_created_at) = match search {
        Some(search) => give_documents(store, &search).await?,
        None => (0, IndexDates::new()),
    };
    to.after("the documents")?;
    let counts = given.counts();
    tracing::info!(
        nodes = counts.nodes.values().sum::<usize>(),
        links = counts.relationships.values().sum::<usize>(),
        "storage way back: Neo4j holds all that the base held"
    );
    let neo4j = identity(to.graph).await?;
    Ok(GivenBack {
        counts,
        to: serde_json::json!({ "neo4j": neo4j, "documents": documents, "meili_created_at": meili_created_at }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meilisearch::SearchStore;
    use crate::neo4j::traits::*;
    use crate::notes::{Note, NoteType};
    use crate::protocol::{Protocol, ProtocolRun};
    use uuid::Uuid;

    fn said<'a>(rendered: &'a Rendered, key: &str) -> Option<&'a BoltType> {
        let mut properties = rendered.properties.value.iter();
        properties.find(|(k, _)| k.value == key).map(|(_, v)| v)
    }

    /// Of a base that PO wrote alone: what the adapter would have written, and nothing that is obrain's own.
    #[tokio::test]
    async fn a_node_is_given_as_the_adapter_would_have_written_it() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let project = crate::test_helpers::test_project();
        store.create_project(&project).await.unwrap();
        let note = Note::new(Some(project.id), NoteType::Tip, "a tip".into(), "me".into());
        store.create_note(&note).await.unwrap();
        let protocol = Protocol::new(Some(project.id), "to read again", Uuid::new_v4());
        store.upsert_protocol(&protocol).await.unwrap();
        let run = ProtocolRun::new(protocol.id, protocol.entry_state, "start");
        store.create_protocol_run(&run).await.unwrap();
        store
            .set_note_embedding(note.id, &[0.5, 0.1], "a model")
            .await
            .unwrap();
        store.recherche().rebatir().await.unwrap();
        assert_eq!(
            store
                .recherche()
                .get_notes_stats()
                .await
                .unwrap()
                .total_documents,
            1
        );

        let dates = Dates::of(store.chemin()).unwrap();
        let nodes = store.moteur().store().node_ids().into_iter();
        let nodes = nodes.filter_map(|id| render(&store.moteur().get_node(id)?, &dates).unwrap());
        let nodes: BTreeMap<String, Rendered> = nodes.map(|n| (n.label.clone(), n)).collect();
        assert_eq!(
            nodes.keys().collect::<Vec<_>>(),
            ["Note", "Project", "Protocol", "ProtocolRun"]
        );
        for rendered in nodes.values() {
            let keys = rendered.properties.value.keys();
            assert!(keys.clone().count() > 5 && keys.clone().all(|k| !k.value.starts_with('_')));
            assert!(matches!(said(rendered, "id"), Some(BoltType::String(_))));
        }
        for label in ["Note", "Project"] {
            let created = said(&nodes[label], "created_at");
            assert!(matches!(created, Some(BoltType::DateTime(_))), "{label}");
        }
        // The run is of no project of its own, and its protocol is of one; the note was confirmed by nobody.
        let run = &nodes["ProtocolRun"];
        assert!(said(run, "project_id").is_none() && said(run, "plan_id") == Some(&"".into()));
        assert!(said(&nodes["Protocol"], "project_id").is_some());
        let note = &nodes["Note"];
        assert!(["human_confirmed_at", "valid_from", "valid_until"]
            .iter()
            .all(|key| said(note, key).is_none()));
        assert_eq!(said(note, "embedding_model"), Some(&"a model".into()));
        assert!(matches!(
            said(note, "embedded_at"),
            Some(BoltType::DateTime(_))
        ));
        let floats = vec![0.5, f64::from(0.1_f32)].into();
        assert_eq!(note.vector, Some(("embedding", floats)));
        assert!(
            note.print.iter().any(|(key, _)| *key == "embedding"),
            "it is read back too"
        );
    }
}

#[cfg(test)]
mod search_receipt_tests {
    use super::*;
    use serde_json::json;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const FIRST: &str = "2026-03-16T08:13:14.123456789Z";
    const LATER: &str = "2026-03-16T08:13:14.123456790Z";

    async fn stats(server: &MockServer, uid: &str, count: usize) {
        let answer = json!({"numberOfDocuments": count, "isIndexing": false, "fieldDistribution": {},
            "numberOfEmbeddings": 0, "numberOfEmbeddedDocuments": 0, "rawDocumentDbSize": 0,
            "avgDocumentSize": 0});
        Mock::given(method("GET"))
            .and(path(format!("/indexes/{uid}/stats")))
            .respond_with(ResponseTemplate::new(200).set_body_json(answer))
            .mount(server)
            .await;
    }

    async fn metadata(server: &MockServer, uid: &str, created: &str, updated: &str) {
        let answer = json!({"uid":uid,"createdAt":created,"updatedAt":updated,"primaryKey":"id"});
        Mock::given(method("GET"))
            .and(path(format!("/indexes/{uid}")))
            .respond_with(ResponseTemplate::new(200).set_body_json(answer))
            .mount(server)
            .await;
    }

    #[tokio::test]
    async fn only_populated_indexes_are_recorded_and_later_writes_do_not_invalidate_them() {
        let server = MockServer::start().await;
        let search = (server.uri(), "fixture".to_owned());
        let client = Indexes::at(&search.0, &search.1).unwrap();
        let given = BTreeMap::from([(Index::Code, 1), (Index::Notes, 2)]);
        for index in Index::ALL {
            stats(
                &server,
                &index.name(),
                given.get(&index).copied().unwrap_or_default(),
            )
            .await;
        }
        metadata(&server, "code", FIRST, FIRST).await;
        metadata(&server, "notes", FIRST, FIRST).await;
        let (documents, dates) = verify_documents(&client, &given).await.unwrap();
        assert_eq!(documents, 3);
        assert_eq!(json!(dates), json!({"code":FIRST,"notes":FIRST}));
        let receipt = json!({"documents":documents,"meili_created_at":dates});

        server.reset().await;
        metadata(&server, "code", FIRST, LATER).await;
        metadata(
            &server,
            "notes",
            "2026-03-16T09:13:14.123456789+01:00",
            LATER,
        )
        .await;
        check_search(Some(&search), &receipt).await.unwrap();
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 2);
        assert!(requests
            .iter()
            .all(|r| r.method.as_str() == "GET" && !r.url.path().ends_with("/stats")));
    }

    #[tokio::test]
    async fn a_matching_first_index_does_not_hide_a_recreated_or_missing_second_one() {
        let server = MockServer::start().await;
        let search = (server.uri(), "fixture".to_owned());
        let receipt = json!({"documents":3,"meili_created_at":{"code":FIRST,"notes":FIRST}});
        for missing in [false, true] {
            server.reset().await;
            stats(&server, "code", 1).await;
            stats(&server, "notes", 2).await;
            metadata(&server, "code", FIRST, FIRST).await;
            if missing {
                let absent = json!({"message":"absent","code":"index_not_found","type":"invalid_request","link":""});
                Mock::given(method("GET"))
                    .and(path("/indexes/notes"))
                    .respond_with(ResponseTemplate::new(404).set_body_json(absent))
                    .mount(&server)
                    .await;
            } else {
                metadata(&server, "notes", LATER, LATER).await;
            }
            let err = check_search(Some(&search), &receipt).await.unwrap_err();
            assert!(
                err.to_string().contains("Meilisearch index notes"),
                "{err:#}"
            );
        }
    }

    #[tokio::test]
    async fn only_an_absent_field_can_use_the_legacy_non_empty_check() {
        let server = MockServer::start().await;
        let search = (server.uri(), "fixture".to_owned());
        let legacy = json!({"documents":3});
        stats(&server, "code", 1).await;
        check_search(Some(&search), &legacy).await.unwrap();
        for dates in [
            json!(null),
            json!({}),
            json!({"notes":"?"}),
            json!({"elsewhere":FIRST}),
        ] {
            let bad = json!({"documents":3,"meili_created_at":dates});
            assert!(check_search(Some(&search), &bad).await.is_err());
        }
        server.reset().await;
        for index in Index::ALL {
            stats(&server, &index.name(), 0).await;
        }
        assert!(check_search(Some(&search), &legacy).await.is_err());
        check_search(None, &json!({"documents":0,"meili_created_at":{}}))
            .await
            .unwrap();
        check_search(None, &json!({"documents":0})).await.unwrap();
    }
}
