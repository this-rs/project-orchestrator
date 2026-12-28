//! The real data copy of the startup switch: Neo4j → obrain
//! (feature `obrain-backend`), and the way back (`retour.rs`). It implements [`Migrator`], the seam
//! `storage::migrate::run_startup_migration` drives; the gate, the per-type
//! verification, the marker and the decision stay in `migrate.rs`.
//!
//! Ported from the measured spike (`spike-migrateur`, ~3 500 lines, measured on
//! a 33 GB production copy). Differences with the spike, all on purpose:
//!
//! - **no absolute path, no external checkout**: the engine is the one pinned
//!   in `Cargo.toml`, the Neo4j driver is the vendored, sign-correct neo4rs
//!   (`vendor/neo4rs/PATCH.md`: the integers -16..=-1 used to be read 240..=255);
//! - **the copy only READS the source**: `MATCH … RETURN` and nothing else. What PO
//!   repairs there each time it starts is repaired first ([`Migrator::repair_source`]),
//!   by PO's own code: nothing makes these repairs once the data is on obrain;
//! - **a content fingerprint is part of the verification** (see below), where the
//!   spike's oracle was a separate, sampled, manual tool.
//!
//! # What the copy checks, and what it does not
//!
//! Two layers, both before PO may switch:
//!
//! 1. [`Migrator::copy`] ends by reading the base back FROM DISK (every node and
//!    every link slot, independently of the engine's counters) and comparing, per
//!    label and per relationship type, the number of entities, the number of
//!    properties and an order-independent hash of `(key, value)` pairs (plus the
//!    two ends of a link) with what the source side computed on the converted
//!    values it handed to the engine. A difference fails the copy with the label
//!    named — PO then stays on the source (`migrate::copy_and_verify`).
//! 2. `migrate::verify_by_type` compares the SOURCE per-type counts (read from
//!    Neo4j) with the engine's own per-type counters ([`Migrator::target_counts`]).
//!
//! The fingerprint proves the engine stored what this module gave it. It does
//! NOT prove that the Bolt → obrain conversion is faithful to Neo4j's own view
//! of the value: that is the spike's oracle (`valueType()` / `toString()` computed
//! by the server, run by hand on the 33 GB copy: 1 649 integers checked, which
//! is how the neo4rs defect was found). The conversion is covered by unit tests
//! (`conv.rs`), and what it cannot keep refuses the copy by name ([`Losses`]).
//!
//! Limits inherited from the engine's bulk path: one label per node (a node with
//! several labels refuses the copy by name), and the whole relationship list is
//! held in memory while the structure is written. The engine has 64 labels at most:
//! those that PO does not hold in numbers share one ([`crate::obrain::etiquettes`]).

mod conv;
mod dates;
mod retour;
mod target;

use super::migrate::{GivenBack, Migrator, PerTypeCounts};
use crate::meilisearch::KeptMessages;
use crate::neo4j::client::Neo4jClient;
use crate::obrain::ObrainSearchStore;
use anyhow::{Context, Result};
use conv::{import_value, Losses};
use dates::{Dates, Place};
use neo4rs::{query, BoltType, ConfigBuilder, Graph, Row};
use nexus_claude::memory::MemoryProvider;
use obrain_common::types::Value;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use target::{edge_print, node_print, Print, Prints, Props, TargetWriter};

const NODES_BY_RANGE: &str = "UNWIND range($a,$b) AS i MATCH (n) WHERE id(n) = i";
const RELS_BY_RANGE: &str = "UNWIND range($a,$b) AS i MATCH (s)-[r]->(d) WHERE id(r) = i \
     RETURN id(r) AS i, id(s) AS s, id(d) AS d, type(r) AS t, properties(r) AS p";

/// How the copy reads and writes. The defaults are the spike's measured ones.
#[derive(Debug, Clone)]
pub struct Tuning {
    /// Parallel Bolt connections.
    pub parallel: usize,
    /// Identifiers per range read.
    pub width: i64,
    /// Nodes per property batch written to the engine.
    pub batch: usize,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            parallel: 4,
            width: 20_000,
            batch: 20_000,
        }
    }
}

/// The Neo4j → obrain migrator.
pub struct Neo4jToObrain {
    uri: String,
    user: String,
    password: String,
    tuning: Tuning,
    messages: Option<(String, String)>,
    after_write: Option<AfterWrite>,
    before_properties: Option<BeforeProperties>,
    during_return: Option<DuringReturn>,
}

/// A TEST SEAM: awaited after the identifiers and the structure are read and
/// before the node properties are, so a test can change the live source in
/// between. Production never sets it.
pub type BeforeProperties =
    Arc<dyn Fn() -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>> + Send + Sync>;

/// A TEST SEAM: runs between the write of the base and its read-back, so a test
/// can tamper with the written base and prove the read-back notices. Production
/// never sets it.
pub type AfterWrite = Arc<dyn Fn(&Path) -> Result<()> + Send + Sync>;

/// A TEST SEAM: told each step of a way back once it is done, which an error stops there. Production never
/// sets it.
pub type DuringReturn = Arc<dyn Fn(&str) -> Result<()> + Send + Sync>;

impl Neo4jToObrain {
    pub fn new(uri: &str, user: &str, password: &str) -> Self {
        Self {
            uri: uri.to_string(),
            user: user.to_string(),
            password: password.to_string(),
            tuning: Tuning::default(),
            messages: None,
            after_write: None,
            before_properties: None,
            during_return: None,
        }
    }

    /// Install the test seam [`BeforeProperties`].
    pub fn with_before_properties(mut self, hook: BeforeProperties) -> Self {
        self.before_properties = Some(hook);
        self
    }

    /// Install the test seam [`DuringReturn`].
    pub fn with_during_return(mut self, hook: DuringReturn) -> Self {
        self.during_return = Some(hook);
        self
    }

    /// Install the test seam [`AfterWrite`].
    pub fn with_after_write(mut self, hook: AfterWrite) -> Self {
        self.after_write = Some(hook);
        self
    }

    /// Also copy what is said in the conversations, which is not in the graph but in this Meilisearch.
    pub fn with_messages(mut self, url: &str, key: &str) -> Self {
        self.messages = Some((url.to_string(), key.to_string()));
        self
    }

    /// The migrator for the Neo4j and the Meilisearch the configuration names (`neo4j.*`, `meilisearch.*`).
    pub fn from_config(config: &crate::Config) -> Self {
        Self::new(
            &config.neo4j_uri,
            &config.neo4j_user,
            &config.neo4j_password,
        )
        .with_messages(&config.meilisearch_url, &config.meilisearch_key)
    }

    pub fn with_tuning(mut self, tuning: Tuning) -> Self {
        self.tuning = tuning;
        self
    }

    fn way_back<'a>(&'a self, graph: &'a Graph) -> retour::To<'a> {
        retour::To {
            graph,
            tuning: &self.tuning,
            search: self.messages.as_ref(),
            during: self.during_return.as_ref(),
        }
    }

    async fn connect(&self) -> Result<Graph> {
        let config = ConfigBuilder::new()
            .uri(self.uri.as_str())
            .user(self.user.as_str())
            .password(self.password.as_str())
            .max_connections(self.tuning.parallel.max(1))
            .fetch_size(1000)
            .build()
            .context("building the Neo4j configuration")?;
        // `Graph::connect` is lazy and neo4rs retries with growing delays: probe
        // with a bounded `RETURN 1`, so an unreachable source is a named error.
        let probe = async {
            let graph = Graph::connect(config).await?;
            graph.run(query("RETURN 1")).await?;
            Ok::<_, neo4rs::Error>(graph)
        };
        match tokio::time::timeout(std::time::Duration::from_secs(30), probe).await {
            Ok(Ok(g)) => Ok(g),
            Ok(Err(e)) => anyhow::bail!("Neo4j source {} unreachable: {e}", self.uri),
            Err(_) => anyhow::bail!("Neo4j source {} gave no answer within 30 s", self.uri),
        }
    }
}

async fn counts(graph: &Graph, cypher: &str) -> Result<BTreeMap<String, usize>> {
    let mut stream = graph.execute(query(cypher)).await?;
    let mut out = BTreeMap::new();
    while let Some(row) = stream.next().await? {
        let name: Option<String> = row.get("k")?;
        let name = name.context(
            "a node without any label cannot be copied (the obrain bulk import is one label per node)",
        )?;
        out.insert(name, row.get::<i64>("c")? as usize);
    }
    Ok(out)
}

/// The properties of a row; `each` is told every value, and whether it is a date in Neo4j.
fn props_of(
    row: &Row,
    losses: &mut Losses,
    mut each: impl FnMut(&str, &Value, bool),
) -> Result<Props> {
    // A row that does not carry its properties as a map is a FAILED READ, not an
    // entity without properties: reading it as empty would make the fingerprint
    // agree on a loss.
    let map = match row.get::<BoltType>("p") {
        Ok(BoltType::Map(m)) => m,
        Ok(other) => anyhow::bail!("the properties of a row are not a map ({other:?})"),
        Err(e) => anyhow::bail!("the properties of a row cannot be read: {e}"),
    };
    let mut props = Props::with_capacity(map.value.len());
    for (k, v) in &map.value {
        let value = import_value(k.value.as_str(), v, losses)
            .map_err(|e| anyhow::anyhow!("property '{}': {e}", k.value))?;
        each(&k.value, &value, is_a_date(v));
        props.push((intern(&k.value), value));
    }
    Ok(props)
}

fn is_a_date(value: &BoltType) -> bool {
    match value {
        BoltType::DateTime(_) => true,
        BoltType::List(list) => matches!(list.value.first(), Some(BoltType::DateTime(_))),
        _ => false,
    }
}

/// Property keys interned once per process: the engine's bulk API takes `&str`,
/// and a base has a few hundred distinct keys.
fn intern(name: &str) -> &'static str {
    use std::sync::{Mutex, OnceLock};
    static TABLE: OnceLock<Mutex<std::collections::HashMap<String, &'static str>>> =
        OnceLock::new();
    let mut t = TABLE.get_or_init(Default::default).lock().unwrap();
    if let Some(s) = t.get(name) {
        return s;
    }
    let s: &'static str = Box::leak(name.to_string().into_boxed_str());
    t.insert(name.to_string(), s);
    s
}

/// `[0, max]` cut into closed ranges of `width` identifiers.
fn ranges(max: i64, width: i64) -> Vec<(i64, i64)> {
    let mut v = Vec::new();
    let mut a = 0;
    while a <= max {
        v.push((a, (a + width - 1).min(max)));
        a += width;
    }
    v
}

/// Read `ranges` over `parallel` connections. Each range comes back whole to
/// `process`; results go on a bounded channel, so a slow consumer slows the read
/// instead of letting memory grow. A failure stops that reader and is delivered.
fn read_ranges<T: Send + 'static>(
    graph: &Graph,
    cypher: String,
    ranges: Vec<(i64, i64)>,
    parallel: usize,
    process: Arc<dyn Fn(usize, Vec<Row>) -> Result<T> + Send + Sync>,
) -> tokio::sync::mpsc::Receiver<Result<T>> {
    let (tx, rx) = tokio::sync::mpsc::channel(parallel.max(1));
    let ranges = Arc::new(ranges);
    let next = Arc::new(AtomicUsize::new(0));
    for _ in 0..parallel.max(1) {
        let (graph, cypher, ranges, next, process, tx) = (
            graph.clone(),
            cypher.clone(),
            ranges.clone(),
            next.clone(),
            process.clone(),
            tx.clone(),
        );
        // KNOWN LIMIT: the `JoinHandle` is dropped, not awaited. A panic inside a
        // reader (e.g. a panicking `BoltTime` conversion in `conv.rs`) closes
        // that reader early and TRUNCATES the read silently — the channel just
        // delivers fewer results. The fingerprint does NOT catch this: it is
        // computed from the same rows that were read, so both sides agree on the
        // truncated set. Only the per-type count check (`source_counts` against
        // `target_counts` in `copy_and_verify`) catches it. The panic itself is
        // never named.
        tokio::spawn(async move {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(a, b)) = ranges.get(i) else { break };
                let result: Result<T> = async {
                    let mut stream = graph
                        .execute(query(&cypher).param("a", a).param("b", b))
                        .await?;
                    let mut rows = Vec::new();
                    while let Some(r) = stream.next().await? {
                        rows.push(r);
                    }
                    process(i, rows)
                }
                .await;
                let failed = result.is_err();
                if tx.send(result).await.is_err() || failed {
                    break;
                }
            }
        });
    }
    rx
}

/// Interned names → compact index.
#[derive(Default)]
struct Names(std::sync::Mutex<Vec<String>>);

impl Names {
    /// Intern a name to a compact `u16` index, refusing (not truncating) past
    /// 65 535 distinct labels or relationship types.
    fn index(&self, name: &str) -> Result<u16> {
        let mut v = self.0.lock().unwrap();
        if let Some(i) = v.iter().position(|n| n == name) {
            return u16::try_from(i)
                .map_err(|_| anyhow::anyhow!("more than 65 535 distinct labels/types"));
        }
        v.push(name.to_string());
        u16::try_from(v.len() - 1)
            .map_err(|_| anyhow::anyhow!("more than 65 535 distinct labels/types"))
    }
    fn list(&self) -> Vec<String> {
        self.0.lock().unwrap().clone()
    }
}

/// One node batch read: first slot, properties, losses, fingerprint by label, dates.
type NodeBatch = (u32, Vec<Props>, Losses, BTreeMap<String, Print>, Dates);

struct RelRead {
    id: i64,
    src: i64,
    dst: i64,
    kind: u16,
    props: Props,
}

/// The named losses that must fail the copy, checked as early as they are known:
/// a refused loss (`named_zone`, `local_datetime`, …) is detected during the
/// property read, minutes in, not after the hours the write would have taken.
/// The final gate stays in [`Neo4jToObrain::copy`].
fn check_no_refusal(losses: &Losses) -> Result<()> {
    if let Some(why) = losses.refusal() {
        anyhow::bail!("the copy would lose information — {why}");
    }
    Ok(())
}

/// The copy proper: the source `graph` into the empty directory `dest`. Returns
/// the fingerprint the source side computed, and the number of node and link
/// slots written. What the source had as dates is written beside the base.
async fn copy_into(
    graph: &Graph,
    tuning: &Tuning,
    before_properties: Option<&BeforeProperties>,
    dest: &Path,
) -> Result<(Prints, u64, u64, Losses)> {
    let (mut losses, mut dates) = (Losses::default(), Dates::default());
    let mut expected = Prints::default();
    let (parallel, width, batch) = (
        tuning.parallel.max(1),
        tuning.width.max(1),
        tuning.batch.max(1),
    );

    // Phase A — identifiers and label of every node (no properties).
    let mut f = graph
        .execute(query("MATCH (n) RETURN max(id(n)) AS m"))
        .await?;
    let max_node: Option<i64> = f.next().await?.context("empty answer")?.get("m")?;
    let labels = Arc::new(Names::default());
    let l2 = labels.clone();
    let node_query = format!("{NODES_BY_RANGE} RETURN id(n) AS i, labels(n) AS l");
    let process = Arc::new(
        move |_i: usize, rows: Vec<Row>| -> Result<Vec<(i64, u16)>> {
            let mut v = Vec::with_capacity(rows.len());
            for row in &rows {
                let ls: Vec<String> = row.get("l")?;
                anyhow::ensure!(
                    ls.len() == 1,
                    "node {}: {} labels {:?} (the obrain bulk import is one label per node; the \
                 copy refuses it rather than dropping a label)",
                    row.get::<i64>("i")?,
                    ls.len(),
                    ls
                );
                v.push((row.get::<i64>("i")?, l2.index(&ls[0])?));
            }
            Ok(v)
        },
    );
    let mut nodes: Vec<(i64, u16)> = Vec::new();
    if let Some(max) = max_node {
        let mut rx = read_ranges(graph, node_query, ranges(max, width), parallel, process);
        while let Some(r) = rx.recv().await {
            nodes.extend(r?);
        }
    }
    nodes.sort_unstable_by_key(|n| n.0);
    let node_ids: Arc<Vec<i64>> = Arc::new(nodes.iter().map(|n| n.0).collect());
    let label_names = labels.list();
    let label_names = Arc::new(label_names);
    let node_label: Arc<Vec<u16>> = Arc::new(nodes.iter().map(|n| n.1).collect());
    drop(nodes);

    // Phase B — every relationship, with its properties.
    let mut f = graph
        .execute(query("MATCH ()-[r]->() RETURN max(id(r)) AS m"))
        .await?;
    let max_rel: Option<i64> = f.next().await?.context("empty answer")?.get("m")?;
    let types = Arc::new(Names::default());
    let t2 = types.clone();
    let process = Arc::new(
        move |_i: usize, rows: Vec<Row>| -> Result<(Vec<RelRead>, Losses, Dates)> {
            let (mut v, mut losses) = (Vec::with_capacity(rows.len()), Losses::default());
            let mut dates = Dates::default();
            for row in &rows {
                let (id, kind): (i64, String) = (row.get("i")?, row.get("t")?);
                let (of, number) = (kind.as_str(), id as u64);
                let note = |key: &str, value: &Value, dated: bool| {
                    dates.note_of_link(Place { of, number, key }, value, dated)
                };
                v.push(RelRead {
                    id,
                    src: row.get("s")?,
                    dst: row.get("d")?,
                    kind: t2.index(&kind)?,
                    props: props_of(row, &mut losses, note)?,
                });
            }
            Ok((v, losses, dates))
        },
    );
    let mut rels: Vec<RelRead> = Vec::new();
    if let Some(max) = max_rel {
        let mut rx = read_ranges(
            graph,
            RELS_BY_RANGE.to_string(),
            ranges(max, width * 4),
            parallel,
            process,
        );
        while let Some(r) = rx.recv().await {
            let (v, l, d) = r?;
            rels.extend(v);
            losses.add(&l);
            dates.add(d);
            check_no_refusal(&losses)?;
        }
    }
    rels.sort_unstable_by_key(|r| r.id);
    // From here on, a link is known by its slot in the base.
    dates.renumber_the_links(|id| {
        let rank = rels.binary_search_by_key(&(id as i64), |r| r.id);
        rank.map_or(id, |rank| rank as u64 + 1)
    });
    let type_names = types.list();
    let slot = |id: i64| {
        node_ids
            .binary_search(&id)
            .ok()
            .and_then(|k| u32::try_from(k).ok()?.checked_add(1))
    };
    let (mut src, mut dst, mut kinds) = (Vec::new(), Vec::new(), Vec::new());
    let mut rel_props: Vec<Props> = Vec::with_capacity(rels.len());
    for r in rels {
        let (Some(s), Some(d)) = (slot(r.src), slot(r.dst)) else {
            anyhow::bail!(
                "relationship {}: an end ({} or {}) is not a node read in phase A (did the \
                 source change during the copy?)",
                r.id,
                r.src,
                r.dst
            );
        };
        let type_name = &type_names[r.kind as usize];
        expected
            .relationships
            .entry(type_name.clone())
            .or_default()
            .add(edge_print(type_name, s, d, &r.props));
        src.push(s);
        dst.push(d);
        kinds.push(r.kind);
        rel_props.push(r.props);
    }
    let (n_nodes, n_links) = (node_ids.len() as u64, src.len() as u64);

    // Phase C — structure, then the PO base marker is written at the end.
    let writer = Arc::new(TargetWriter::create(dest)?);
    if n_nodes > 0 {
        let w = writer.clone();
        let (ln, lk, tn) = (label_names.clone(), node_label.clone(), type_names.clone());
        let (s, d, k) = (src, dst, kinds);
        let (n, m) = tokio::task::spawn_blocking(move || {
            let label_refs: Vec<&str> = lk.iter().map(|i| ln[*i as usize].as_str()).collect();
            let type_refs: Vec<&str> = k.iter().map(|i| tn[*i as usize].as_str()).collect();
            w.structure(&label_refs, &s, &d, &type_refs)
        })
        .await??;
        anyhow::ensure!(
            n as u64 == n_nodes && m == n_links,
            "bulk_import_refs wrote {n} nodes and {m} links, expected {n_nodes} and {n_links}"
        );
    }

    if let Some(hook) = before_properties {
        hook().await;
    }

    // Phase D — node properties, read and written in batches.
    let nb = node_ids.len();
    let batches: Vec<(i64, i64)> = (0..nb.div_ceil(batch))
        .map(|k| (node_ids[k * batch], node_ids[((k + 1) * batch).min(nb) - 1]))
        .collect();
    let prop_query = format!("{NODES_BY_RANGE} RETURN id(n) AS i, properties(n) AS p");
    let (ids2, lk2, ln2) = (node_ids.clone(), node_label.clone(), label_names.clone());
    let process = Arc::new(move |k: usize, rows: Vec<Row>| -> Result<NodeBatch> {
        let first = k * batch;
        let size = batch.min(ids2.len() - first);
        let mut packet: Vec<Props> = vec![Props::new(); size];
        let mut seen = vec![false; size];
        let (mut losses, mut dates) = (Losses::default(), Dates::default());
        for row in &rows {
            let id: i64 = row.get("i")?;
            let rank = ids2.binary_search(&id).map_err(|_| {
                anyhow::anyhow!("node {id} was not read in phase A (did the source change?)")
            })?;
            anyhow::ensure!(
                (first..first + size).contains(&rank),
                "node {id} answered outside its batch"
            );
            let (of, number) = (ln2[lk2[rank] as usize].as_str(), rank as u64 + 1);
            let note = |key: &str, value: &Value, dated: bool| {
                dates.note_of_node(Place { of, number, key }, value, dated)
            };
            packet[rank - first] = props_of(row, &mut losses, note)?;
            seen[rank - first] = true;
        }
        // The source is read live, not frozen: a node deleted since phase A is
        // DETECTED here (every expected node must answer) and fails the copy by
        // name, instead of being written empty.
        if let Some(missing) = seen.iter().position(|s| !s) {
            anyhow::bail!(
                "node {} was read in phase A but did not answer in phase D: it was deleted \
                 from the source during the copy",
                ids2[first + missing]
            );
        }
        let mut prints: BTreeMap<String, Print> = BTreeMap::new();
        for (i, props) in packet.iter().enumerate() {
            let name = &ln2[lk2[first + i] as usize];
            prints.entry(name.clone()).or_default().add(node_print(
                name,
                (first + i + 1) as u64,
                props,
            ));
        }
        Ok((first as u32 + 1, packet, losses, prints, dates))
    });
    if nb > 0 {
        let mut rx = read_ranges(graph, prop_query, batches, parallel, process);
        while let Some(r) = rx.recv().await {
            let (first, packet, l, prints, d) = r?;
            losses.add(&l);
            dates.add(d);
            check_no_refusal(&losses)?;
            for (name, p) in prints {
                expected.nodes.entry(name).or_default().add(p);
            }
            let w = writer.clone();
            let (ln, lk) = (label_names.clone(), node_label.clone());
            tokio::task::spawn_blocking(move || {
                let theirs = lk[first as usize - 1..][..packet.len()].iter();
                let labels: Vec<&str> = theirs.map(|l| ln[*l as usize].as_str()).collect();
                w.node_props(first, &labels, packet)
            })
            .await??;
        }
    }

    // Phase E — relationship properties, by dense batches of slots.
    let mut first = 1usize;
    for chunk in rel_props.chunks(batch) {
        let w = writer.clone();
        let chunk = chunk.to_vec();
        let at = first as u32;
        tokio::task::spawn_blocking(move || w.edge_props(at, &chunk)).await??;
        first += batch;
    }

    // Phase F — durability (checkpoint and close). The PO marker is NOT written
    // here: it goes in only after the read-back and the fingerprint comparison.
    let w = Arc::try_unwrap(writer)
        .map_err(|_| anyhow::anyhow!("internal: the target writer is still shared"))?;
    tokio::task::spawn_blocking(move || w.finish()).await??;
    dates.write_beside(dest)?;
    Ok((expected, n_nodes, n_links, losses))
}

/// What follows the write, on the written base `dest`: the read-back from disk
/// and the fingerprint comparison, then the opening check.
///
/// The opening check is what makes "zero quarantine" a PRODUCTION rule and not
/// only a test: the read-back uses the raw engine and sees nothing of PO's
/// indexes, while the real start (`StorageBackend`) merely LOGS a non-empty
/// opening report. So the copy is opened here the way PO opens it
/// (`ObrainGraphStore::open`) and refused if that open has to quarantine or
/// repair anything. PO's own base marker has to be written first (PO's open
/// refuses a base without it); it is removed again on a refusal, and the caller
/// cleans the directory.
async fn finish_copy(dest: &Path, expected: &Prints, nodes: u64, links: u64) -> Result<()> {
    let dest = dest.to_path_buf();
    let read_dest = dest.clone();
    let read =
        tokio::task::spawn_blocking(move || target::read_back(&read_dest, nodes, links)).await??;
    if let Some(why) = expected.first_difference(&read) {
        anyhow::bail!("content fingerprint mismatch after the copy — {why}");
    }
    // The base is PO's only once the content fingerprint agrees: the marker
    // is written (atomically) AFTER verification, so a copy interrupted
    // before this point leaves a base without the marker, and the direct
    // open (`storage.backend = obrain` without `migration.from`) refuses it.
    // The fingerprint says the engine holds what it was given (not that the
    // copy is identical to the source: see the module doc).
    let marked = dest.clone();
    tokio::task::spawn_blocking(move || crate::obrain::write_base_marker(&marked)).await??;
    let opened = dest.clone();
    let report = tokio::task::spawn_blocking(move || target::opening_report(&opened)).await??;
    if !report.est_net() {
        let _ = std::fs::remove_file(dest.join(crate::obrain::MARQUEUR_PO));
        anyhow::bail!(
            "the copy is not clean when PO opens it — quarantined nodes: [{}]; opening report: \
             {report:?}",
            report.en_quarantaine.join("; ")
        );
    }
    tracing::info!(
        nodes,
        links,
        steps_without_a_task = ?report.etapes_sans_tache,
        "storage migration: content fingerprint verified, PO opens the copy with nothing to repair"
    );
    Ok(())
}

/// All that was said in the conversations, a page at a time.
async fn copy_messages(kept: &KeptMessages, to: &ObrainSearchStore) -> Result<usize> {
    const AT_A_TIME: usize = 1000;
    let mut copied = 0;
    loop {
        let (page, total) = kept.page(copied, AT_A_TIME).await?;
        if page.is_empty() {
            anyhow::ensure!(copied == total, "{copied} messages read out of {total}");
            return Ok(copied);
        }
        to.store_messages(&page).await?;
        copied += page.len();
    }
}

#[async_trait::async_trait]
impl Migrator for Neo4jToObrain {
    async fn repair_source(&self) -> Result<()> {
        let source = Neo4jClient::new(&self.uri, &self.user, &self.password).await?;
        // The files take their identity from the canonical root, which the repairs read.
        source.ensure_project_canonical_paths().await?;
        let repairs = source.run_data_migrations().await;
        let failed = repairs.iter().filter_map(|r| {
            let why = r.error.as_deref()?;
            Some(format!("{}: {why}", r.id))
        });
        let failed = failed.collect::<Vec<_>>();
        anyhow::ensure!(failed.is_empty(), "{}", failed.join("; "));
        let made: Vec<_> = repairs
            .iter()
            .filter(|r| r.processed > 0)
            .map(|r| (&r.id, r.processed))
            .collect();
        tracing::info!(?made, "storage migration: the source is repaired");
        Ok(())
    }

    async fn source_counts(&self) -> Result<PerTypeCounts> {
        let graph = self.connect().await?;
        Ok(PerTypeCounts {
            nodes: counts(&graph, "MATCH (n) RETURN labels(n)[0] AS k, count(*) AS c").await?,
            relationships: counts(
                &graph,
                "MATCH ()-[r]->() RETURN type(r) AS k, count(*) AS c",
            )
            .await?,
        })
    }

    async fn copy(&self, dest: &Path) -> Result<()> {
        let graph = self.connect().await?;
        let (expected, nodes, links, losses) =
            copy_into(&graph, &self.tuning, self.before_properties.as_ref(), dest).await?;
        // `copy_into` already bails at the first named loss (see
        // `check_no_refusal`); this is the final gate, kept explicit.
        if let Some(why) = losses.refusal() {
            anyhow::bail!("the copy would lose information — {why}");
        }
        if losses != Losses::default() {
            tracing::info!(?losses, "storage migration: values kept in another form");
        }
        if let Some(hook) = &self.after_write {
            hook(dest)?;
        }
        finish_copy(dest, &expected, nodes, links).await
    }

    /// The graph has nothing of what Meilisearch held: the notes, the decisions and the files are searched
    /// from documents of their own, written here from the copy.
    async fn complete(&self, dest: &Path) -> Result<()> {
        use crate::obrain::{Creation, ObrainGraphStore};
        let dest = dest.to_path_buf();
        let store =
            tokio::task::spawn_blocking(move || ObrainGraphStore::open(dest, Creation::Interdite))
                .await??;
        let events = store.reprendre_les_conversations().await?;
        let search = store.recherche();
        let written = search.rebatir().await?;
        let messages = match &self.messages {
            Some((url, key)) => copy_messages(&KeptMessages::new(url, key)?, &search).await?,
            None => 0,
        };
        store.close().await?;
        tracing::info!(
            ?written,
            messages,
            events = events.lus,
            events_without_a_conversation = events.sans_conversation,
            "storage migration: the search is built from the copy, with what was said"
        );
        Ok(())
    }

    async fn give_back(&self, from: &Path) -> Result<GivenBack> {
        use crate::obrain::{Creation, ObrainGraphStore};
        let graph = self.connect().await?;
        let from = from.to_path_buf();
        let store =
            tokio::task::spawn_blocking(move || ObrainGraphStore::open(from, Creation::Interdite))
                .await??;
        let given = retour::give_back(&self.way_back(&graph), &store).await?;
        store.close().await?;
        Ok(given)
    }

    async fn was_given_here(&self, to: &serde_json::Value) -> Result<()> {
        let graph = self.connect().await?;
        retour::was_given_here(&self.way_back(&graph), to).await
    }

    async fn target_counts(&self, dest: &Path) -> Result<PerTypeCounts> {
        let dest = dest.to_path_buf();
        let (nodes, links) =
            tokio::task::spawn_blocking(move || target::engine_counts(&dest)).await??;
        Ok(PerTypeCounts {
            nodes: nodes.into_iter().map(|(k, n)| (k, n as usize)).collect(),
            relationships: links.into_iter().map(|(k, n)| (k, n as usize)).collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_cover_zero_to_max_without_overlap() {
        assert_eq!(ranges(0, 10), vec![(0, 0)]);
        assert_eq!(ranges(24, 10), vec![(0, 9), (10, 19), (20, 24)]);
    }

    fn row(fields: &[&str], data: Vec<BoltType>) -> Row {
        use neo4rs::{BoltList, BoltString};
        Row::new(
            BoltList {
                value: fields
                    .iter()
                    .map(|f| BoltType::String(BoltString::new(f)))
                    .collect(),
            },
            BoltList { value: data },
        )
    }

    #[test]
    fn a_row_whose_properties_are_not_a_map_fails_instead_of_reading_empty() {
        let mut l = Losses::default();
        let not_a_map = row(&["p"], vec![BoltType::Integer(neo4rs::BoltInteger::new(1))]);
        let err = props_of(&not_a_map, &mut l, |_, _, _| ())
            .unwrap_err()
            .to_string();
        assert!(err.contains("not a map"), "{err}");
        let absent = row(&["i"], vec![BoltType::Integer(neo4rs::BoltInteger::new(1))]);
        let err = props_of(&absent, &mut l, |_, _, _| ())
            .unwrap_err()
            .to_string();
        assert!(err.contains("cannot be read"), "{err}");
        let empty = row(
            &["p"],
            vec![BoltType::Map(neo4rs::BoltMap {
                value: Default::default(),
            })],
        );
        assert!(props_of(&empty, &mut l, |_, _, _| ()).unwrap().is_empty());
    }

    // ── The checks that follow the write, without Neo4j ───────────────────

    /// Write `nodes` (label, properties) as a base with no link, the way the
    /// copy does, and return the fingerprint the source side would have computed.
    fn write_base(dest: &Path, nodes: &[(&'static str, Props)]) -> Prints {
        let labels: Vec<&str> = nodes.iter().map(|(l, _)| *l).collect();
        let props: Vec<Props> = nodes.iter().map(|(_, p)| p.clone()).collect();
        let w = TargetWriter::create(dest).unwrap();
        w.structure(&labels, &[], &[], &[]).unwrap();
        w.node_props(1, &labels, props).unwrap();
        w.finish().unwrap();
        let mut expected = Prints::default();
        for (i, (l, p)) in nodes.iter().enumerate() {
            expected
                .nodes
                .entry(l.to_string())
                .or_default()
                .add(node_print(l, (i + 1) as u64, p));
        }
        expected
    }

    /// DEFECT A. A `Plan` node with no readable status is written, counted and
    /// fingerprinted without a fault: the raw-engine read-back agrees. PO's own
    /// open quarantines it. The copy must be refused, naming the node.
    #[tokio::test]
    async fn a_copy_that_po_opens_in_quarantine_is_refused_though_counts_and_fingerprint_agree() {
        let d = tempfile::tempdir().unwrap();
        let dest = d.path().join("base");
        let nodes: Vec<(&'static str, Props)> = vec![(
            "Plan",
            vec![(
                "id",
                obrain_common::types::Value::String("not-a-plan".into()),
            )],
        )];
        let expected = write_base(&dest, &nodes);

        // What the migrator's own checks see: all green.
        let read = target::read_back(&dest, 1, 0).unwrap();
        assert_eq!(expected.first_difference(&read), None);
        let (n, _) = target::engine_counts(&dest).unwrap();
        assert_eq!(n["Plan"], 1);

        // What PO sees when it opens that very base.
        crate::obrain::write_base_marker(&dest).unwrap();
        let report = target::opening_report(&dest).unwrap();
        assert!(!report.en_quarantaine.is_empty(), "{report:?}");
        std::fs::remove_file(dest.join(crate::obrain::MARQUEUR_PO)).unwrap();

        let err = finish_copy(&dest, &expected, 1, 0)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("not clean when PO opens it"), "{err}");
        assert!(err.contains("Plan"), "the node is named: {err}");
        assert!(
            !dest.join(crate::obrain::MARQUEUR_PO).exists(),
            "a refused copy is not marked as PO's"
        );
    }

    /// A base of ten months held both: a step whose task went without it, and projects with no
    /// codebase from before `declared_path`. Neither is a loss, and neither stops the copy.
    #[tokio::test]
    async fn a_step_without_a_task_and_a_project_without_a_codebase_are_copied_as_they_are() {
        use obrain_common::types::Value;
        let d = tempfile::tempdir().unwrap();
        let dest = d.path().join("base");
        let text = |k: &'static str, v: &str| (k, Value::String(v.into()));
        let step = uuid::Uuid::new_v4().to_string();
        let created = text("created_at", "2026-02-17T04:09:02.350079Z");
        let project = |slug: &str| {
            vec![
                text("id", &uuid::Uuid::new_v4().to_string()),
                text("name", slug),
                text("slug", slug),
                created.clone(),
            ]
        };
        let mut empty_root = project("empty-root");
        empty_root.push(text("root_path", ""));
        let nodes: Vec<(&'static str, Props)> = vec![
            (
                "Step",
                vec![
                    text("id", &step),
                    text("description", "done long ago"),
                    text("status", "Completed"),
                    ("order", Value::Int64(0)),
                    created.clone(),
                ],
            ),
            ("Project", project("no-root")),
            ("Project", empty_root),
        ];
        let expected = write_base(&dest, &nodes);
        finish_copy(&dest, &expected, 3, 0).await.unwrap();
        let report = target::opening_report(&dest).unwrap();
        assert_eq!(report.etapes_sans_tache, [step]);
        // Opened twice by PO, and nothing was written: it is still what was copied.
        let read = target::read_back(&dest, 3, 0).unwrap();
        assert_eq!(expected.first_difference(&read), None);
    }

    #[tokio::test]
    async fn a_clean_copy_passes_the_opening_check_and_is_marked() {
        let d = tempfile::tempdir().unwrap();
        let dest = d.path().join("base");
        let nodes: Vec<(&'static str, Props)> = vec![(
            "Probe",
            vec![("k", obrain_common::types::Value::String("v".into()))],
        )];
        let expected = write_base(&dest, &nodes);
        finish_copy(&dest, &expected, 1, 0).await.unwrap();
        assert!(dest.join(crate::obrain::MARQUEUR_PO).is_file());
    }

    #[test]
    fn keys_are_interned_once() {
        assert!(std::ptr::eq(intern("name"), intern("name")));
    }

    /// An unreachable source is a named error, not a hang: the startup then
    /// stays on the source with this cause.
    #[tokio::test]
    async fn an_unreachable_source_is_named() {
        let m = Neo4jToObrain::new("bolt://127.0.0.1:1", "", "");
        let err = m.source_counts().await.unwrap_err().to_string();
        assert!(
            err.contains("unreachable") || err.contains("no answer"),
            "{err}"
        );
    }
}
