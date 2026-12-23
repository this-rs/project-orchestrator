//! The dates. Neo4j has a type for them; an obrain base has the texts that PO writes ([`super::conv`]). The way
//! back gives each its type again: those that the adapter types, and those that the copied base had, which the
//! copy writes down beside the new one.
//!
//! A base can have texts where it has dates, empty ones too: an older PO wrote some so. The copy writes down which,
//! and they come back as texts, unless PO wrote another value there since.

use anyhow::{Context, Result};
use obrain_common::types::Value;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

/// Where the copy says what Neo4j had as dates, in the directory of the base.
const BESIDE: &str = "po-neo4j-dates.json";

/// The properties that the Neo4j adapter types as dates, by label. Obrain has them as texts.
const DATES: &[(&str, &[&str])] = &[
    ("AgentExecution", &["completed_at", "started_at"]),
    ("AgentIdentityRoot", &["created_at"]),
    ("ChatSession", &["created_at", "updated_at"]),
    ("Commit", &["timestamp"]),
    ("Component", &["created_at"]),
    ("ConsultRun", &["completed_at", "created_at"]),
    ("DataMigration", &["completed_at"]),
    ("DayPlan", &["updated_at"]),
    (
        "Decision",
        &["archived_at", "decided_at", "embedded_at", "updated_at"],
    ),
    ("Deployment", &["archived_at"]),
    ("Document", &["created_at"]),
    ("DocumentChunk", &["embedded_at"]),
    (
        "File",
        &[
            "analytics_updated_at",
            "churn_updated_at",
            "embedded_at",
            "fabric_analytics_updated_at",
            "invalidated_at",
            "knowledge_density_updated_at",
            "last_parsed",
            "risk_updated_at",
            "structural_dna_updated_at",
            "structural_fingerprint_updated_at",
        ],
    ),
    ("Function", &["analytics_updated_at", "embedded_at"]),
    ("Ingestion", &["at"]),
    ("LifecycleHook", &["created_at", "updated_at"]),
    ("LlmSetting", &["updated_at"]),
    ("McpServer", &["created_at", "updated_at"]),
    ("McpTool", &["created_at"]),
    ("Milestone", &["created_at"]),
    (
        "Note",
        &[
            "archived_at",
            "created_at",
            "embedded_at",
            "energy_rebased_at",
            "energy_updated_at",
            "freshness_pinged_at",
            "human_confirmed_at",
            "last_activated",
            "last_checked_at",
            "last_confirmed_at",
            "last_reactivated",
            "restored_from_energy_bug",
            "retyped_auto_observed_at",
            "revised_at",
            "updated_at",
            "valid_from",
            "valid_until",
        ],
    ),
    (
        "Observation",
        &[
            "event_time",
            "ingested_at",
            "published_at",
            "requested_at",
            "valid_from",
            "valid_to",
        ],
    ),
    ("PersistedReasoningTree", &["persisted_at"]),
    ("Persona", &["last_activated", "updated_at"]),
    ("Plan", &["created_at", "third_party_written_at"]),
    ("PlanRun", &["completed_at", "started_at"]),
    (
        "Project",
        &[
            "analytics_computed_at",
            "created_at",
            "last_co_change_computed_at",
            "last_deep_maintenance_at",
            "last_synced",
        ],
    ),
    ("PublishedSkill", &["published_at"]),
    ("Release", &["created_at"]),
    ("Resource", &["created_at"]),
    ("RevisionEntry", &["at"]),
    ("SharingEvent", &["timestamp"]),
    (
        "Skill",
        &["created_at", "imported_at", "last_activated", "updated_at"],
    ),
    ("Source", &["retrieved_at"]),
    ("Step", &["completed_at", "created_at", "updated_at"]),
    ("SynapseShadowTrace", &["created_at"]),
    (
        "Task",
        &[
            "completed_at",
            "created_at",
            "interrupted_at",
            "started_at",
            "updated_at",
        ],
    ),
    ("Tombstone", &["issued_at"]),
    ("Trajectory", &["created_at"]),
    ("Trigger", &["created_at", "last_fired"]),
    ("TriggerFiring", &["fired_at"]),
    ("TriggerSignal", &["reserved_at"]),
    ("User", &["created_at", "last_login_at"]),
    ("Workspace", &["created_at", "updated_at"]),
    ("WorkspaceMilestone", &["created_at"]),
];

/// The same, by type of link.
const DATES_OF_LINKS: &[(&str, &[&str])] = &[
    ("AFFECTS", &["created_at"]),
    ("ASSOCIATED_WITH", &["created_at"]),
    ("CO_CHANGED", &["computed_at", "last_at"]),
    ("CO_CHANGED_TRANSITIVE", &["computed_at"]),
    ("DISCUSSED", &["first_mentioned_at", "last_mentioned_at"]),
    ("FORGOTTEN", &["first_forgotten_at", "forgotten_at"]),
    ("LINKED_TO", &["last_verified"]),
    ("PREDICTED_LINK", &["computed_at"]),
    ("PRODUCED_DURING", &["produced_at"]),
    ("SPAWNED_BY", &["created_at"]),
    ("SPAWNED_BY_RUN", &["created_at"]),
    ("SUPERSEDES", &["created_at"]),
    (
        "SYNAPSE",
        &[
            "created_at",
            "decayed_at",
            "last_reinforced_at",
            "shadow_decayed_at",
            "shadow_rewarded_at",
        ],
    ),
    ("USED_SKILL", &["timestamp"]),
];

/// What an obrain base holds of one key: the values that were dates in Neo4j, or are there for the adapter; and
/// the texts that read as dates and were none, each by the number of what holds it, with a hash of it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Key {
    dated: bool,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    texts: BTreeMap<u64, u64>,
}

type Keys = BTreeMap<String, BTreeMap<String, Key>>;

/// The properties that are dates in Neo4j, by label and by type of link.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct Dates {
    nodes: Keys,
    links: Keys,
}

/// What a base has under one key of a node or of a link: `of` is its label or its type, `number` tells it from
/// the others.
#[derive(Clone, Copy)]
pub(super) struct Place<'a> {
    pub of: &'a str,
    pub number: u64,
    pub key: &'a str,
}

/// The hash of a text that reads as a date, or as none (an empty one), or of a list of such texts.
fn read_as_a_date(value: &Value) -> Option<u64> {
    let reads = |value: &Value| {
        let text = value.as_str()?;
        let reads = text.is_empty()
            || (text.len() >= 20 && chrono::DateTime::parse_from_rfc3339(text).is_ok());
        reads.then(|| text.to_string())
    };
    let text = match value {
        Value::List(list) => {
            let texts = list.iter().map(reads).collect::<Option<Vec<_>>>()?;
            (!texts.is_empty()).then(|| texts.join("\n"))?
        }
        _ => reads(value)?,
    };
    let hash = Sha256::digest(text);
    Some(u64::from_be_bytes(hash[..8].try_into().ok()?))
}

fn note(keys: &mut Keys, at: Place<'_>, value: &Value, dated: bool) {
    let hash = match dated {
        true => None,
        false => match read_as_a_date(value) {
            Some(hash) => Some(hash),
            None => return,
        },
    };
    if !keys.contains_key(at.of) {
        keys.insert(at.of.to_string(), BTreeMap::new());
    }
    let theirs = keys.get_mut(at.of).expect("just put there");
    if !theirs.contains_key(at.key) {
        theirs.insert(at.key.to_string(), Key::default());
    }
    let theirs = theirs.get_mut(at.key).expect("just put there");
    theirs.dated |= dated;
    theirs.texts.extend(hash.map(|hash| (at.number, hash)));
}

/// Whether what is at this place is a date in Neo4j.
fn is_one(keys: &Keys, at: Place<'_>, value: &Value) -> bool {
    let key = keys.get(at.of).and_then(|theirs| theirs.get(at.key));
    key.is_some_and(|key| {
        let as_it_came = key.texts.get(&at.number).copied();
        key.dated && (as_it_came.is_none() || as_it_came != read_as_a_date(value))
    })
}

impl Dates {
    /// What the copy has read in Neo4j, `dated` when it was a date there.
    pub(super) fn note_of_node(&mut self, at: Place<'_>, value: &Value, dated: bool) {
        note(&mut self.nodes, at, value, dated);
    }

    pub(super) fn note_of_link(&mut self, at: Place<'_>, value: &Value, dated: bool) {
        note(&mut self.links, at, value, dated);
    }

    pub(super) fn add(&mut self, others: Self) {
        for (mine, theirs) in [
            (&mut self.nodes, others.nodes),
            (&mut self.links, others.links),
        ] {
            for (of, keys) in theirs {
                let mine = mine.entry(of).or_default();
                for (key, theirs) in keys {
                    let mine = mine.entry(key).or_default();
                    mine.dated |= theirs.dated;
                    mine.texts.extend(theirs.texts);
                }
            }
        }
    }

    /// The links are numbered as Neo4j does while they are read, then as the base does.
    pub(super) fn renumber_the_links(&mut self, number: impl Fn(u64) -> u64) {
        for key in self.links.values_mut().flat_map(BTreeMap::values_mut) {
            let texts = std::mem::take(&mut key.texts).into_iter();
            key.texts = texts.map(|(link, text)| (number(link), text)).collect();
        }
    }

    pub(super) fn is_of_node(&self, at: Place<'_>, value: &Value) -> bool {
        is_one(&self.nodes, at, value)
    }

    pub(super) fn is_of_link(&self, at: Place<'_>, value: &Value) -> bool {
        is_one(&self.links, at, value)
    }

    /// Those that the adapter types.
    fn of_the_adapter() -> Self {
        let keys = |table: &[(&str, &[&str])]| {
            let dated = Key {
                dated: true,
                ..Key::default()
            };
            let theirs = |keys: &[&str]| {
                keys.iter()
                    .map(|k| (k.to_string(), dated.clone()))
                    .collect()
            };
            let table = table.iter();
            table
                .map(|(of, keys)| (of.to_string(), theirs(keys)))
                .collect()
        };
        Self {
            nodes: keys(DATES),
            links: keys(DATES_OF_LINKS),
        }
    }

    pub(super) fn write_beside(&mut self, base: &Path) -> Result<()> {
        // Where nothing is a date, a text that reads as one is a text all the same.
        let known = Self::of_the_adapter();
        for (mine, known) in [
            (&mut self.nodes, known.nodes),
            (&mut self.links, known.links),
        ] {
            for (of, keys) in mine.iter_mut() {
                let known = known.get(of);
                keys.retain(|key, mine| mine.dated || known.is_some_and(|k| k.contains_key(key)));
            }
            mine.retain(|_, keys| !keys.is_empty());
        }
        let path = base.join(BESIDE);
        let file = std::fs::File::create(&path).with_context(|| path.display().to_string())?;
        let mut writer = std::io::BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, self)?;
        let file = writer.into_inner().map_err(|e| e.into_error())?;
        file.sync_all().with_context(|| path.display().to_string())
    }

    /// Those of the adapter, and those that the base had when it was copied, if it was.
    pub(super) fn of(base: &Path) -> Result<Self> {
        let mut dates = Self::of_the_adapter();
        let path = base.join(BESIDE);
        match std::fs::read(&path) {
            Ok(said) => dates
                .add(serde_json::from_slice(&said).with_context(|| path.display().to_string())?),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| path.display().to_string()),
        }
        Ok(dates)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use regex::Regex;
    use std::collections::BTreeSet;

    fn at<'a>(of: &'a str, number: u64, key: &'a str) -> Place<'a> {
        Place { of, number, key }
    }

    fn a_date(keys: &mut Keys, of: &str, key: &str) {
        note(keys, at(of, 1, key), &Value::Null, true);
    }

    /// What the statements of the adapter write as a date, by label or type of link; and what they write so
    /// on something that they do not name.
    fn written_by_the_adapter() -> (Dates, Vec<String>) {
        let sources = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/neo4j");
        let regex = |text: &str| Regex::new(text).unwrap();
        let function = regex(r"\n\s*(?:pub(?:\([a-z]+\))? )?(?:(?:async )?fn|const) ");
        let node = regex(r"\(\s*(\w+)\s*:\s*`?([A-Z][A-Za-z]+)");
        let link = regex(r"\[\s*(\w+)\s*:\s*`?([A-Z_]+)");
        let given = r"(?:datetime\(|CASE WHEN[^,;]*?(?:THEN|ELSE)\s+datetime\(|coalesce\([^,]*,\s*datetime\()";
        let set = regex(&format!(r"\b(\w+)\.([a-z_]+)\s*=\s*{given}"));
        let made = regex(r"(?s)[(\[]\s*\w*\s*:\s*`?(\w+)`?\s*\{+(.*?)\}+\s*[)\]]");
        let with = regex(&format!(r"\b([a-z_]+)\s*:\s*{given}"));
        let (mut dates, mut nameless) = (Dates::default(), Vec::new());
        for source in std::fs::read_dir(sources).unwrap() {
            let path = source.unwrap().path();
            let name = path.file_name().unwrap().to_str().unwrap().to_string();
            if name == "mock.rs" || !name.ends_with(".rs") {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap();
            let text = text.split("#[cfg(test)]\nmod").next().unwrap();
            for part in function
                .split(text)
                .filter(|part| part.contains("datetime("))
            {
                for written in set.captures_iter(part) {
                    let (of, key) = (&written[1], &written[2]);
                    let named = |names: &Regex| {
                        let names = names.captures_iter(part).filter(|c| &c[1] == of);
                        names.map(|c| c[2].to_string()).collect::<BTreeSet<_>>()
                    };
                    let (labels, kinds) = (named(&node), named(&link));
                    if labels.is_empty() && kinds.is_empty() {
                        nameless.push(format!("{name} {of}.{key}"));
                    }
                    let (labels, kinds) = (labels.iter(), kinds.iter());
                    labels.for_each(|label| a_date(&mut dates.nodes, label, key));
                    kinds.for_each(|kind| a_date(&mut dates.links, kind, key));
                }
                for made in made.captures_iter(part) {
                    for key in with.captures_iter(&made[2]) {
                        match made[1].chars().all(|c| c == '_' || c.is_ascii_uppercase()) {
                            true => a_date(&mut dates.links, &made[1], &key[1]),
                            false => a_date(&mut dates.nodes, &made[1], &key[1]),
                        }
                    }
                }
            }
        }
        nameless.sort_unstable();
        nameless.dedup();
        (dates, nameless)
    }

    #[test]
    fn every_date_that_the_adapter_writes_comes_back_as_one() {
        let (written, nameless) = written_by_the_adapter();
        let nowhere = tempfile::tempdir().unwrap();
        let known = Dates::of(nowhere.path()).unwrap();
        for (written, known, what) in [
            (&written.nodes, &known.nodes, "node"),
            (&written.links, &known.links, "link"),
        ] {
            assert!(
                written.values().flatten().count() > 15,
                "the statements are read"
            );
            for (of, keys) in written {
                for key in keys.keys() {
                    let dated = is_one(known, at(of, 1, key), &Value::Null);
                    assert!(dated, "{what} {of}: {key} is a date in Neo4j");
                }
            }
        }
        // A session, a decision and a note, which the table has.
        let expected = [
            "chat.rs s.updated_at",
            "data_migrations.rs d.updated_at",
            "note.rs n.updated_at",
        ];
        assert_eq!(nameless, expected);
    }

    #[test]
    fn the_dates_of_the_copied_base_are_known_beside_it() {
        let base = tempfile::tempdir().unwrap();
        let mut dates = Dates::default();
        a_date(&mut dates.nodes, "Forgotten", "when");
        a_date(&mut dates.links, "LINKS", "since");
        dates.write_beside(base.path()).unwrap();
        let known = Dates::of(base.path()).unwrap();
        let of_node = |of, key| known.is_of_node(at(of, 7, key), &"any".into());
        let of_link = |of, key| known.is_of_link(at(of, 7, key), &"any".into());
        assert!(of_node("Forgotten", "when") && of_node("Task", "created_at"));
        assert!(of_link("LINKS", "since") && of_link("SYNAPSE", "created_at"));
        assert!(!of_node("LINKS", "since") && !of_node("Forgotten", "since"));
    }

    /// Of two values that say the same, one was a date in the copied base, the other a text: each comes back as
    /// it was, and what PO wrote since as a date.
    #[test]
    fn a_text_among_the_dates_comes_back_as_a_text() {
        let base = tempfile::tempdir().unwrap();
        let [text, later] = ["2026-12-23T10:00:00Z", "2026-12-24T10:00:00Z"].map(Value::from);
        let texts = Value::List(vec![text.clone(), later.clone()].into());
        let mut dates = Dates::default();
        dates.note_of_node(at("Probe", 1, "when"), &text, true);
        for (of, key, value) in [
            ("Probe", "when", &text),
            ("Task", "created_at", &text),
            ("Task", "started_at", &texts),
            ("Task", "completed_at", &"".into()),
            ("Probe", "said", &text),
            ("Probe", "when", &"in a while".into()),
        ] {
            dates.note_of_node(at(of, 2, key), value, false);
        }
        dates.note_of_link(at("LINKS", 40, "since"), &text, true);
        dates.note_of_link(at("LINKS", 41, "since"), &text, false);
        dates.renumber_the_links(|link| link - 38);
        dates.write_beside(base.path()).unwrap();
        assert!(
            !dates.nodes["Probe"].contains_key("said"),
            "nothing is a date there"
        );

        let known = Dates::of(base.path()).unwrap();
        for (of, key, came, since) in [
            ("Probe", "when", &text, &later),
            ("Task", "created_at", &text, &later),
            ("Task", "started_at", &texts, &later),
            ("Task", "completed_at", &"".into(), &later),
        ] {
            assert!(known.is_of_node(at(of, 1, key), came), "{of} {key}");
            assert!(!known.is_of_node(at(of, 2, key), came), "{of} {key}");
            assert!(known.is_of_node(at(of, 2, key), since), "{of} {key}");
        }
        assert!(!known.is_of_node(at("Probe", 2, "said"), &text));
        assert!(known.is_of_link(at("LINKS", 2, "since"), &text));
        assert!(!known.is_of_link(at("LINKS", 3, "since"), &text));
    }
}
