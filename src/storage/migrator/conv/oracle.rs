//! D02a — a comparison ORACLE derived from the SOURCE input, and a small synthetic
//! set. No Neo4j, no engine, no base.
//!
//! WHY. The content fingerprint (`target::node_print` / `edge_print`, compared in
//! `finish_copy`) is computed on the values the converter RETURNED. It proves the
//! engine stored what it was handed; it cannot tell that the converter handed over
//! something other than the source (see the note in `migrator/mod.rs`). The only
//! thing that can is an expectation computed from the source value by a route that
//! does not go through the converter: here chrono arithmetic on the source instant,
//! and the source map's own keys and shapes.
//!
//! THREE CLASSES, kept apart in every case:
//! - FIDELITY: output equals the source, nothing counted;
//! - NORMALISATION (documented): the output differs by a rule written in the
//!   contract, without refusing the copy (the keys of a map are sorted);
//! - REFUSAL: `Losses::refusal()` names a cause and the copy fails.
//!
//! REUSED, not cloned: `props_of` (the real glue, `migrator/mod.rs`),
//! `import_value`, `bolt_to_value`, `Losses` and `target::{node_print, edge_print}`.
//! What this file ADDS is the source-derived expectation over the matrix below.

use super::super::target::{edge_print, node_print, Props};
use super::super::{check_no_refusal, props_of};
use super::*;
use crate::neo4j::bolt_fixtures as bolt;

fn s(x: &str) -> BoltType {
    bolt::text(x)
}

fn dt(rfc3339: &str) -> chrono::DateTime<chrono::FixedOffset> {
    chrono::DateTime::parse_from_rfc3339(rfc3339).unwrap()
}

fn bolt_dt(rfc3339: &str) -> BoltType {
    bolt::datetime(dt(rfc3339))
}

/// Run the REAL glue (`props_of`) on one entity whose properties are `entries`.
fn convert(entries: Vec<(&str, BoltType)>) -> (Props, Losses) {
    let row = bolt::property_row(entries);
    let mut l = Losses::default();
    let props = props_of(&row, &mut l, |_, _, _| ()).expect("the case is convertible");
    (props, l)
}

fn get<'a>(p: &'a Props, key: &str) -> Option<&'a Value> {
    p.iter().find(|(k, _)| *k == key).map(|(_, v)| v)
}

// ── 1. Dates: the oracle is the source instant ─────────────────────────────

/// The instant and the offset that a converted date says, in seconds for the second.
fn said(props: &Props, key: &str) -> (i64, i32) {
    let Some(Value::String(text)) = get(props, key) else {
        panic!("no date: {:?}", get(props, key))
    };
    let read = dt(text.as_str());
    let nanos = read.timestamp_nanos_opt().unwrap();
    (nanos, read.offset().local_minus_utc())
}

#[test]
fn a_date_says_the_instant_and_the_offset_of_the_source() {
    let sources = [
        "2026-11-20T10:00:00.123456789+01:00",
        "2026-11-20T10:00:00.123456000Z",
        "2026-11-20T10:00:00.123456Z",
        "2026-11-20T10:00:00.000000001Z",
        "2026-11-20T10:00:00Z",
        "1969-07-20T20:17:40.999999999Z",
        "2026-11-20T10:00:00.123456789-09:30",
    ];
    for source in sources {
        let (props, losses) = convert(vec![("at", bolt_dt(source))]);
        assert_eq!(losses, Losses::default(), "{source}");
        let c = dt(source);
        let expected = (
            c.timestamp_nanos_opt().unwrap(),
            c.offset().local_minus_utc(),
        );
        assert_eq!(said(&props, "at"), expected, "{source}");
        // As PO reads it.
        let Some(value) = get(&props, "at") else {
            unreachable!()
        };
        let read = crate::obrain::date_valeur(value, "at").unwrap();
        assert_eq!(read, Some(c.with_timezone(&chrono::Utc)), "{source}");
    }
}

/// By choice, the type is not in the base: PO writes its own dates there as texts, and reads them so. A date
/// and the text that says it are one value, alone or in a list; another spelling of the instant is not.
#[test]
fn a_date_and_the_text_that_says_it_are_one_value() {
    let says = "2026-11-20T10:00:00.123456789Z";
    let both = |v: BoltType| vec![("at", v.clone()), ("all", bolt::list(vec![v.clone(), v]))];
    let (date, losses) = convert(both(bolt_dt(says)));
    assert_eq!(losses, Losses::default());
    assert_eq!(said(&date, "at").0, dt(says).timestamp_nanos_opt().unwrap());
    let print = |text: &str| node_print("Note", 1, &convert(both(s(text))).0);
    assert_eq!(node_print("Note", 1, &date), print(says));
    assert_ne!(
        node_print("Note", 1, &date),
        print("2026-11-20T10:00:00.123456789+00:00")
    );
}

#[test]
fn a_named_zone_is_refused_even_when_its_offset_is_kept() {
    // Paris is UTC+01:00 at this unambiguous winter wall time.
    let source = dt("2026-11-20T10:00:00.123456789+01:00");
    let (offset, offset_losses) = convert(vec![("at", bolt::datetime(source))]);
    assert_eq!(offset_losses, Losses::default());
    check_no_refusal(&offset_losses).unwrap();

    let named_zone = bolt::datetime_zone_id(source.naive_local(), "Europe/Paris");
    let (named, named_losses) = convert(vec![("at", named_zone)]);
    assert_eq!(
        named_losses,
        Losses {
            named_zone: 1,
            ..Losses::default()
        }
    );
    let why = check_no_refusal(&named_losses).unwrap_err().to_string();
    assert!(why.contains("zone NAME"), "{why}");
    // The tentative value retains the offset. The fingerprint cannot see the
    // missing name, so the conversion must be stopped by the loss check.
    assert_eq!(
        node_print("Note", 1, &named),
        node_print("Note", 1, &offset)
    );
}

#[test]
fn an_offset_and_an_instant_are_two_facts_and_both_are_kept() {
    // Same instant written in two zones, the same wall clock at two instants, and two instants of one
    // microsecond.
    let sources = [
        "2026-11-20T10:00:00.5+01:00",
        "2026-11-20T09:00:00.5Z",
        "2026-11-20T10:00:00.5Z",
        "2026-11-20T10:00:00.500000001Z",
    ];
    let prints = sources.map(|source| {
        let (props, _) = convert(vec![("at", bolt_dt(source))]);
        node_print("Note", 1, &props).hash
    });
    let distinct: std::collections::BTreeSet<u64> = prints.into_iter().collect();
    assert_eq!(distinct.len(), sources.len(), "four contents");
    let [one, same_instant, ..] = sources.map(|s| said(&convert(vec![("at", bolt_dt(s))]).0, "at"));
    assert_eq!(one.0, same_instant.0);
    assert_ne!(one.1, same_instant.1);
}

#[test]
fn a_calendar_date_is_its_signed_day_count_from_the_source() {
    let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
    for (y, m, d) in [(1969, 12, 31), (1970, 1, 1), (2026, 11, 29), (1900, 1, 1)] {
        let nd = chrono::NaiveDate::from_ymd_opt(y, m, d).unwrap();
        let expected = nd.signed_duration_since(epoch).num_days();
        let (p, l) = convert(vec![("on", bolt::date(nd))]);
        assert_eq!(l, Losses::default());
        let Some(Value::Date(v)) = get(&p, "on") else {
            panic!("no Date")
        };
        assert_eq!(i64::from(v.as_days()), expected, "{y}-{m}-{d}");
    }
}

// ── 2. Absent, empty, null: three different things ─────────────────────────

#[test]
fn an_absent_property_is_not_an_empty_string_nor_an_empty_list_nor_a_null() {
    let source = vec![
        ("s", s("")),
        ("l", bolt::list(vec![])),
        ("n", bolt::null()),
        ("m", bolt::map(vec![])),
    ];
    let source_keys: std::collections::BTreeSet<&str> = source.iter().map(|(k, _)| *k).collect();
    let (props, l) = convert(source);
    assert_eq!(l, Losses::default());
    // FIDELITY on the key set: exactly the source keys, nothing synthesised,
    // and the key that was never there ("absent") stays absent.
    let out_keys: std::collections::BTreeSet<&str> = props.iter().map(|(k, _)| *k).collect();
    assert_eq!(out_keys, source_keys);
    assert!(get(&props, "absent").is_none());
    assert!(matches!(get(&props, "s"), Some(Value::String(x)) if x.as_str().is_empty()));
    assert!(matches!(get(&props, "l"), Some(Value::List(x)) if x.is_empty()));
    assert!(matches!(get(&props, "n"), Some(Value::Null)));
    assert!(matches!(get(&props, "m"), Some(Value::Map(x)) if x.is_empty()));

    // And the four shapes plus the absent one are five different contents.
    let one = |key: &str, v: BoltType| convert(vec![(key, v)]).0;
    let prints = [
        node_print("Note", 1, &Props::new()),
        node_print("Note", 1, &one("k", s(""))),
        node_print("Note", 1, &one("k", bolt::list(vec![]))),
        node_print("Note", 1, &one("k", bolt::null())),
        node_print("Note", 1, &one("k", bolt::map(vec![]))),
    ];
    let hashes: std::collections::BTreeSet<u64> = prints.iter().map(|p| p.hash).collect();
    assert_eq!(hashes.len(), prints.len(), "no two of them collapse");
    assert_eq!(prints[0].properties, 0, "absent is zero properties");
    assert!(prints[1..].iter().all(|p| p.properties == 1));
}

// ── 3. Lists and maps: order or null, per representation ───────────────────

#[test]
fn a_list_keeps_order_and_nulls_and_a_map_is_normalised_to_sorted_keys() {
    let list = bolt::list;
    let int = bolt::integer;
    let ab = list(vec![int(1), bolt::null(), s("a"), list(vec![])]);
    let ba = list(vec![list(vec![]), s("a"), bolt::null(), int(1)]);

    let (p, l) = convert(vec![("xs", ab.clone())]);
    assert_eq!(l, Losses::default());
    let Some(Value::List(out)) = get(&p, "xs") else {
        panic!("no list")
    };
    // FIDELITY, positionally, derived from the source vector: same length, a Null
    // is still a Null at index 1 (not dropped, not shifted).
    let BoltType::List(src) = &ab else {
        unreachable!()
    };
    assert_eq!(out.len(), src.value.len());
    assert!(matches!(out[0], Value::Int64(1)));
    assert!(matches!(out[1], Value::Null));
    assert!(matches!(&out[2], Value::String(x) if x.as_str() == "a"));
    assert!(matches!(&out[3], Value::List(x) if x.is_empty()));
    let (q, _) = convert(vec![("xs", ba)]);
    assert_ne!(
        node_print("Note", 1, &p),
        node_print("Note", 1, &q),
        "a list is ordered: the reverse is another value"
    );

    // NORMALISATION (documented): a Bolt map has no order, obrain's `Map` is a
    // BTreeMap. Whatever order the source keys came in, the output is sorted, and
    // the content is the same.
    let mk = |keys: &[&str]| bolt::map(keys.iter().map(|k| (*k, int(k.len() as i64))).collect());
    let (a, la) = convert(vec![("m", mk(&["zz", "a", "mmm"]))]);
    let (b, lb) = convert(vec![("m", mk(&["mmm", "zz", "a"]))]);
    assert_eq!((la, lb), (Losses::default(), Losses::default()));
    let Some(Value::Map(ma)) = get(&a, "m") else {
        panic!("no map")
    };
    let keys: Vec<&str> = ma.keys().map(|k| k.as_str()).collect();
    assert_eq!(keys, ["a", "mmm", "zz"]);
    assert_eq!(node_print("Note", 1, &a), node_print("Note", 1, &b));
}

// ── 4. Business UUIDs are strings and stay byte for byte ───────────────────

#[test]
fn a_business_uuid_is_never_case_folded_or_reformatted() {
    let canonical = "3f2b8c1e-5d4a-4e7b-9a10-0c6d2f8e1b77";
    let variants = [
        canonical.to_string(),
        canonical.to_uppercase(),
        canonical.replace('-', ""),
        format!("{{{canonical}}}"),
        format!(" {canonical}"),
    ];
    let mut hashes = std::collections::BTreeSet::new();
    for v in &variants {
        let (p, l) = convert(vec![("id", s(v))]);
        assert_eq!(l, Losses::default());
        assert!(
            matches!(get(&p, "id"), Some(Value::String(x)) if x.as_str() == v.as_str()),
            "{v}: not byte-identical"
        );
        hashes.insert(node_print("Plan", 1, &p).hash);
    }
    assert_eq!(
        hashes.len(),
        variants.len(),
        "five spellings, five contents"
    );
    // The same canonical UUID parses to ONE identity: if PO ever wants them equal,
    // it must decide so on its side; the copy does not do it for it.
    let parsed: std::collections::BTreeSet<_> = [&variants[0], &variants[1]]
        .iter()
        .map(|v| uuid::Uuid::parse_str(v).unwrap())
        .collect();
    assert_eq!(parsed.len(), 1);
}

// ── 5. A duplicated relationship is two relationships ──────────────────────

#[test]
fn a_duplicated_relationship_counts_twice_and_the_source_count_is_the_oracle() {
    let (props, _) = convert(vec![("w", bolt::integer(1))]);
    // The SOURCE has two parallel (a)-[:LINKED_TO {w:1}]->(b) with no distinguishing property.
    let source_edges = 2u64;
    let one = edge_print("LINKED_TO", 1, 2, &props);
    let mut both = one;
    both.add(edge_print("LINKED_TO", 1, 2, &props));
    assert_eq!(both.entities, source_edges, "kept as two");
    assert_eq!(both.properties, 2 * one.properties);
    assert_ne!(
        both, one,
        "a copy that merged them into one is detected on `entities`"
    );
    // `add` is a wrapping SUM, not an XOR: two equal edges do not cancel out.
    assert_ne!(both.hash, 0);
    assert_eq!(both.hash, one.hash.wrapping_add(one.hash));
    // The reverse direction is another link, not a duplicate.
    assert_ne!(edge_print("LINKED_TO", 2, 1, &props), one);
}
