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
//!   contract, and it is COUNTED (`Losses`) without refusing the copy;
//! - REFUSAL: `Losses::refusal()` names a cause and the copy fails.
//!
//! REUSED, not cloned: `props_of` (the real glue, `migrator/mod.rs`),
//! `note_signed_instant`, `import_value`, `bolt_to_value`, `Losses`,
//! `SIGNED_INSTANTS` and `target::{node_print, edge_print}`. The guard for a
//! narrowed signed instant is tested directly in `conv.rs`. The row test in
//! `mod.rs` checks the D02b exact representation and its `Note` control.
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
fn convert(label: &str, entries: Vec<(&str, BoltType)>) -> (Props, Losses) {
    let row = bolt::property_row(entries);
    let mut l = Losses::default();
    let props = props_of(&row, label, &mut l).expect("the case is convertible");
    (props, l)
}

fn get<'a>(p: &'a Props, key: &str) -> Option<&'a Value> {
    p.iter().find(|(k, _)| *k == key).map(|(_, v)| v)
}

// ── 1. Dates: the oracle is the source instant ─────────────────────────────

/// The class a fixed-offset datetime must land in, computed from the source.
#[derive(Debug, PartialEq)]
enum Class {
    Fidelity,
    /// Documented narrowing, counted, does not refuse.
    Normalised,
}

/// The contract (GATES.md G7, CONTRAT-DATES): a signature covers these at
/// nanosecond precision. Declared HERE independently, then pinned to the code's
/// own list so that a drift of either side turns this test red. D02b represents
/// these fixed-offset instants as canonical UTC text at full precision.
const SIGNED: &[(&str, &str)] = &[("Tombstone", "issued_at")];

fn oracle(label: &str, key: &str, c: chrono::DateTime<chrono::FixedOffset>) -> (Class, i64) {
    let n = c
        .timestamp_nanos_opt()
        .expect("in the i64 nanosecond range");
    if SIGNED.contains(&(label, key)) {
        return (Class::Fidelity, n);
    }
    let rem = n.rem_euclid(1000);
    let stored_micros_floor = n - rem; // obrain stores microseconds (floor)
    let class = if rem == 0 {
        Class::Fidelity
    } else {
        Class::Normalised
    };
    (class, stored_micros_floor)
}

fn assert_signed_utc(props: &Props, key: &str, source_nanos: i64, why: &str) {
    let Some(Value::String(text)) = get(props, key) else {
        panic!("{why}: no RFC 3339 string")
    };
    let source_utc = chrono::DateTime::from_timestamp_nanos(source_nanos);
    let expected = source_utc.to_rfc3339_opts(chrono::SecondsFormat::Nanos, true);
    assert_eq!(text.as_str(), expected, "{why}: canonical UTC bytes");
    assert_eq!(
        dt(text.as_str()).timestamp_nanos_opt(),
        Some(source_nanos),
        "{why}: signed instant to the nanosecond"
    );
}

#[test]
fn the_signed_list_of_the_contract_is_the_one_of_the_code() {
    assert_eq!(SIGNED, SIGNED_INSTANTS);
}

#[test]
fn signed_and_unsigned_nine_decimal_dates_follow_the_source_derived_oracle() {
    // (label, key, source). Equivalent six- and nine-digit spellings exercise
    // the value of the last three digits as well as the differing source texts.
    let cases = [
        // unsigned
        ("Note", "created_at", "2026-11-20T10:00:00.123456789+01:00"), // normalised
        ("Note", "created_at", "2026-11-20T10:00:00.123456000Z"), // 9 digits, aligned: fidelity
        ("Note", "created_at", "2026-11-20T10:00:00.123456Z"),    // fidelity
        ("Note", "created_at", "2026-11-20T10:00:00.000000001Z"), // 1 ns: normalised
        ("Note", "created_at", "1969-07-20T20:17:40.999999999Z"), // before the epoch: floor
        // signed
        ("Tombstone", "issued_at", "2026-11-20T10:00:00.123456789Z"),
        (
            "Tombstone",
            "issued_at",
            "2026-11-20T11:00:00.123456789+01:00",
        ),
        ("Tombstone", "issued_at", "2026-11-20T10:00:00.123456000Z"), // fidelity
        ("Tombstone", "issued_at", "2026-11-20T10:00:00.123456Z"),    // fidelity
        ("Tombstone", "issued_at", "1969-07-20T20:17:40.999999999Z"), // fidelity before the epoch
        // same nanoseconds, a key no signature covers
        ("Tombstone", "created_at", "2026-11-20T10:00:00.123456789Z"), // normalised
    ];
    let mut seen = [0u32; 2];
    for (label, key, src) in cases {
        let c = dt(src);
        let (class, expected_nanos) = oracle(label, key, c);
        let (props, losses) = convert(label, vec![(key, bolt_dt(src))]);
        let why = format!("{label}.{key} = {src}");
        match class {
            Class::Fidelity => {
                seen[0] += 1;
                assert_eq!(losses, Losses::default(), "{why}: nothing may be counted");
                assert_eq!(losses.refusal(), None, "{why}");
            }
            Class::Normalised => {
                seen[1] += 1;
                assert_eq!(losses.sub_microsecond, 1, "{why}: counted exactly once");
                assert_eq!(losses.signed_instant_narrowed, 0, "{why}");
                assert_eq!(losses.refusal(), None, "{why}: accepted, never refused");
            }
        }
        if SIGNED.contains(&(label, key)) {
            assert_signed_utc(&props, key, expected_nanos, &why);
            continue;
        }
        // The value, against the SOURCE (not against another run of the converter).
        let Some(Value::ZonedDatetime(z)) = get(&props, key) else {
            panic!("{why}: no ZonedDatetime")
        };
        assert_eq!(z.as_timestamp().as_nanos(), expected_nanos, "{why}");
        assert_eq!(z.offset_seconds(), c.offset().local_minus_utc(), "{why}");
    }
    assert_eq!(seen, [7, 4], "both fixed-offset cases are exercised");
}

#[test]
fn a_named_zone_is_refused_for_a_note_even_when_its_offset_is_kept() {
    // Paris is UTC+01:00 at this unambiguous winter wall time.
    let source = dt("2026-11-20T10:00:00.123456000+01:00");
    let (offset, offset_losses) = convert("Note", vec![("at", bolt::datetime(source))]);
    assert_eq!(offset_losses, Losses::default());
    check_no_refusal(&offset_losses).unwrap();
    let Some(Value::ZonedDatetime(stored)) = get(&offset, "at") else {
        panic!("no ZonedDatetime")
    };
    assert_eq!(
        Some(stored.as_timestamp().as_nanos()),
        source.timestamp_nanos_opt()
    );
    assert_eq!(stored.offset_seconds(), source.offset().local_minus_utc());

    let named_zone = bolt::datetime_zone_id(source.naive_local(), "Europe/Paris");
    let (named, named_losses) = convert("Note", vec![("at", named_zone)]);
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
    // Same instant written in two zones, and the same wall clock at two instants.
    let one = "2026-11-20T10:00:00.5+01:00";
    let same_instant = "2026-11-20T09:00:00.5Z";
    let same_wall_clock = "2026-11-20T10:00:00.5Z";
    let nanos = |t: &str| dt(t).timestamp_nanos_opt().unwrap();
    assert_eq!(nanos(one), nanos(same_instant));
    assert_ne!(nanos(one), nanos(same_wall_clock));

    let read = |t: &str| -> (i64, i32, Props) {
        let (p, l) = convert("Note", vec![("at", bolt_dt(t))]);
        assert_eq!(l, Losses::default(), "{t}");
        let Some(Value::ZonedDatetime(z)) = get(&p, "at").cloned() else {
            panic!("{t}")
        };
        (z.as_timestamp().as_nanos(), z.offset_seconds(), p)
    };
    let (n1, o1, p1) = read(one);
    let (n2, o2, p2) = read(same_instant);
    let (n3, o3, p3) = read(same_wall_clock);
    assert_eq!((n1, o1), (nanos(one), 3600));
    assert_eq!((n2, o2), (nanos(same_instant), 0));
    assert_eq!((n3, o3), (nanos(same_wall_clock), 0));
    assert_eq!(n1, n2, "one instant");
    assert_ne!(o1, o2, "two offsets: neither collapsed into the other");
    assert_ne!(
        node_print("Note", 1, &p1),
        node_print("Note", 1, &p2),
        "the offset is part of the content: the same instant in another zone is another value"
    );
    assert_ne!(node_print("Note", 1, &p2), node_print("Note", 1, &p3));
}

#[test]
fn a_calendar_date_is_its_signed_day_count_from_the_source() {
    let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
    for (y, m, d) in [(1969, 12, 31), (1970, 1, 1), (2026, 11, 29), (1900, 1, 1)] {
        let nd = chrono::NaiveDate::from_ymd_opt(y, m, d).unwrap();
        let expected = nd.signed_duration_since(epoch).num_days();
        let (p, l) = convert("Release", vec![("on", bolt::date(nd))]);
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
    let (props, l) = convert("Note", source);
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
    let one = |key: &str, v: BoltType| convert("Note", vec![(key, v)]).0;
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

    let (p, l) = convert("Note", vec![("xs", ab.clone())]);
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
    let (q, _) = convert("Note", vec![("xs", ba)]);
    assert_ne!(
        node_print("Note", 1, &p),
        node_print("Note", 1, &q),
        "a list is ordered: the reverse is another value"
    );

    // NORMALISATION (documented): a Bolt map has no order, obrain's `Map` is a
    // BTreeMap. Whatever order the source keys came in, the output is sorted, and
    // the content is the same.
    let mk = |keys: &[&str]| bolt::map(keys.iter().map(|k| (*k, int(k.len() as i64))).collect());
    let (a, la) = convert("Note", vec![("m", mk(&["zz", "a", "mmm"]))]);
    let (b, lb) = convert("Note", vec![("m", mk(&["mmm", "zz", "a"]))]);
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
        let (p, l) = convert("Plan", vec![("id", s(v))]);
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
    let (props, _) = convert("", vec![("w", bolt::integer(1))]);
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

// ── 6. Where a fingerprint on the OUTPUT ALONE would mislead ───────────────

#[test]
fn an_output_only_fingerprint_cannot_see_what_the_source_oracle_sees() {
    // Three different instants at the source...
    let sources = [
        "2026-11-20T10:00:00.123456789Z",
        "2026-11-20T10:00:00.123456999Z",
        "2026-11-20T10:00:00.123456000Z",
    ];
    let mut prints = Vec::new();
    let mut lost = 0u64;
    for src in sources {
        let (p, l) = convert("Note", vec![("created_at", bolt_dt(src))]);
        lost += l.sub_microsecond;
        prints.push(node_print("Note", 1, &p));
    }
    // ...ONE output. A fingerprint of the converted values is identical for the
    // three, and `finish_copy` would compare it with itself: it agrees.
    assert_eq!(prints[0], prints[1]);
    assert_eq!(prints[1], prints[2]);
    // The source-derived oracle is what says two of the three changed.
    let by_oracle = sources
        .iter()
        .filter(|s| oracle("Note", "created_at", dt(s)).0 != Class::Fidelity)
        .count() as u64;
    assert_eq!(by_oracle, 2);
    assert_eq!(lost, by_oracle, "and the counters agree with it, exactly");

    // D02b preserves the three signed instants separately. First establish
    // fidelity against the source, then check that the fingerprints see it.
    let mut signed_hashes = std::collections::BTreeSet::new();
    for src in sources {
        let (p, losses) = convert("Tombstone", vec![("issued_at", bolt_dt(src))]);
        assert_eq!(losses, Losses::default(), "{src}");
        let source_nanos = dt(src).timestamp_nanos_opt().unwrap();
        assert_signed_utc(&p, "issued_at", source_nanos, src);
        assert!(signed_hashes.insert(node_print("Tombstone", 1, &p).hash));
    }
}
