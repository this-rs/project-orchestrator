//! D02b — `Tombstone.issued_at` keeps its signature through `props_of`.
//! No Neo4j, no engine, no base: the real glue (`props_of`), the real signer
//! (`sign_tombstone_with_key`), the real verifier (`verify_tombstone_ed25519`,
//! `verify_tombstone_authority`), the real obrain writer's property list
//! (`proprietes_tombe`) and the real obrain reader (`lire_tombe`).
//!
//! The same facts on the real path (throwaway Neo4j → copy → PO reopens) are in
//! `tests/obrain_migrateur_tombstone.rs`.

use super::super::props_of;
use super::*;
use crate::obrain::sharing::{lire_tombe, proprietes_tombe};
use crate::reception::anchor::SignedTombstone;
use crate::sharing::tombstone::{
    sign_tombstone_with_key, verify_tombstone_authority, verify_tombstone_ed25519,
};
use ed25519_dalek::SigningKey;
use neo4rs::{BoltDateTimeZoneId, BoltList, BoltLocalDateTime, BoltMap, BoltString, Row};
use std::collections::HashMap;

fn key() -> SigningKey {
    SigningKey::from_bytes(&[7u8; 32])
}

fn fixed(rfc3339: &str) -> chrono::DateTime<chrono::FixedOffset> {
    chrono::DateTime::parse_from_rfc3339(rfc3339).unwrap()
}

fn utc(rfc3339: &str) -> chrono::DateTime<chrono::Utc> {
    fixed(rfc3339).with_timezone(&chrono::Utc)
}

fn bolt(c: chrono::DateTime<chrono::FixedOffset>) -> BoltType {
    BoltType::DateTime(neo4rs::BoltDateTime::from(c))
}

fn text(x: &str) -> BoltType {
    BoltType::String(BoltString::new(x))
}

/// The real glue on one node of `label`.
fn convert(label: &str, entries: Vec<(&str, BoltType)>) -> Result<(Props, Losses), String> {
    let mut m = HashMap::new();
    for (k, v) in entries {
        m.insert(BoltString::new(k), v);
    }
    let row = Row::new(
        BoltList {
            value: vec![text("p")],
        },
        BoltList {
            value: vec![BoltType::Map(BoltMap { value: m })],
        },
    );
    let mut l = Losses::default();
    props_of(&row, label, &mut l)
        .map(|p| (p, l))
        .map_err(|e| e.to_string())
}

type Props = Vec<(&'static str, Value)>;

fn get<'a>(p: &'a Props, key: &str) -> Option<&'a Value> {
    p.iter().find(|(k, _)| *k == key).map(|(_, v)| v)
}

fn as_str(v: Option<&Value>) -> &str {
    match v {
        Some(Value::String(s)) => s.as_str(),
        other => panic!("not a string: {other:?}"),
    }
}

/// What Neo4j holds for `signed`, as the copy reads it: the four text fields plus
/// `issued_at` as the Bolt DateTime of `source_instant`.
fn source_of(
    signed: &SignedTombstone,
    source_instant: chrono::DateTime<chrono::FixedOffset>,
) -> Vec<(&'static str, BoltType)> {
    vec![
        ("content_hash", text(&signed.content_hash)),
        ("issuer_did", text(&signed.issuer_did)),
        ("signature_hex", text(&signed.signature_hex)),
        ("reason", text(signed.reason.as_deref().unwrap_or(""))),
        ("issued_at", bolt(source_instant)),
    ]
}

/// The tombstone PO reads back from the converted properties (the real reader).
fn read_back(props: &Props) -> SignedTombstone {
    lire_tombe(&|k: &str| get(props, k).cloned()).expect("the obrain reader accepts the node")
}

#[test]
fn a_signed_tombstone_keeps_its_instant_signature_and_authority_through_props_of() {
    // (what the signer signed, how the SOURCE spells the same instant)
    let cases = [
        (
            "2026-11-20T10:00:00.123456789Z",
            "2026-11-20T10:00:00.123456789Z",
        ),
        // another offset, same instant: UTC is the signed form
        (
            "2026-11-20T10:00:00.123456789Z",
            "2026-11-20T11:00:00.123456789+01:00",
        ),
        // before the epoch (floor semantics would break this one)
        (
            "1969-07-20T20:17:40.999999999Z",
            "1969-07-20T20:17:40.999999999Z",
        ),
        (
            "2026-11-20T10:00:00.123456001Z",
            "2026-11-20T10:00:00.123456001Z",
        ),
        (
            "2026-11-20T10:00:00.123456999Z",
            "2026-11-20T10:00:00.123456999Z",
        ),
        // already microsecond aligned, and whole seconds: also exact, same path
        ("2026-11-20T10:00:00.123456Z", "2026-11-20T10:00:00.123456Z"),
        ("2026-11-20T10:00:00Z", "2026-11-20T10:00:00Z"),
    ];
    for (n, (signed_at, source_spelling)) in cases.into_iter().enumerate() {
        let signed = sign_tombstone_with_key(
            &key(),
            format!("hash-{n}"),
            utc(signed_at),
            Some("rgpd".into()),
        );
        assert!(verify_tombstone_ed25519(&signed), "{signed_at}: sanity");
        let (props, losses) =
            convert("Tombstone", source_of(&signed, fixed(source_spelling))).unwrap();
        let why = format!("{signed_at} (source {source_spelling})");
        // FIDELITY: nothing counted, nothing refused.
        assert_eq!(losses, Losses::default(), "{why}");
        assert_eq!(losses.refusal(), None, "{why}");
        // Same bytes as the obrain writer puts in that field for that instant.
        assert_eq!(
            as_str(get(&props, "issued_at")),
            as_str(get(&proprietes_tombe(&signed), "issued_at")),
            "{why}"
        );
        // The real reader, then the real verifier.
        let back = read_back(&props);
        assert_eq!(back.issued_at, signed.issued_at, "{why}");
        assert!(verify_tombstone_ed25519(&back), "{why}: signature");
        assert_eq!(
            verify_tombstone_authority(&back, Some(&signed.issuer_did)),
            Ok(()),
            "{why}: authority"
        );
        assert!(
            verify_tombstone_authority(&back, Some("did:key:z6MkOther")).is_err(),
            "{why}: not the owner"
        );
        assert!(
            verify_tombstone_authority(&back, None).is_err(),
            "{why}: unknown owner is refused"
        );
    }
}

#[test]
fn two_instants_in_the_same_microsecond_stay_two_and_swapping_them_breaks_the_signature() {
    let a = sign_tombstone_with_key(
        &key(),
        "a".into(),
        utc("2026-11-20T10:00:00.123456001Z"),
        None,
    );
    let b = sign_tombstone_with_key(
        &key(),
        "b".into(),
        utc("2026-11-20T10:00:00.123456999Z"),
        None,
    );
    let read = |t: &SignedTombstone| {
        let at = t.issued_at.fixed_offset();
        read_back(&convert("Tombstone", source_of(t, at)).unwrap().0)
    };
    let (ra, rb) = (read(&a), read(&b));
    assert_ne!(ra.issued_at, rb.issued_at, "one microsecond, two instants");
    assert!(verify_tombstone_ed25519(&ra) && verify_tombstone_ed25519(&rb));
    // Each signature covers ITS nanoseconds: the other's instant does not verify.
    let mut crossed = ra.clone();
    crossed.issued_at = rb.issued_at;
    assert!(!verify_tombstone_ed25519(&crossed));
}

#[test]
fn an_altered_instant_is_carried_as_it_is_and_still_fails_verification() {
    let original = sign_tombstone_with_key(
        &key(),
        "h".into(),
        utc("2026-11-20T10:00:00.123456789Z"),
        None,
    );
    // The source holds the SAME signature with an instant one nanosecond earlier.
    let altered_at = fixed("2026-11-20T10:00:00.123456788Z");
    let (props, losses) = convert("Tombstone", source_of(&original, altered_at)).unwrap();
    assert_eq!(losses, Losses::default());
    let back = read_back(&props);
    assert_eq!(back.issued_at, altered_at.with_timezone(&chrono::Utc));
    assert!(
        !verify_tombstone_ed25519(&back),
        "the copy neither heals nor invents a valid signature"
    );
    // And the original is still valid next to it.
    let (props, _) = convert(
        "Tombstone",
        source_of(&original, original.issued_at.fixed_offset()),
    )
    .unwrap();
    assert!(verify_tombstone_ed25519(&read_back(&props)));
}

#[test]
fn what_does_not_convert_exactly_keeps_its_refusal_or_its_general_rule() {
    let signed = sign_tombstone_with_key(&key(), "h".into(), utc("2026-11-20T10:00:00Z"), None);
    let naive = chrono::NaiveDate::from_ymd_opt(2026, 11, 20)
        .unwrap()
        .and_hms_nano_opt(10, 0, 0, 123_456_789)
        .unwrap();
    let with_issued = |v: BoltType| {
        let mut e = source_of(&signed, fixed("2026-11-20T10:00:00Z"));
        e.retain(|(k, _)| *k != "issued_at");
        e.push(("issued_at", v));
        e
    };

    // A LOCAL datetime has no instant to sign: refused, as before.
    let (_, l) = convert(
        "Tombstone",
        with_issued(BoltType::LocalDateTime(BoltLocalDateTime::from(naive))),
    )
    .unwrap();
    assert_eq!(l.local_datetime, 1);
    assert!(l.refusal().is_some());

    // A zone NAME: obrain keeps the offset only. Refused (either the read fails
    // or the cause is counted) — never turned into an exact text.
    match convert(
        "Tombstone",
        with_issued(BoltType::DateTimeZoneId(BoltDateTimeZoneId::from((
            naive,
            "Europe/Paris",
        )))),
    ) {
        Err(_) => {}
        Ok((p, l)) => {
            assert!(l.refusal().is_some(), "{l:?}");
            assert!(!matches!(get(&p, "issued_at"), Some(Value::String(_))));
        }
    }

    // A value that is already text is not an instant of the source: general rule,
    // carried unchanged.
    let (p, l) = convert(
        "Tombstone",
        with_issued(text("2026-11-20T10:00:00.123456789Z")),
    )
    .unwrap();
    assert_eq!(l, Losses::default());
    assert_eq!(
        as_str(get(&p, "issued_at")),
        "2026-11-20T10:00:00.123456789Z"
    );

    // The exception is STRICTLY `Tombstone.issued_at`: the same nanoseconds
    // anywhere else follow the general rule (a counted microsecond truncation).
    let nanos = fixed("2026-11-20T10:00:00.123456789Z");
    for (label, k) in [("Note", "issued_at"), ("Tombstone", "created_at")] {
        let (p, l) = convert(label, vec![(k, bolt(nanos))]).unwrap();
        assert!(
            matches!(get(&p, k), Some(Value::ZonedDatetime(_))),
            "{label}.{k}"
        );
        assert_eq!(l.sub_microsecond, 1, "{label}.{k}");
        assert_eq!(l.refusal(), None, "{label}.{k}");
    }

    // A year RFC 3339 cannot spell is not made into a text.
    assert!(signed_instant_text(
        "Tombstone",
        "issued_at",
        &bolt(
            chrono::NaiveDate::from_ymd_opt(10_000, 1, 1)
                .unwrap()
                .and_hms_opt(0, 0, 0)
                .unwrap()
                .and_utc()
                .fixed_offset()
        )
    )
    .is_none());
}
