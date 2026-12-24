//! The signature of a tombstone covers its instant to the nanosecond: it survives `props_of`.
//! No Neo4j, no engine, no base: the real glue (`props_of`), the real signer
//! (`sign_tombstone_with_key`), the real verifier (`verify_tombstone_ed25519`,
//! `verify_tombstone_authority`), the real obrain writer's property list
//! (`proprietes_tombe`) and the real obrain reader (`lire_tombe`).
//!
//! The same facts on the real path (throwaway Neo4j → copy → PO reopens) are in
//! `tests/obrain_migrateur_tombstone.rs`.

use super::super::props_of;
use super::*;
use crate::neo4j::bolt_fixtures as bolt;
use crate::obrain::sharing::{lire_tombe, proprietes_tombe};
use crate::reception::anchor::SignedTombstone;
use crate::sharing::tombstone::{
    sign_tombstone_with_key, verify_tombstone_authority, verify_tombstone_ed25519,
};
use ed25519_dalek::SigningKey;

fn key() -> SigningKey {
    SigningKey::from_bytes(&[7u8; 32])
}

fn fixed(rfc3339: &str) -> chrono::DateTime<chrono::FixedOffset> {
    chrono::DateTime::parse_from_rfc3339(rfc3339).unwrap()
}

fn utc(rfc3339: &str) -> chrono::DateTime<chrono::Utc> {
    fixed(rfc3339).with_timezone(&chrono::Utc)
}

/// The real glue on one node.
fn convert(entries: Vec<(&str, BoltType)>) -> Result<(Props, Losses), String> {
    let mut l = Losses::default();
    props_of(&bolt::property_row(entries), &mut l, |_, _, _| ())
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
        ("content_hash", bolt::text(&signed.content_hash)),
        ("issuer_did", bolt::text(&signed.issuer_did)),
        ("signature_hex", bolt::text(&signed.signature_hex)),
        ("reason", bolt::text(signed.reason.as_deref().unwrap_or(""))),
        ("issued_at", bolt::datetime(source_instant)),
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
        // another offset, same instant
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
        let (props, losses) = convert(source_of(&signed, fixed(source_spelling))).unwrap();
        let why = format!("{signed_at} (source {source_spelling})");
        // FIDELITY: nothing counted, nothing refused.
        assert_eq!(losses, Losses::default(), "{why}");
        assert_eq!(losses.refusal(), None, "{why}");
        assert_eq!(props.len(), proprietes_tombe(&signed).len(), "{why}");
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
        read_back(&convert(source_of(t, at)).unwrap().0)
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
    let (props, losses) = convert(source_of(&original, altered_at)).unwrap();
    assert_eq!(losses, Losses::default());
    let back = read_back(&props);
    assert_eq!(back.issued_at, altered_at.with_timezone(&chrono::Utc));
    assert!(
        !verify_tombstone_ed25519(&back),
        "the copy neither heals nor invents a valid signature"
    );
    // And the original is still valid next to it.
    let at = original.issued_at.fixed_offset();
    let (props, _) = convert(source_of(&original, at)).unwrap();
    assert!(verify_tombstone_ed25519(&read_back(&props)));
}

#[test]
fn an_instant_that_the_source_does_not_give_is_refused() {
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
    let (_, l) = convert(with_issued(bolt::local_datetime(naive))).unwrap();
    assert_eq!(l.local_datetime, 1);
    assert!(l.refusal().is_some());

    // A zone NAME: only its offset would be kept. Refused (either the read fails
    // or the cause is counted).
    let named = with_issued(bolt::datetime_zone_id(naive, "Europe/Paris"));
    if let Ok((_, l)) = convert(named) {
        assert!(l.refusal().is_some(), "{l:?}");
    }

    // A value that is already text is carried unchanged.
    let text = bolt::text("2026-11-20T10:00:00.123456789Z");
    let (p, l) = convert(with_issued(text)).unwrap();
    assert_eq!(l, Losses::default());
    assert_eq!(
        as_str(get(&p, "issued_at")),
        "2026-11-20T10:00:00.123456789Z"
    );
}
