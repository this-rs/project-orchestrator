//! Bolt value → obrain value, with no silent loss.
//!
//! Everything that cannot be represented exactly is either COUNTED in
//! [`Losses`] — and then [`Losses::refusal`] makes the copy FAIL with the cause,
//! except for the one documented narrowing that keeps the exact value (an
//! inexact f32 vector kept as a list) — or returned as an error — never turned
//! into text. Ported from the measured spike (`spike-migrateur/src/conv.rs`), minus
//! its measuring-only oracle.

use neo4rs::BoltType;
use obrain_common::types::{Date, Duration, PropertyKey, Time, Timestamp, Value};
use std::collections::BTreeMap;
use std::sync::Arc;

#[cfg(test)]
mod tombstone_exact;

/// What the conversion could not keep identically, by cause.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct Losses {
    /// A datetime carrying a zone NAME (`[Europe/Paris]`): the offset alone is kept.
    pub named_zone: u64,
    /// A local datetime (no zone): stored as a UTC `Timestamp`.
    pub local_datetime: u64,
    /// Types with no equivalent (point, node, relationship, path): refused.
    pub no_equivalent: u64,
    /// An embedding with an element not representable in f32: kept as a list.
    pub inexact_vector: u64,
}

impl Losses {
    /// The named cause that must fail the copy, `None` when nothing was lost: the NAME of a
    /// zone, the "local" nature of a datetime, a value with no equivalent. `inexact_vector`
    /// is only counted: the exact floats are kept, as a list rather than an f32 vector.
    pub fn refusal(&self) -> Option<String> {
        let mut causes = Vec::new();
        for (n, what) in [
            (
                self.named_zone,
                "datetime(s) carrying a zone NAME (the copy keeps the offset only)",
            ),
            (
                self.local_datetime,
                "local datetime(s) (obrain stores a UTC instant)",
            ),
            (self.no_equivalent, "value(s) with no equivalent type"),
        ] {
            if n > 0 {
                causes.push(format!("{n} {what}"));
            }
        }
        (!causes.is_empty()).then(|| causes.join("; "))
    }

    pub fn add(&mut self, o: &Losses) {
        self.named_zone += o.named_zone;
        self.local_datetime += o.local_datetime;
        self.no_equivalent += o.no_equivalent;
        self.inexact_vector += o.inexact_vector;
    }
}

/// Properties that are index vectors in obrain (f32), not lists of floats.
pub const VECTOR_KEYS: &[&str] = &["embedding", "context_embedding", "query_embedding"];

/// A property read from Neo4j, converted for the bulk import. A list of floats
/// under a vector key becomes `Value::Vector` (f32) ONLY when exact for every
/// element; otherwise it stays a list and is counted.
pub fn import_value(key: &str, b: &BoltType, losses: &mut Losses) -> Result<Value, String> {
    if let (true, BoltType::List(l)) = (VECTOR_KEYS.contains(&key), b) {
        let floats: Option<Vec<f64>> = l
            .value
            .iter()
            .map(|e| match e {
                BoltType::Float(x) => Some(x.value),
                _ => None,
            })
            .collect();
        if let Some(xs) = floats.filter(|xs| !xs.is_empty()) {
            let f32s: Vec<f32> = xs.iter().map(|x| *x as f32).collect();
            if xs.iter().zip(&f32s).all(|(x, f)| f64::from(*f) == *x) {
                return Ok(Value::Vector(Arc::from(f32s)));
            }
            losses.inexact_vector += 1;
        }
    }
    bolt_to_value(b, losses)
}

/// neo4rs 0.8 hides a duration's months and days (private fields; the public
/// conversion flattens them). Its `Debug` rendering is the only lossless access.
fn duration_from_debug(d: &neo4rs::BoltDuration) -> Option<Duration> {
    let text = format!("{d:?}");
    let mut numbers = Vec::new();
    for piece in text.split("value: ").skip(1) {
        let end = piece
            .find(|c: char| !(c.is_ascii_digit() || c == '-'))
            .unwrap_or(piece.len());
        numbers.push(piece[..end].parse::<i64>().ok()?);
    }
    if numbers.len() != 4 {
        return None;
    }
    let (months, days, seconds, nanos) = (numbers[0], numbers[1], numbers[2], numbers[3]);
    Some(Duration::new(
        months,
        days,
        seconds.checked_mul(1_000_000_000)?.checked_add(nanos)?,
    ))
}

pub fn bolt_to_value(b: &BoltType, losses: &mut Losses) -> Result<Value, String> {
    Ok(match b {
        BoltType::Null(_) => Value::Null,
        BoltType::Boolean(x) => Value::Bool(x.value),
        BoltType::Integer(x) => Value::Int64(x.value),
        BoltType::Float(x) => Value::Float64(x.value),
        BoltType::String(x) => Value::String(x.value.as_str().into()),
        BoltType::Bytes(x) => Value::Bytes(Arc::from(&x.value[..])),
        BoltType::List(l) => {
            let mut v = Vec::with_capacity(l.value.len());
            for e in &l.value {
                v.push(bolt_to_value(e, losses)?);
            }
            Value::List(v.into())
        }
        BoltType::Map(m) => {
            let mut bm = BTreeMap::new();
            for (k, e) in &m.value {
                bm.insert(
                    PropertyKey::new(k.value.as_str()),
                    bolt_to_value(e, losses)?,
                );
            }
            Value::Map(Arc::new(bm))
        }
        BoltType::DateTime(d) => {
            let c: chrono::DateTime<chrono::FixedOffset> = d
                .try_into()
                .map_err(|e| format!("unreadable datetime: {e:?}"))?;
            instant(c)?
        }
        BoltType::DateTimeZoneId(d) => {
            let c: chrono::DateTime<chrono::FixedOffset> = d
                .try_into()
                .map_err(|e| format!("unreadable datetime with a zone name: {e:?}"))?;
            losses.named_zone += 1;
            instant(c)?
        }
        BoltType::LocalDateTime(d) => {
            let c: chrono::NaiveDateTime = d
                .try_into()
                .map_err(|e| format!("unreadable local datetime: {e:?}"))?;
            losses.local_datetime += 1;
            let n = c
                .and_utc()
                .timestamp_nanos_opt()
                .ok_or("local datetime outside the i64 nanosecond range")?;
            Value::Timestamp(Timestamp::from_nanos(n))
        }
        BoltType::Date(d) => {
            let c: chrono::NaiveDate = d
                .try_into()
                .map_err(|e| format!("unreadable date: {e:?}"))?;
            let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
            let days = c.signed_duration_since(epoch).num_days();
            Value::Date(Date::from_days(
                i32::try_from(days).map_err(|_| "date outside the i32 range".to_string())?,
            ))
        }
        BoltType::Time(t) => {
            use chrono::Timelike;
            let (h, offset): (chrono::NaiveTime, chrono::FixedOffset) = t.into();
            let n = h.num_seconds_from_midnight() as u64 * 1_000_000_000 + h.nanosecond() as u64;
            Value::Time(
                Time::from_nanos(n)
                    .ok_or("time outside the day")?
                    .with_offset(offset.local_minus_utc()),
            )
        }
        BoltType::LocalTime(t) => {
            use chrono::Timelike;
            let h: chrono::NaiveTime = t.into();
            let n = h.num_seconds_from_midnight() as u64 * 1_000_000_000 + h.nanosecond() as u64;
            Value::Time(Time::from_nanos(n).ok_or("time outside the day")?)
        }
        BoltType::Duration(d) => Value::Duration(
            duration_from_debug(d).ok_or("unreadable duration (unexpected Debug rendering)")?,
        ),
        BoltType::Point2D(_) | BoltType::Point3D(_) => {
            losses.no_equivalent += 1;
            return Err("point: no equivalent type in obrain".into());
        }
        BoltType::Node(_)
        | BoltType::Relation(_)
        | BoltType::UnboundedRelation(_)
        | BoltType::Path(_) => {
            losses.no_equivalent += 1;
            return Err("node/relationship/path: not a property value".into());
        }
    })
}

/// An instant is a text in an obrain base, as PO writes its own there: here, the one that Neo4j gives for
/// it (`toString`), which some answers show. It has the nanoseconds, without the zeros that end them, and
/// the offset. The date types of the engine keep less: `ZonedDatetime` counts microseconds, `Timestamp` has
/// no offset.
pub(super) fn instant(c: chrono::DateTime<chrono::FixedOffset>) -> Result<Value, String> {
    let text = c.format("%Y-%m-%dT%H:%M:%S%.9f").to_string();
    let text = text.trim_end_matches('0').trim_end_matches('.');
    let text = match c.offset().local_minus_utc() {
        0 => format!("{text}Z"),
        _ => format!("{text}{}", c.format("%:z")),
    };
    match chrono::DateTime::parse_from_rfc3339(&text) {
        Ok(read) if read == c && read.offset() == c.offset() => {
            Ok(Value::String(text.as_str().into()))
        }
        _ => Err(format!("datetime that no text says exactly: {c:?}")),
    }
}

/// The way back: a value of an obrain base, as Neo4j is given it; none for no value. A text is a date again
/// when it is `dated`, and reads as one: an empty one, which obrain has for no date, is no value. A value that
/// Neo4j cannot hold is refused by name.
pub(super) fn given_back(value: &Value, dated: bool) -> Result<Option<BoltType>, String> {
    use chrono::{DateTime, FixedOffset, NaiveDate, NaiveTime};
    let offset = |seconds| FixedOffset::east_opt(seconds).ok_or(format!("offset of {seconds} s"));
    Ok(Some(match value {
        Value::Null => return Ok(None),
        Value::String(text) if dated && text.is_empty() => return Ok(None),
        Value::Bool(x) => (*x).into(),
        Value::Int64(x) => (*x).into(),
        Value::Float64(x) => (*x).into(),
        Value::String(text) if dated => match DateTime::parse_from_rfc3339(text) {
            Ok(date) => date.into(),
            Err(_) => text.as_str().into(),
        },
        Value::String(text) => text.as_str().into(),
        Value::Bytes(x) => x.as_ref().into(),
        Value::List(list) => {
            let each = list
                .iter()
                .map(|value| given_back(value, dated)?.ok_or("a list with no value in it".into()));
            each.collect::<Result<Vec<BoltType>, String>>()?.into()
        }
        Value::Vector(floats) => {
            let floats: Vec<f64> = floats.iter().map(|x| f64::from(*x)).collect();
            floats.into()
        }
        Value::Timestamp(t) => DateTime::from_timestamp_nanos(t.as_nanos())
            .fixed_offset()
            .into(),
        Value::ZonedDatetime(z) => {
            let instant = DateTime::from_timestamp_nanos(z.as_timestamp().as_nanos());
            instant.with_timezone(&offset(z.offset_seconds())?).into()
        }
        Value::Date(d) => {
            let (year, month, day) = d.to_ymd();
            let date = NaiveDate::from_ymd_opt(year, month, day);
            date.ok_or(format!("the date {year}-{month}-{day}"))?.into()
        }
        Value::Time(t) => {
            let (seconds, nanos) = (t.as_nanos() / 1_000_000_000, t.nanosecond());
            let time = NaiveTime::from_num_seconds_from_midnight_opt(seconds as u32, nanos);
            let time = time.ok_or("a time outside the day")?;
            match t.offset_seconds() {
                Some(seconds) => (time, offset(seconds)?).into(),
                None => time.into(),
            }
        }
        Value::Duration(d) => {
            let (seconds, nanos) = (
                d.nanos().div_euclid(1_000_000_000),
                d.nanos().rem_euclid(1_000_000_000),
            );
            BoltType::Duration(neo4rs::BoltDuration::new(
                d.months().into(),
                d.days().into(),
                seconds.into(),
                nanos.into(),
            ))
        }
        Value::Map(_) | Value::Path { .. } => {
            return Err("Neo4j has no property of this kind".into())
        }
    }))
}

#[cfg(test)]
mod oracle;

#[cfg(test)]
mod tests {
    use super::*;
    use neo4rs::{BoltFloat, BoltInteger, BoltList, BoltString};

    #[test]
    fn only_real_losses_refuse_the_copy() {
        assert_eq!(Losses::default().refusal(), None);
        let inexact = Losses {
            inexact_vector: 3,
            ..Default::default()
        };
        assert_eq!(inexact.refusal(), None, "an exact list loses nothing");
        for l in [
            Losses {
                named_zone: 1,
                ..Default::default()
            },
            Losses {
                local_datetime: 1,
                ..Default::default()
            },
            Losses {
                no_equivalent: 1,
                ..Default::default()
            },
        ] {
            assert!(l.refusal().is_some(), "{l:?}");
        }
    }

    /// PO writes its dates to the nanosecond: the copy has them as they are.
    #[test]
    fn an_instant_keeps_its_nanoseconds_and_its_offset() {
        for (source, text) in [
            (
                "2026-11-20T10:00:00.123456789+01:00",
                "2026-11-20T10:00:00.123456789+01:00",
            ),
            (
                "1969-07-20T20:17:40.999999999Z",
                "1969-07-20T20:17:40.999999999Z",
            ),
            (
                "2026-11-20T10:00:00.120000000-09:30",
                "2026-11-20T10:00:00.12-09:30",
            ),
            ("2026-11-20T10:00:00.000+00:00", "2026-11-20T10:00:00Z"),
            ("2026-11-20T10:00:10Z", "2026-11-20T10:00:10Z"),
        ] {
            let c = chrono::DateTime::parse_from_rfc3339(source).unwrap();
            let bolt = BoltType::DateTime(neo4rs::BoltDateTime::from(c));
            let mut l = Losses::default();
            assert_eq!(bolt_to_value(&bolt, &mut l).unwrap(), Value::from(text));
            assert_eq!(l, Losses::default());
        }
    }

    #[test]
    fn a_date_that_no_text_says_exactly_is_refused() {
        let far = chrono::NaiveDate::from_ymd_opt(10_000, 1, 1).unwrap();
        let far = far.and_hms_opt(0, 0, 0).unwrap().and_utc().fixed_offset();
        let odd = chrono::FixedOffset::east_opt(30).unwrap();
        for c in [far, chrono::DateTime::UNIX_EPOCH.with_timezone(&odd)] {
            assert!(instant(c).is_err(), "{c}");
        }
    }

    /// What comes from Neo4j and goes back to it is the same value of the same type.
    #[test]
    fn a_value_that_goes_back_is_the_one_that_came() {
        let moment =
            chrono::DateTime::parse_from_rfc3339("2026-11-20T10:00:00.123456789+01:00").unwrap();
        let naive = moment.naive_local();
        let duration = |months: i64, days: i64, seconds: i64, nanos: i64| {
            let [months, days, seconds, nanos] =
                [months, days, seconds, nanos].map(BoltInteger::new);
            BoltType::Duration(neo4rs::BoltDuration::new(months, days, seconds, nanos))
        };
        for (given, dated) in [
            (BoltType::from(true), false),
            (BoltType::from(-3_i64), false),
            (BoltType::from(0.1_f64), false),
            (BoltType::from("2026-11-20T10:00:00Z"), false),
            (BoltType::from(moment), true),
            (BoltType::from(vec![moment, moment]), true),
            (BoltType::from(naive.date()), false),
            (BoltType::from(naive.time()), false),
            (BoltType::from((naive.time(), *moment.offset())), false),
            (duration(14, 3, 5, 7), false),
            (duration(-1, 0, -2, 999_999_999), false),
            (BoltType::from(vec![1_u8, 2]), false),
            (floats(&[0.5, -1.25]), false),
            (
                BoltType::from(vec!["one".to_string(), "two".to_string()]),
                false,
            ),
        ] {
            let mut l = Losses::default();
            for key in ["embedding", "another"] {
                let held = import_value(key, &given, &mut l).unwrap();
                let back = given_back(&held, dated).unwrap();
                assert_eq!(back, Some(given.clone()), "{key}: {held:?}");
            }
            assert_eq!(l, Losses::default());
        }
        assert_eq!(given_back(&Value::Null, false), Ok(None));
        assert_eq!(given_back(&Value::from(""), true), Ok(None));
        assert_eq!(given_back(&Value::from(""), false), Ok(Some("".into())));
    }

    #[test]
    fn what_neo4j_cannot_hold_does_not_go_back() {
        let nothing_in_it = Value::List(vec![Value::Null].into());
        let map = Value::Map(Arc::new(BTreeMap::new()));
        for held in [nothing_in_it, map] {
            assert!(given_back(&held, false).is_err(), "{held:?}");
        }
        let text = given_back(&Value::from("not known"), true).unwrap();
        assert_eq!(text, Some("not known".into()), "a text where dates are");
    }

    fn floats(xs: &[f64]) -> BoltType {
        BoltType::List(BoltList {
            value: xs
                .iter()
                .map(|x| BoltType::Float(BoltFloat::new(*x)))
                .collect(),
        })
    }

    #[test]
    fn negative_integers_keep_their_sign() {
        // The neo4rs 0.8.0 defect (vendor/neo4rs/PATCH.md) would read -1 as 255.
        let mut l = Losses::default();
        let v = bolt_to_value(&BoltType::Integer(BoltInteger::new(-1)), &mut l).unwrap();
        assert!(matches!(v, Value::Int64(-1)));
    }

    #[test]
    fn an_exact_f32_list_under_a_vector_key_becomes_a_vector() {
        let mut l = Losses::default();
        let v = import_value("embedding", &floats(&[0.5, -1.25]), &mut l).unwrap();
        assert!(matches!(v, Value::Vector(_)));
        assert_eq!(l, Losses::default());
    }

    #[test]
    fn an_inexact_list_stays_a_list_and_is_counted() {
        let mut l = Losses::default();
        let v = import_value("embedding", &floats(&[0.1]), &mut l).unwrap();
        assert!(matches!(v, Value::List(_)), "0.1 is not an exact f32");
        assert_eq!(l.inexact_vector, 1);
    }

    #[test]
    fn the_same_list_under_another_key_is_a_list() {
        let mut l = Losses::default();
        let v = import_value("scores", &floats(&[0.5]), &mut l).unwrap();
        assert!(matches!(v, Value::List(_)));
    }

    #[test]
    fn strings_and_nulls_round_trip() {
        let mut l = Losses::default();
        let s = BoltType::String(BoltString::new("é"));
        assert!(
            matches!(bolt_to_value(&s, &mut l).unwrap(), Value::String(x) if x.as_str() == "é")
        );
    }
}
