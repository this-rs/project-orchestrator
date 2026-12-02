//! Bolt INPUT values for tests of the Neo4j → obrain copy.
//!
//! This is the adapter's side of the storage boundary (`xtask storage-boundary`):
//! the driver types are built HERE, in `src/neo4j/`, and the migrator's tests ask for
//! them by function. A test that checks the converter against an oracle derived from
//! its input (`storage/migrator/conv/oracle.rs`) names no driver type itself and
//! never re-implements one. Test-only, and only where the migrator exists: nothing
//! of it reaches a production build, and no driver type is re-exported.

use neo4rs::{
    BoltDate, BoltDateTime, BoltDateTimeZoneId, BoltInteger, BoltList, BoltLocalDateTime, BoltMap,
    BoltNull, BoltString, BoltType, Row,
};

pub(crate) fn text(x: &str) -> BoltType {
    BoltType::String(BoltString::new(x))
}

pub(crate) fn integer(i: i64) -> BoltType {
    BoltType::Integer(BoltInteger::new(i))
}

pub(crate) fn null() -> BoltType {
    BoltType::Null(BoltNull)
}

pub(crate) fn list(items: Vec<BoltType>) -> BoltType {
    BoltType::List(BoltList { value: items })
}

/// A Bolt map; its keys come back in no particular order, like the server's.
pub(crate) fn map(entries: Vec<(&str, BoltType)>) -> BoltType {
    let mut m = BoltMap::new();
    for (k, v) in entries {
        m.put(BoltString::new(k), v);
    }
    BoltType::Map(m)
}

/// A Bolt DateTime (instant + offset), as Neo4j sends a `datetime`.
pub(crate) fn datetime(c: chrono::DateTime<chrono::FixedOffset>) -> BoltType {
    BoltType::DateTime(BoltDateTime::from(c))
}

/// A Bolt LocalDateTime: a wall clock with NO instant (no offset). The copy has
/// nothing to convert exactly — the refusal of `#1307` must survive.
pub(crate) fn local_datetime(naive: chrono::NaiveDateTime) -> BoltType {
    BoltType::LocalDateTime(BoltLocalDateTime::from(naive))
}

/// A Bolt DateTime carrying a zone NAME (`Europe/Paris`): the instant is there,
/// the zone is a name obrain does not keep — only the offset survives.
pub(crate) fn datetime_zone_id(naive: chrono::NaiveDateTime, zone: &str) -> BoltType {
    BoltType::DateTimeZoneId(BoltDateTimeZoneId::from((naive, zone)))
}

pub(crate) fn date(d: chrono::NaiveDate) -> BoltType {
    BoltType::Date(BoltDate::from(d))
}

/// The one-column row the copy reads for an entity: column `p`, a map of its
/// properties (the shape `migrator::props_of` expects).
pub(crate) fn property_row(entries: Vec<(&str, BoltType)>) -> Row {
    Row::new(
        BoltList {
            value: vec![text("p")],
        },
        BoltList {
            value: vec![map(entries)],
        },
    )
}
