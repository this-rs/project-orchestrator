//! HTTP API for the orchestrator
#[allow(unused_imports)]
use crate::neo4j::traits::*;

#[cfg(test)]
mod decision_global_tests;
pub mod handlers;
#[cfg(test)]
mod links_tests;
#[cfg(test)]
pub(crate) mod list_routes_tests;
#[cfg(test)]
mod note_authors_tests;
#[cfg(test)]
mod provenance_ingress_tests;
pub mod query;
#[cfg(test)]
mod retrieval_ledger_tests;
#[cfg(all(test, feature = "obrain-backend"))]
mod roadmap_tests;
pub mod routes;
pub(crate) mod screens;
pub mod this_mount;
/// T02 — descripteur effectif de `task` (surcharge de `name`) et tri validé avant le store.
#[cfg(feature = "this-mount")]
pub mod this_task_descripteur;

#[cfg(feature = "embedded-frontend")]
pub mod embedded_frontend;
#[cfg(test)]
mod front_contract_tests;

use chrono::{DateTime, Utc};
use po_contract::dates::DateChange;

pub use po_contract::dates::a_date;
pub use po_contract::double_option;
pub use query::*;
pub use routes::create_router;

/// When something ended, after a change that says it or not. `before`: whether it was over, and since when.
///
/// What ends does so now, and what goes on again has not ended any more, unless the change says better.
pub(crate) fn end_of(
    said: DateChange,
    before: (bool, Option<DateTime<Utc>>),
    is_over: bool,
) -> DateChange {
    match (before, is_over) {
        _ if !said.is_left() => said,
        ((false, None), true) => DateChange::To(Utc::now()),
        ((true, _), false) => DateChange::Taken,
        _ => DateChange::Left,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_ends_is_dated_and_what_goes_on_again_is_not() {
        let then: DateTime<Utc> = "2026-01-02T00:00:00Z".parse().unwrap();
        let left = |before, is_over| end_of(DateChange::Left, before, is_over);
        assert!(left((false, None), true).new_date().is_some());
        assert_eq!(left((true, Some(then)), false), DateChange::Taken);
        // It was already over, or somebody said when before saying that it is: that stays.
        for (before, is_over) in [
            ((true, Some(then)), true),
            ((true, None), true),
            ((false, Some(then)), true),
            ((false, None), false),
        ] {
            assert_eq!(left(before, is_over), DateChange::Left);
        }
        for said in [DateChange::To(then), DateChange::Taken] {
            assert_eq!(end_of(said, (false, None), true), said);
        }
    }
}
