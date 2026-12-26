//! HTTP API for the orchestrator
#[allow(unused_imports)]
use crate::neo4j::traits::*;

#[cfg(test)]
mod decision_global_tests;
pub mod handlers;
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

pub use po_contract::dates::a_date;
pub use query::*;
pub use routes::create_router;

/// Distinguishes "field absent" from "field set to null".
///
/// `Option<T>` alone conflates the two: `{}` and `{"project_id": null}` both
/// give `None`. Re-scoping needs them apart — absent means "leave the scope
/// alone", null means "make it transverse". Declared as `Option<Option<T>>`
/// with `#[serde(default, deserialize_with = "double_option")]`.
pub fn double_option<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de>,
{
    serde::Deserialize::deserialize(deserializer).map(Some)
}
