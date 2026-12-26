//! PORT-DATES — a migrated date is READ, not replaced by the time of the read.
//!
//! The migrator wrote `ZonedDatetime` (faithful to Neo4j's zoned `DateTime`) before it wrote texts,
//! while the portage used to read dates with `as_str()` only: a `ZonedDatetime`
//! was therefore indistinguishable from a missing property. Two consequences,
//! both silent: `created_at` "absent" quarantined every migrated node, and
//! `decided_at` "absent" was replaced by `Utc::now()` — the decision appeared to
//! have been taken at the moment of the read.
//!
//! These tests write the date the way the migrator does, in the base, then
//! reopen through the portage. They fail on the `as_str()` shape and pass on the
//! single decoder (`obrain::date_propriete`).
#![cfg(feature = "obrain-backend")]

use std::path::Path;

use chrono::{TimeZone, Utc};
use obrain_common::types::{Timestamp, Value, ZonedDatetime};
use project_orchestrator::neo4j::models::{PlanNode, PlanStatus};
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::obrain::{
    etiquettes, Creation, ObrainGraphStore, MARQUEUR_PO, SCHEMA_PO,
};
use uuid::Uuid;

async fn open(path: &Path) -> ObrainGraphStore {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || ObrainGraphStore::open(path, Creation::Permise))
        .await
        .unwrap()
        .unwrap()
}

/// Write straight into a closed base, the way the migrator does.
async fn write_foreign(base: &Path, f: impl FnOnce(&obrain_engine::ObrainDB) + Send + 'static) {
    let base = base.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let db = obrain_engine::ObrainDB::open(&base).unwrap();
        f(&db);
        db.commit_wal().unwrap();
        db.close().unwrap();
        std::fs::write(base.join(MARQUEUR_PO), SCHEMA_PO).unwrap();
    })
    .await
    .unwrap();
}

/// The instant the migrator would have written, to the microsecond.
fn quand() -> chrono::DateTime<Utc> {
    Utc.with_ymd_and_hms(2021, 3, 4, 5, 6, 7).unwrap() + chrono::Duration::microseconds(123_456)
}

fn zoned(dt: chrono::DateTime<Utc>) -> Value {
    Value::ZonedDatetime(ZonedDatetime::from_timestamp_offset(
        Timestamp::from_micros(dt.timestamp_micros()),
        0,
    ))
}

#[tokio::test]
async fn a_decision_migrated_with_a_zoned_datetime_keeps_its_instant() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    {
        // Creates the base and its schema marker.
        open(&base).await.close().await.unwrap();
    }
    let id = Uuid::new_v4();
    let attendu = quand();
    write_foreign(&base, move |db| {
        db.create_node_with_props(
            &["Decision"],
            vec![
                ("id", Value::from(id.to_string())),
                ("description", Value::from("migrated decision")),
                ("rationale", Value::from("written by the migrator")),
                ("decided_at", zoned(attendu)),
            ],
        );
    })
    .await;

    let store = open(&base).await;
    // Nothing to quarantine: the date is READABLE, it was only written in a
    // shape the old reader did not know.
    let quarantaine = &store.rapport_d_ouverture().en_quarantaine;
    assert!(
        quarantaine.is_empty(),
        "un nœud lisible a été mis en quarantaine : {quarantaine:?}"
    );
    let decision = store
        .get_decision(id)
        .await
        .unwrap()
        .expect("la décision migrée est lisible");
    assert_eq!(
        decision.decided_at.timestamp_micros(),
        attendu.timestamp_micros(),
        "decided_at a été remplacé par une autre date (le temps de la lecture ?)"
    );
}

/// A date nobody can read, written the way a foreign base may hold it.
fn illisible() -> Value {
    Value::from("pas une date")
}

/// An OPTIONAL date that is present but unreadable is read ABSENT (with a
/// warning): the project and the persona stay served instead of being quarantined.
#[tokio::test]
async fn an_unreadable_optional_date_is_read_absent_and_the_node_stays_served() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    open(&base).await.close().await.unwrap();
    let (pid, tid) = (Uuid::new_v4(), Uuid::new_v4());
    let cree = quand();
    write_foreign(&base, move |db| {
        db.create_node_with_props(
            &["Project"],
            vec![
                ("id", Value::from(pid.to_string())),
                ("name", Value::from("p")),
                ("slug", Value::from("p")),
                ("created_at", zoned(cree)),
                ("last_synced", illisible()),
            ],
        );
        etiquettes::creer_avec(
            db,
            "Persona",
            vec![
                ("id", Value::from(tid.to_string())),
                ("name", Value::from("pe")),
                ("status", Value::from("active")),
                ("energy", Value::from(0.5)),
                ("created_at", zoned(cree)),
                ("updated_at", illisible()),
            ],
        );
    })
    .await;
    let store = open(&base).await;
    let quarantaine = &store.rapport_d_ouverture().en_quarantaine;
    assert!(
        quarantaine.is_empty(),
        "mis en quarantaine : {quarantaine:?}"
    );
    let p = store.get_project(pid).await.unwrap().expect("projet servi");
    assert!(p.last_synced.is_none());
    assert_eq!(p.created_at.timestamp_micros(), cree.timestamp_micros());
    let pe = store
        .get_persona(tid)
        .await
        .unwrap()
        .expect("persona servie");
    assert!(pe.updated_at.is_none());
}

/// A REQUIRED date unreadable stays a named quarantine (never replaced).
#[tokio::test]
async fn an_unreadable_required_date_is_still_quarantined() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    open(&base).await.close().await.unwrap();
    let pid = Uuid::new_v4();
    write_foreign(&base, move |db| {
        db.create_node_with_props(
            &["Project"],
            vec![
                ("id", Value::from(pid.to_string())),
                ("name", Value::from("p")),
                ("slug", Value::from("p")),
                ("created_at", illisible()),
            ],
        );
    })
    .await;
    let store = open(&base).await;
    assert_eq!(store.rapport_d_ouverture().en_quarantaine.len(), 1);
    assert!(store.get_project(pid).await.unwrap().is_none());
}

/// SECURITY: a signed tombstone whose `issued_at` is unreadable is KEPT and the
/// hash stays revoked (fail-closed). Quarantined, `is_tombstoned` answered an
/// error where Neo4j answers "revoked": a revocation lost to a bad date.
#[tokio::test]
async fn a_tombstone_with_an_unreadable_issued_at_stays_a_revocation() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    open(&base).await.close().await.unwrap();
    write_foreign(&base, move |db| {
        etiquettes::creer_avec(
            db,
            "Tombstone",
            vec![
                ("content_hash", Value::from("h-revoque")),
                ("issuer_did", Value::from("did:key:abc")),
                ("signature_hex", Value::from("ab12cd34")),
                ("issued_at", illisible()),
                ("reason", Value::from("")),
            ],
        );
    })
    .await;
    let store = open(&base).await;
    assert!(
        store.is_tombstoned("h-revoque").await.unwrap(),
        "la révocation a été perdue"
    );
    let tombes = store.list_tombstones().await.unwrap();
    assert_eq!(tombes.len(), 1);
    assert_eq!(tombes[0].issued_at, chrono::DateTime::UNIX_EPOCH);
}

/// A read-modify-write must not erase what it read as absent only because it was
/// unreadable: `update_persona` on another field leaves the raw `last_activated`.
#[tokio::test]
async fn update_persona_keeps_an_unreadable_last_activated_as_stored() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    open(&base).await.close().await.unwrap();
    let id = Uuid::new_v4();
    write_foreign(&base, move |db| {
        etiquettes::creer_avec(
            db,
            "Persona",
            vec![
                ("id", Value::from(id.to_string())),
                ("name", Value::from("pe")),
                ("status", Value::from("active")),
                ("energy", Value::from(0.5)),
                ("created_at", zoned(quand())),
                ("last_activated", illisible()),
            ],
        );
    })
    .await;
    let store = open(&base).await;
    let mut p = store.get_persona(id).await.unwrap().expect("servie");
    assert!(p.last_activated.is_none());
    p.description = "autre champ".into();
    store.update_persona(&p).await.unwrap();
    store.close().await.unwrap();

    let base2 = base.clone();
    let brut = tokio::task::spawn_blocking(move || {
        let db = obrain_engine::ObrainDB::open(&base2).unwrap();
        let n = etiquettes::noeuds(&db, "Persona")[0];
        let v = db
            .get_node(n)
            .unwrap()
            .get_property("last_activated")
            .cloned();
        db.close().unwrap();
        v
    })
    .await
    .unwrap();
    assert_eq!(brut, Some(illisible()), "la valeur brute a été effacée");
}

/// `interrupt_task` does not replace an unreadable stored `interrupted_at` by "now".
#[tokio::test]
async fn interrupt_task_keeps_an_unreadable_interrupted_at_as_stored() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    open(&base).await.close().await.unwrap();
    let (plan, tid) = (Uuid::new_v4(), Uuid::new_v4());
    write_foreign(&base, move |db| {
        let n_plan = db.create_node_with_props(
            &["Plan"],
            vec![
                ("id", Value::from(plan.to_string())),
                ("title", Value::from("pl")),
                ("description", Value::from("d")),
                ("status", Value::from("Draft")),
                ("created_at", Value::from(quand().to_rfc3339())),
                ("created_by", Value::from("t")),
                ("priority", Value::from(1i64)),
            ],
        );
        let n_t = db.create_node_with_props(
            &["Task"],
            vec![
                ("id", Value::from(tid.to_string())),
                ("description", Value::from("t")),
                ("status", Value::from("Interrupted")),
                ("created_at", zoned(quand())),
                ("interrupted_at", illisible()),
            ],
        );
        db.create_edge(n_plan, n_t, "HAS_TASK");
    })
    .await;
    let store = open(&base).await;
    assert!(
        store.rapport_d_ouverture().en_quarantaine.is_empty(),
        "{:?}",
        store.rapport_d_ouverture()
    );
    store.interrupt_task(tid, "encore").await.unwrap();
    store.close().await.unwrap();
    let base2 = base.clone();
    let brut = tokio::task::spawn_blocking(move || {
        let db = obrain_engine::ObrainDB::open(&base2).unwrap();
        let n = db.store().nodes_by_label("Task")[0];
        let v = db
            .get_node(n)
            .unwrap()
            .get_property("interrupted_at")
            .cloned();
        db.close().unwrap();
        v
    })
    .await
    .unwrap();
    assert_eq!(brut, Some(illisible()), "interrupted_at illisible remplacé");
}

/// G6 — la copie officielle (~25 Go) a été REFUSÉE à l'ouverture : 1 154 plans,
/// 18 365 étapes et 31 236 notes « sans propriété `created_at` », puis 6 623
/// tâches « rattachées à un plan en quarantaine » (cascade). La propriété existe à
/// la source ET dans la copie : le migrateur l'écrit en `ZonedDatetime`. Le défaut
/// est dans le décodeur d'ouverture, qui lit `created_at` REQUIS en chaîne seule
/// (`as_str()`), pendant que les dates facultatives du même nœud passent déjà par
/// le décodeur unique. Ce test écrit la date comme le migrateur, puis rouvre.
#[tokio::test]
async fn a_required_created_at_written_as_a_zoned_datetime_does_not_quarantine_plan_step_note() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    {
        open(&base).await.close().await.unwrap();
    }
    let (plan_id, step_id, note_id) = (Uuid::new_v4(), Uuid::new_v4(), Uuid::new_v4());
    let attendu = quand();
    write_foreign(&base, move |db| {
        let n_plan = db.create_node_with_props(
            &["Plan"],
            vec![
                ("id", Value::from(plan_id.to_string())),
                ("title", Value::from("plan migré")),
                ("description", Value::from("écrit par le migrateur")),
                ("status", Value::from("Draft")),
                ("created_by", Value::from("migrateur")),
                ("priority", Value::Int64(5)),
                ("created_at", zoned(attendu)),
            ],
        );
        let n_tache = db.create_node_with_props(
            &["Task"],
            vec![
                ("id", Value::from(Uuid::new_v4().to_string())),
                ("title", Value::from("tâche migrée")),
                ("description", Value::from("d")),
                ("status", Value::from("Pending")),
                ("priority", Value::Int64(1)),
                ("created_at", zoned(attendu)),
            ],
        );
        db.create_edge(n_plan, n_tache, "HAS_TASK");
        let n_etape = db.create_node_with_props(
            &["Step"],
            vec![
                ("id", Value::from(step_id.to_string())),
                ("order", Value::Int64(0)),
                ("status", Value::from("Pending")),
                ("description", Value::from("étape migrée")),
                ("created_at", zoned(attendu)),
            ],
        );
        db.create_edge(n_tache, n_etape, "HAS_STEP");
        db.create_node_with_props(
            &["Note"],
            vec![
                ("id", Value::from(note_id.to_string())),
                ("status", Value::from("active")),
                ("note_type", Value::from("observation")),
                ("created_by", Value::from("migrateur")),
                ("content", Value::from("note migrée")),
                ("created_at", zoned(attendu)),
            ],
        );
    })
    .await;

    let store = open(&base).await;
    let quarantaine = &store.rapport_d_ouverture().en_quarantaine;
    assert!(
        quarantaine.is_empty(),
        "des nœuds lisibles ont été mis en quarantaine : {quarantaine:?}"
    );
    let plan = store
        .get_plan(plan_id)
        .await
        .unwrap()
        .expect("plan lisible");
    assert_eq!(
        plan.created_at.timestamp_micros(),
        attendu.timestamp_micros()
    );
    let note = store
        .get_note(note_id)
        .await
        .unwrap()
        .expect("note lisible");
    assert_eq!(
        note.created_at.timestamp_micros(),
        attendu.timestamp_micros()
    );
}

/// The texts of a copied base are not in the order of the instants that they say: an offset moves one, and a
/// fraction that is there comes before none. PO orders the instants, its own dates among them, and what it
/// changes in a plan leaves its date as it is.
#[tokio::test]
async fn copied_dates_are_ordered_by_their_instants() {
    let said = [
        "2026-11-20T10:00:00.25+01:00",
        "2026-11-20T10:00:00Z",
        "2026-11-20T10:00:00.5Z",
    ];
    let by_text = std::collections::BTreeSet::from(said);
    assert!(!by_text.into_iter().eq(said), "or this proves nothing");
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    open(&base).await.close().await.unwrap();
    let ids = [(); 3].map(|()| Uuid::new_v4());
    write_foreign(&base, move |db| {
        for (id, at) in ids.iter().zip(said) {
            let plan = [
                ("id", Value::from(id.to_string())),
                ("title", Value::from("copied")),
                ("description", Value::from("from Neo4j")),
                ("status", Value::from("Draft")),
                ("priority", Value::from(3_i64)),
                ("created_by", Value::from("someone")),
                ("created_at", Value::from(at)),
            ];
            db.create_node_with_props(&["Plan"], plan.to_vec());
        }
    })
    .await;

    let mut store = open(&base).await;
    assert!(store.rapport_d_ouverture().en_quarantaine.is_empty());
    let since: PlanNode = serde_json::from_value(serde_json::json!({
        "id": Uuid::new_v4(), "title": "since", "description": "written here", "status": "draft",
        "priority": 3, "created_by": "someone", "created_at": "2026-11-20T10:00:00.3Z",
    }))
    .unwrap();
    store.create_plan(&since).await.unwrap();
    let approved = PlanStatus::Approved;
    store.update_plan_status(ids[1], approved).await.unwrap();
    for _ in 0..2 {
        let newest_first = store.list_active_plans().await.unwrap();
        let newest_first: Vec<Uuid> = newest_first.iter().map(|plan| plan.id).collect();
        assert_eq!(newest_first, [ids[2], since.id, ids[1], ids[0]]);
        for (id, at) in ids.iter().zip(said) {
            let plan = store.get_plan(*id).await.unwrap().unwrap();
            assert_eq!(
                plan.created_at,
                at.parse::<chrono::DateTime<Utc>>().unwrap()
            );
        }
        store.close().await.unwrap();
        drop(store);
        store = open(&base).await;
    }
}
