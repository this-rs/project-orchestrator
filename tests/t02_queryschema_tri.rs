//! T02 — le QuerySchema RÉEL du pin 99e58ed : descripteur hérité brut contre descripteur
//! EFFECTIF de `task` monté par PO (`api::this_task_descripteur`).
//!
//! Chemin réel : `PlanModule::manifest()` → `ModuleDescriptor::from_json` (brut) ou
//! `descripteur_effectif` (brut + surcharge de `name`) → `QuerySchema::for_entity` →
//! `engine::query::parse_legacy`, le même chemin que l'hôte.
//!
//! Ce que les témoins établissent :
//! * BRUT : `name`, hérité de `Data`, est accepté en tri et en filtre (l'écart à fermer) ;
//! * EFFECTIF : `name` est refusé en tri (`this.query.field_not_sortable`) et en filtre
//!   (`this.query.field_not_filterable`), HTTP 400 ; `status` refusé ; `priority`, `due_date`,
//!   `created_at`, `updated_at` acceptés, et ce sont les SEULS champs triables ;
//! * un seul descripteur pour le catalogue et le schéma : le catalogue publié, relu, donne le
//!   même QuerySchema ;
//! * le refus a lieu AVANT le store : la lecture gardée rend l'erreur de contrat, alors qu'un
//!   tri valide atteint le store (le mock répond « non porté »).
//!
//! Lancement (filtre unique, sans base externe) :
//! `cargo test --locked --offline --features obrain-backend,mock-store,this-mount --test t02_queryschema_tri`
#![cfg(feature = "this-mount")]

use std::collections::BTreeSet;

use project_orchestrator::api::this_task_descripteur::{
    autoriser, descripteur_effectif, lire_taches_scoped, schema_task, tri_valide, ErreurLecture,
};
#[cfg(feature = "mock-store")]
use project_orchestrator::neo4j::mock::MockGraphStore;
use project_orchestrator::neo4j::{ChampTri, SensTri, TriTaches};
use this::descriptor::engine::query::parse_legacy;
use this::descriptor::query::QuerySchema;
use this::descriptor::ModuleDescriptor;
use this_module_plan::PlanModule;
use this_module_sdk::Module;
use uuid::Uuid;

const NON_TRIABLE: &str = "this.query.field_not_sortable";
const NON_FILTRABLE: &str = "this.query.field_not_filterable";

fn manifeste() -> String {
    serde_json::to_string(&PlanModule::manifest()).unwrap()
}

fn schema_brut() -> QuerySchema {
    let d = ModuleDescriptor::from_json(&manifeste()).expect("descripteur brut");
    schema_task(&d).unwrap()
}

fn schema_effectif() -> QuerySchema {
    schema_task(&descripteur_effectif(&manifeste()).unwrap()).unwrap()
}

/// `None` = accepté ; `Some((code, statut HTTP))` = refusé.
fn refus_tri(schema: &QuerySchema, tri: &str) -> Option<(String, u16)> {
    parse_legacy(schema, None, Some(tri), 1, 1)
        .err()
        .map(|e| (e.code.as_str().to_string(), e.http_status_code().as_u16()))
}

fn refus_filtre(schema: &QuerySchema, filtre: &str) -> Option<(String, u16)> {
    parse_legacy(schema, Some(filtre), None, 1, 1)
        .err()
        .map(|e| (e.code.as_str().to_string(), e.http_status_code().as_u16()))
}

#[test]
fn brut_herite_accepte_name_en_tri_et_en_filtre() {
    let brut = schema_brut();
    assert_eq!(refus_tri(&brut, "name"), None, "hérité de Data : triable");
    assert_eq!(
        refus_filtre(&brut, r#"{"name": "x"}"#),
        None,
        "hérité : filtrable"
    );
}

#[test]
fn effectif_refuse_name_en_400_tri_et_filtre() {
    let eff = schema_effectif();
    for tri in ["name", "name:desc", "priority,name"] {
        assert_eq!(
            refus_tri(&eff, tri),
            Some((NON_TRIABLE.to_string(), 400)),
            "{tri}"
        );
    }
    assert_eq!(
        refus_filtre(&eff, r#"{"name": "x"}"#),
        Some((NON_FILTRABLE.to_string(), 400))
    );
}

#[test]
fn effectif_accepte_les_quatre_et_refuse_status() {
    let eff = schema_effectif();
    for tri in [
        "priority",
        "priority:desc",
        "due_date",
        "due_date:desc",
        "created_at",
        "created_at:desc",
        "updated_at",
        "updated_at:desc",
        "due_date:desc,priority:asc",
    ] {
        assert_eq!(refus_tri(&eff, tri), None, "{tri}");
    }
    for tri in ["status", "status:desc"] {
        assert_eq!(
            refus_tri(&eff, tri),
            Some((NON_TRIABLE.to_string(), 400)),
            "{tri}"
        );
    }
}

#[test]
fn les_seuls_champs_triables_effectifs_sont_les_quatre_portes() {
    let eff = schema_effectif();
    let triables: BTreeSet<&str> = eff
        .fields
        .iter()
        .filter(|(_, f)| f.sortable)
        .map(|(nom, _)| nom.as_str())
        .collect();
    assert_eq!(
        triables,
        BTreeSet::from(["created_at", "due_date", "priority", "updated_at"])
    );
}

#[test]
fn un_seul_descripteur_pour_le_catalogue_et_le_schema() {
    let effectif = descripteur_effectif(&manifeste()).unwrap();
    // Le catalogue publié (JSON), relu, donne le même schéma que celui de l'hôte.
    let publie = effectif.to_json_pretty();
    let relu = ModuleDescriptor::from_json(&publie).expect("catalogue relisible");
    assert_eq!(schema_task(&relu).unwrap(), schema_task(&effectif).unwrap());
    // Et `name` y est publié non triable, non filtrable.
    let json: serde_json::Value = serde_json::from_str(&publie).unwrap();
    let task = json["entities"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["name"] == "task")
        .unwrap();
    let name = task["fields"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["name"] == "name")
        .expect("surcharge publiée");
    assert_ne!(name["sortable"], true);
    assert!(name["filterable"].as_array().is_none_or(|v| v.is_empty()));
}

#[test]
fn tri_valide_traduit_en_tri_taches() {
    let eff = schema_effectif();
    assert_eq!(tri_valide(&eff, None).unwrap(), TriTaches::default());
    assert_eq!(
        tri_valide(&eff, Some("due_date:desc,priority")).unwrap(),
        TriTaches {
            cles: vec![
                (ChampTri::DateEcheance, SensTri::Desc),
                (ChampTri::Priorite, SensTri::Asc),
            ],
        }
    );
}

/// Le refus précède le store. Le mock répond `Err(non porté)` à `list_plan_tasks_scoped` :
/// une erreur de contrat prouve que la lecture s'est arrêtée avant lui ; un tri valide, lui,
/// atteint le store.
#[cfg(feature = "mock-store")]
#[tokio::test]
async fn le_refus_a_lieu_avant_tout_acces_au_store() {
    let store = MockGraphStore::new();
    let eff = schema_effectif();
    let p = Uuid::new_v4();
    let projet = autoriser(&[p], p).unwrap();
    let plan = Uuid::new_v4();
    for tri in ["name", "status"] {
        match lire_taches_scoped(&store, &eff, projet, plan, Some(tri), 10, 0).await {
            Err(ErreurLecture::Contrat(e)) => {
                assert_eq!(e.code.as_str(), NON_TRIABLE, "{tri}");
                assert_eq!(e.http_status_code().as_u16(), 400, "{tri}");
            }
            autre => panic!("{tri} : refus de contrat attendu avant le store, obtenu {autre:?}"),
        }
    }
    match lire_taches_scoped(&store, &eff, projet, plan, Some("priority"), 10, 0).await {
        Err(ErreurLecture::Store(e)) => assert!(e.to_string().contains("non porté"), "{e}"),
        autre => panic!("un tri valide doit atteindre le store, obtenu {autre:?}"),
    }
}
