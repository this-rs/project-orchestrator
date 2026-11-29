//! T02 — la lecture scopée PASSE PAR LE CHEMIN DE L'HÔTE : `query_from_args` (this) construit la
//! `Query` typée, `lire_requete_typee` (PO) la revérifie, la traduit, puis appelle le store.
//!
//! Ce témoin prouve : (1) le refus d'un champ non triable a lieu avant le store, par l'hôte
//! lui-même et par notre garde ; (2) un tri valide atteint le store (le mock répond « non
//! porté ») ; (3) la pagination (offset, curseur, page 0, curseur invalide) est refusée avant le
//! store ; (4) le drapeau de montage reste désactivé par défaut.
//!
//! Ce témoin NE prouve PAS le montage HTTP, ni l'authentification : aucune route n'est servie
//! ici, et l'identité projet est un paramètre que l'appelant (l'hôte) fournit.
//!
//! Lancement (filtre unique, sans base externe) :
//! `cargo test --locked --offline --features obrain-backend,mock-store,this-mount --test t02_host_lecture`
//!
//! État : écrit, NON EXÉCUTÉ dans ce lot.
#![cfg(all(feature = "this-mount", feature = "mock-store"))]

use project_orchestrator::api::this_mount::enabled_from;
use project_orchestrator::api::this_task_descripteur::{
    autoriser, descripteur_effectif, lire_requete_typee, pagination, schema_task, AutoriteTaches,
    ErreurLecture, ProjetAutorise,
};
use project_orchestrator::neo4j::mock::MockGraphStore;
use this::core::query::query_from_args;
use this::descriptor::framework::codes;
use this::descriptor::query::{FilterExpr, FilterOp, Page, Query};
use this::descriptor::ContractError;
use this::descriptor::ModuleDescriptor;
use this_module_plan::PlanModule;
use this_module_sdk::Module;
use uuid::Uuid;

/// Une autorité de fixture : la session a un projet et le droit de lister. Pas un service
/// d'autorisation de production.
struct Autorite(Uuid);

impl AutoriteTaches for Autorite {
    fn projet_pour_plan(&self, _plan: Uuid) -> Result<ProjetAutorise, ContractError> {
        autoriser(&[self.0], self.0)
    }
}

fn autorite() -> Autorite {
    Autorite(Uuid::new_v4())
}

/// Le filtre de portée tel que `parse_filter_json` le construit pour `{"plan": "<uuid>"}`.
fn portee(plan: Uuid) -> FilterExpr {
    FilterExpr::Cmp {
        field: "plan".into(),
        op: FilterOp::Eq,
        value: serde_json::json!(plan),
    }
}

fn descripteur() -> ModuleDescriptor {
    let json = serde_json::to_string(&PlanModule::manifest()).unwrap();
    descripteur_effectif(&json).unwrap()
}

#[tokio::test]
async fn l_hote_refuse_name_avant_le_store() {
    // Le chemin réel de l'hôte : la vérification est faite par `query_from_args` lui-même.
    let d = descripteur();
    let task = d.entity("task").expect("entité task");
    let refus = query_from_args(Some(task), None, Some("name"), Some(10), None)
        .expect_err("name doit être refusé par l'hôte");
    assert_eq!(refus.code.as_str(), codes::QUERY_FIELD_NOT_SORTABLE);
    assert_eq!(refus.http_status_code().as_u16(), 400);
}

#[tokio::test]
async fn notre_garde_refuse_name_meme_si_l_hote_ne_l_a_pas_verifie() {
    // Défense en profondeur : une `Query` non vérifiée (sans entité) n'atteint pas le store.
    let d = descripteur();
    let schema = schema_task(&d).unwrap();
    let requete = query_from_args(None, None, Some("name"), Some(10), None).unwrap();
    let store = MockGraphStore::new();
    match lire_requete_typee(&store, &schema, &requete, &autorite()).await {
        Err(ErreurLecture::Contrat(e)) => {
            assert_eq!(e.code.as_str(), codes::QUERY_FIELD_NOT_SORTABLE)
        }
        autre => panic!("refus de contrat attendu avant le store : {autre:?}"),
    }
}

#[tokio::test]
async fn un_tri_valide_par_l_hote_atteint_le_store() {
    let d = descripteur();
    let task = d.entity("task").expect("entité task");
    let schema = schema_task(&d).unwrap();
    let plan = Uuid::new_v4();
    let requete = query_from_args(
        Some(task),
        Some(serde_json::json!({"plan": plan})),
        Some("due_date:desc,priority"),
        Some(2),
        Some(2),
    )
    .expect("tri et filtre valides par l'hôte");
    let store = MockGraphStore::new();
    match lire_requete_typee(&store, &schema, &requete, &autorite()).await {
        Err(ErreurLecture::Store(e)) => assert!(e.to_string().contains("non porté"), "{e}"),
        autre => panic!("le store doit être atteint : {autre:?}"),
    }
}

#[tokio::test]
async fn la_pagination_invalide_est_refusee_avant_le_store() {
    let d = descripteur();
    let schema = schema_task(&d).unwrap();
    let store = MockGraphStore::new();
    let cas = [
        Page::Offset { page: 0, limit: 2 },
        Page::Cursor {
            after: Some("abc".into()),
            limit: 2,
        },
    ];
    for page in cas {
        let mut q = Query::new();
        q.filter = Some(portee(Uuid::new_v4()));
        q.page = page;
        match lire_requete_typee(&store, &schema, &q, &autorite()).await {
            Err(ErreurLecture::Contrat(e)) => {
                assert_eq!(e.code.as_str(), codes::QUERY_PAGE_OUT_OF_RANGE)
            }
            autre => panic!("page invalide refusée avant le store : {autre:?}"),
        }
    }
}

#[test]
fn pagination_offset_et_curseur_se_traduisent() {
    assert_eq!(
        pagination(&Page::Offset { page: 3, limit: 10 }).unwrap(),
        (10, 20)
    );
    assert_eq!(
        pagination(&Page::Cursor {
            after: Some("7".into()),
            limit: 5
        })
        .unwrap(),
        (5, 7)
    );
    assert_eq!(
        pagination(&Page::Cursor {
            after: None,
            limit: 5
        })
        .unwrap(),
        (5, 0)
    );
}

#[test]
fn le_drapeau_de_montage_reste_desactive_par_defaut() {
    // Le montage n'est actif que si PO_THIS_MOUNT vaut explicitement 1/true/yes.
    assert!(!enabled_from(None));
    assert!(!enabled_from(Some("0")));
    assert!(!enabled_from(Some("")));
}

#[test]
fn un_projet_hors_session_est_refuse_comme_inexistant() {
    // La garde refuse avant toute lecture, sans révéler l'existence du projet.
    let autre = Uuid::new_v4();
    let session = [Uuid::new_v4()];
    let refus = autoriser(&session, autre).expect_err("projet hors session");
    assert_eq!(refus.code.as_str(), codes::ENTITY_NOT_FOUND);
    let ok = Uuid::new_v4();
    assert_eq!(autoriser(&[ok], ok).unwrap().id(), ok);
}
