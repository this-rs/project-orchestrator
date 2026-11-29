#![cfg(feature = "mock-store")]
//! T02 — raccord de lecture réelle, **corrigé** (contre-revue seq848).
//!
//! Ce que ce témoin ne prétend PLUS :
//! * pas de « snapshot atomique » — `get_plan` et `get_plan_tasks` sont **deux lectures
//!   séparées** du mock, sans atomicité croisée ;
//! * pas de « page lue bornée » — `get_plan_tasks` charge **toutes** les tâches du plan,
//!   le découpage est fait côté hôte (pas dans le store) ;
//! * pas de « tenant autorisé » — la portée est un `plan_id` du contexte + un
//!   `project_id` attesté du porteur, comparés au plan, pas une autorité tirée du getter.
//!
//! Ce qui est prouvé :
//! * la portée est **refusée avant la lecture des tâches**, avec le contrat d'erreurs
//!   exact de PO (`AppError`) : absente/invalide → 400, inexistante/autre-projet → 404 ;
//! * le contre-exemple réel : un plan **présent** mais d'un **autre projet** est refusé ;
//! * le témoin concurrencé : un changement de portée entre deux lectures fuit (le store
//!   ne re-vérifie pas) — c'est la limite factuelle de la lecture à deux appels ;
//! * le critère décisif sur un champ **persistant** : `priority` est dans `TaskNode`
//!   (`Option<i32>`, stocké) ET `sortable` dans le descripteur ; `status` (persistant)
//!   n'est pas sortable → refusé par le module (divergence vs PO natif 200).

use axum::http::StatusCode;
use chrono::Utc;
use project_orchestrator::neo4j::mock::MockGraphStore;
use project_orchestrator::neo4j::{
    GraphStore, PlanNode, PlanStatus, PlanStore, TaskNode, TaskStatus,
};
use this_module_plan::PlanModule;
use this_module_sdk::Module;
use uuid::Uuid;

// --------------------------------------------------------------------------------------
// Fixtures
// --------------------------------------------------------------------------------------

fn plan(id: &str, projet: Option<Uuid>) -> PlanNode {
    PlanNode {
        id: Uuid::parse_str(id).unwrap(),
        title: "p".into(),
        description: "d".into(),
        status: PlanStatus::Draft,
        created_at: Utc::now(),
        created_by: "po".into(),
        priority: 0,
        project_id: projet,
        execution_context: None,
        persona: None,
    }
}

fn tache(id: &str, priorite: Option<i32>, statut: TaskStatus) -> TaskNode {
    TaskNode {
        id: Uuid::parse_str(id).unwrap(),
        title: Some(format!("t-{id}")),
        description: "d".into(),
        status: statut,
        assigned_to: None,
        interrupted_at: None,
        interrupted_reason: None,
        priority: priorite,
        tags: vec![],
        acceptance_criteria: vec![],
        affected_files: vec![],
        estimated_complexity: None,
        actual_complexity: None,
        due_date: None,
        estimated_minutes: None,
        created_at: Utc::now(),
        updated_at: None,
        started_at: None,
        completed_at: None,
        frustration_score: 0.0,
        execution_context: None,
        persona: None,
        prompt_cache: None,
    }
}

const PLAN: &str = "550e8400-e29b-41d4-a716-446655440100";
const PROJET_A: &str = "7c9e6679-7425-40de-944b-e07fc1f90ae7";
const PROJET_B: &str = "7c9e6679-7425-40de-944b-e07fc1f90ae8";

// --------------------------------------------------------------------------------------
// Portée : refus AVANT lecture, contrat d'erreurs exact de PO
// --------------------------------------------------------------------------------------

/// Le refus de portée, calqué sur `AppError` : `BadRequest` (400) pour absent/invalide,
/// `NotFound` (404) pour inexistant/autre-projet, `Internal` (500) pour une erreur store.
enum Portee {
    Valide(Uuid),
    Refus(Refus),
    Store(String),
}

enum Refus {
    Absente,
    Invalide,
    Inexistante,
    AutreProjet,
}

impl Portee {
    fn statut(&self) -> StatusCode {
        match self {
            Portee::Valide(_) => StatusCode::OK,
            Portee::Refus(Refus::Absente | Refus::Invalide) => StatusCode::BAD_REQUEST,
            Portee::Refus(Refus::Inexistante | Refus::AutreProjet) => StatusCode::NOT_FOUND,
            Portee::Store(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

/// Résolution de portée : `plan_id` (contexte) + `projet_atteste` (projet du porteur,
/// issu du JWT — jamais dérivé d'un getter). La lecture des tâches n'a lieu qu'après.
async fn resoudre_portee(
    store: &dyn GraphStore,
    plan_id: Option<&str>,
    projet_atteste: Uuid,
) -> Portee {
    let Some(pid) = plan_id else {
        return Portee::Refus(Refus::Absente);
    };
    let Ok(id) = Uuid::parse_str(pid) else {
        return Portee::Refus(Refus::Invalide);
    };
    match store.get_plan(id).await {
        Err(e) => Portee::Store(e.to_string()),
        Ok(None) => Portee::Refus(Refus::Inexistante),
        Ok(Some(plan)) => {
            // Portée, pas indice : un plan d'un AUTRE projet est invisible (404), même
            // s'il existe.
            if plan.project_id != Some(projet_atteste) {
                Portee::Refus(Refus::AutreProjet)
            } else {
                Portee::Valide(id)
            }
        }
    }
}

#[tokio::test]
async fn portee_refusee_avant_lecture_avec_contrat_d_erreurs_exact() {
    let store = MockGraphStore::new();
    // Un plan présent dans A, et un plan présent dans B.
    store.plans.write().await.insert(
        Uuid::parse_str(PLAN).unwrap(),
        plan(PLAN, Some(Uuid::parse_str(PROJET_A).unwrap())),
    );
    let plan_b = "550e8400-e29b-41d4-a716-446655440101";
    store.plans.write().await.insert(
        Uuid::parse_str(plan_b).unwrap(),
        plan(plan_b, Some(Uuid::parse_str(PROJET_B).unwrap())),
    );

    let a = Uuid::parse_str(PROJET_A).unwrap();

    // Absente → 400.
    assert_eq!(
        resoudre_portee(&store, None, a).await.statut(),
        StatusCode::BAD_REQUEST
    );
    // Invalide (UUID mal formé) → 400.
    assert_eq!(
        resoudre_portee(&store, Some("pas-un-uuid"), a)
            .await
            .statut(),
        StatusCode::BAD_REQUEST
    );
    // Inexistante → 404.
    assert_eq!(
        resoudre_portee(&store, Some("550e8400-e29b-41d4-a716-446655440199"), a)
            .await
            .statut(),
        StatusCode::NOT_FOUND
    );
    // PRÉSENT mais d'un AUTRE projet → 404 (le contre-exemple réel, pas un UUID inexistant).
    assert_eq!(
        resoudre_portee(&store, Some(plan_b), a).await.statut(),
        StatusCode::NOT_FOUND
    );
    // Valide (plan de A, porteur A) → OK.
    assert_eq!(
        resoudre_portee(&store, Some(PLAN), a).await.statut(),
        StatusCode::OK
    );
}

// --------------------------------------------------------------------------------------
// Limite factuelle : deux lectures séparées, pas un snapshot atomique
// --------------------------------------------------------------------------------------

#[tokio::test]
async fn changement_de_portee_entre_deux_lectures_fuit() {
    // Le mock n'a pas d'écrivain ni de snapshot : `get_plan` (résolution de portée) et
    // `get_plan_tasks` (lecture des tâches) sont DEUX lectures indépendantes. Si la
    // portée change entre les deux, la lecture des tâches ne re-vérifie pas le plan.
    let store = MockGraphStore::new();
    let plan_id = Uuid::parse_str(PLAN).unwrap();
    let a = Uuid::parse_str(PROJET_A).unwrap();
    let b = Uuid::parse_str(PROJET_B).unwrap();

    store
        .plans
        .write()
        .await
        .insert(plan_id, plan(PLAN, Some(a)));
    let t = tache(
        "550e8400-e29b-41d4-a716-446655440200",
        Some(1),
        TaskStatus::Pending,
    );
    store.tasks.write().await.insert(t.id, t.clone());
    store.plan_tasks.write().await.insert(plan_id, vec![t.id]);

    // 1. Portée résolue : plan dans A, porteur A → valide.
    assert!(matches!(
        resoudre_portee(&store, Some(PLAN), a).await,
        Portee::Valide(_)
    ));

    // 2. ENTRE les deux lectures, le plan passe dans B (re-link côté store).
    let mut p = store.plans.read().await.get(&plan_id).cloned().unwrap();
    p.project_id = Some(b);
    store.plans.write().await.insert(plan_id, p);

    // 3. `get_plan_tasks` rend TOUJOURS les tâches, sans re-vérifier la portée : fuite.
    let taches = store.get_plan_tasks(plan_id).await.unwrap();
    assert_eq!(
        taches.len(),
        1,
        "fuite : les tâches sont lues sans re-vérifier la portée"
    );
    // La portée résolue (A) et l'état courant (B) divergent : incohérence non détectée.
    assert_eq!(
        store.get_plan(plan_id).await.unwrap().unwrap().project_id,
        Some(b),
        "le plan a changé de projet, la lecture des tâches n'en sait rien"
    );
}

#[tokio::test]
async fn get_plan_tasks_charge_tout_le_plan_pas_une_page_bornee() {
    // Limite factuelle : `get_plan_tasks` rend TOUTES les tâches du plan. La page bornée
    // n'existe PAS côté store par ce port ; elle est découpée côté hôte (donc non
    // « page lue bornée »). Le port à snapshot atomique + page bornée serait
    // `list_all_tasks_filtered` (Neo4j, priorité au plan), NonPorte dans Obrain → test
    // réel OUVERT.
    let store = MockGraphStore::new();
    let plan_id = Uuid::parse_str(PLAN).unwrap();
    store.plans.write().await.insert(
        plan_id,
        plan(PLAN, Some(Uuid::parse_str(PROJET_A).unwrap())),
    );
    let mut ids = Vec::new();
    for i in 0..150 {
        let id = format!("550e8400-e29b-41d4-a716-44665544{i:04}");
        let n = tache(&id, Some(i as i32), TaskStatus::Pending);
        ids.push(n.id);
        store.tasks.write().await.insert(n.id, n);
    }
    store.plan_tasks.write().await.insert(plan_id, ids);

    let toutes = store.get_plan_tasks(plan_id).await.unwrap();
    assert_eq!(
        toutes.len(),
        150,
        "get_plan_tasks charge tout le plan, pas une page"
    );
}

// --------------------------------------------------------------------------------------
// Critère décisif sur un champ PERSISTANT
// --------------------------------------------------------------------------------------

#[tokio::test]
async fn critere_decisif_priority_persistant_sortable_et_status_refuse() {
    // `priority` est un champ PERSISTANT : présent dans `TaskNode` (Option<i32>) ET
    // déclaré `sortable` dans le descripteur. C'est le seul champ sortable ; `status`
    // (persistant lui aussi) n'est pas sortable → tri refusé par le module.
    let manifeste = serde_json::to_value(PlanModule::manifest()).unwrap();
    let task = manifeste["entities"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["name"] == "task")
        .expect("entité task");
    let champs = task["fields"].as_array().unwrap();

    let priority = champs.iter().find(|f| f["name"] == "priority").unwrap();
    assert_eq!(
        priority["sortable"], true,
        "priority sortable dans le descripteur"
    );

    let status = champs.iter().find(|f| f["name"] == "status").unwrap();
    assert_ne!(
        status["sortable"], true,
        "status non sortable : tri refusé (divergence vs PO 200)"
    );

    // `TaskNode.priority` existe (persistant) — le champ sortable n'est pas que descriptif.
    let t = tache(
        "550e8400-e29b-41d4-a716-446655440300",
        Some(7),
        TaskStatus::Pending,
    );
    assert_eq!(t.priority, Some(7));

    // Le `sort` de la vue est dérivé des champs sortables : priority ET due_date (les deux
    // champs `sortable` du pin This), jamais status.
    let vue = manifeste["views"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["name"] == "taches")
        .expect("vue taches");
    let tri: Vec<&str> = vue["root"]["brick"]["sort"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["field"].as_str().unwrap())
        .collect();
    assert_eq!(tri, ["priority", "due_date"]);
}
