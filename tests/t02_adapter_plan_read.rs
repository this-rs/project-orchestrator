//! T02 — l'adaptateur de lecture d'un **seul Plan réel**, côté types.
//!
//! C'est la première moitié du pont `Request/Effect` → `GraphStore`, réduite au plus
//! petit cas qui produit une preuve PO réelle : lire un `PlanNode` (le DTO de PO) à
//! travers le trait `PlanStore` existant, le convertir en ligne `Value` (la forme du
//! module `this-module-plan`), et le rendre à `PlanModule::handle`. Aucune écriture,
//! aucun second store, aucune API de ligne générique.
//!
//! Ce que ce témoin prouve, précisément :
//! 1. `get_plan` → le module rend la ligne intacte (`title`, `priority`, `status`…).
//! 2. `list_plans_for_project` avec un **contexte projet** porté par `Request.ctx.config`
//!    → le module trie par le champ `sortable` déclaré (`priority`), sans qu'aucune
//!    valeur soit écrite en dur dans l'adaptateur.
//! 3. Le pont de types est un simple `serde_json::to_value(&PlanNode)` : les noms de
//!    champs de `PlanNode` sont ceux de l'entité `plan` du descripteur, et `PlanStatus`
//!    sérialise exactement dans le vocabulaire du module (`draft`/`in_progress`/…).
//!
//! Ce fichier vit dans un **worktree d'essai** (base `main` `aafd1d41c`), pas dans la
//! branche de consolidation : il ne modifie ni `pins.toml`, ni les fichiers Cargo/routes
//! de T01. Les deux dépendances de test pointent le SHA exact `99e58ed4`.

use chrono::Utc;
use project_orchestrator::neo4j::mock::MockGraphStore;
use project_orchestrator::neo4j::{GraphStore, PlanNode, PlanStatus, PlanStore};
use this_module_plan::PlanModule;
use this_module_sdk::{Module, Op, Request, Value, json};
use uuid::Uuid;

// --------------------------------------------------------------------------------------
// Le pont : `PlanNode` (DTO PO) → ligne `Value` (forme du module)
// --------------------------------------------------------------------------------------

/// La seule conversion de l'adaptateur de lecture. Le DTO de PO sérialise déjà dans les
/// noms de champs que l'entité `plan` déclare (`title`, `description`, `status`,
/// `priority`, `project_id`, `created_by`) — le module ignore les champs en plus
/// (`created_at`, `execution_context`, `persona`).
fn plan_en_ligne(node: &PlanNode) -> Value {
    // `json!` sérialise tout `Serialize` en `Value` : c'est tout le pont de types.
    this_module_sdk::json!(node)
}

/// L'adaptateur de lecture du domaine `plan`. Il ne connaît qu'UNE entité, mais
/// n'apprend aucun nom de champ : la sérialisation est le pont.
struct LecturePlan<'a> {
    store: &'a dyn GraphStore,
}

impl LecturePlan<'_> {
    /// Read path : peuple `Request.rows` pour `get` et `list`, rien pour le reste.
    /// Le contexte projet voyage dans `ctx.config.project_id` — la portée est une donnée
    /// de la requête, pas un paramètre de l'adaptateur.
    async fn populate(&self, mut req: Request) -> Request {
        if req.entity.as_deref() != Some("plan") {
            return req;
        }
        match req.op {
            Op::Get => {
                let id = req.input.get("id").and_then(Value::as_str);
                if let Some(id) = id.and_then(|s| Uuid::parse_str(s).ok()) {
                    if let Ok(Some(node)) = self.store.get_plan(id).await {
                        req.rows = vec![plan_en_ligne(&node)];
                    }
                }
            }
            Op::List => {
                let project_id = req
                    .ctx
                    .config
                    .get("project_id")
                    .and_then(Value::as_str)
                    .and_then(|s| Uuid::parse_str(s).ok());
                if let Some(project_id) = project_id {
                    let (nodes, _total) = self
                        .store
                        .list_plans_for_project(project_id, None, 100, 0)
                        .await
                        .unwrap_or_default();
                    req.rows = nodes.iter().map(plan_en_ligne).collect();
                }
            }
            _ => {}
        }
        req
    }
}

// --------------------------------------------------------------------------------------
// Fixtures — les DTO réels de PO, rien de réinventé
// --------------------------------------------------------------------------------------

fn plan(id: &str, titre: &str, priorite: i32, statut: PlanStatus) -> PlanNode {
    PlanNode {
        id: Uuid::parse_str(id).expect("uuid"),
        title: titre.to_owned(),
        description: format!("{titre} — description"),
        status: statut,
        created_at: Utc::now(),
        created_by: "po".to_owned(),
        priority: priorite,
        project_id: None,
        execution_context: None,
        persona: None,
    }
}

fn req(v: Value) -> Request {
    serde_json::from_value(v).expect("requête valide")
}

fn items(resp: this_module_sdk::Response) -> Vec<Value> {
    match resp {
        this_module_sdk::Response::Ok { output, .. } => output["items"]
            .as_array()
            .unwrap()
            .clone(),
        this_module_sdk::Response::Err(e) => panic!("liste attendue : {e:?}"),
    }
}

// --------------------------------------------------------------------------------------
// Les trois preuves
// --------------------------------------------------------------------------------------

#[tokio::test]
async fn get_plan_rend_la_ligne_intacte() {
    let store = MockGraphStore::new();
    let id = "550e8400-e29b-41d4-a716-446655440000";
    store
        .plans
        .write()
        .await
        .insert(Uuid::parse_str(id).unwrap(), plan(id, "Parité", 95, PlanStatus::Draft));

    let adaptateur = LecturePlan { store: &store };
    let popule = adaptateur
        .populate(req(json!({"op": "get", "entity": "plan", "input": {"id": id}})))
        .await;

    let resp = PlanModule::handle(popule);
    match resp {
        this_module_sdk::Response::Ok { output, .. } => {
            assert_eq!(output["id"], id);
            assert_eq!(output["title"], "Parité");
            assert_eq!(output["priority"], 95);
            assert_eq!(output["status"], "draft");
            assert_eq!(output["created_by"], "po");
        }
        this_module_sdk::Response::Err(e) => panic!("get attendu : {e:?}"),
    }
}

#[tokio::test]
async fn list_plans_trie_par_priorite_avec_contexte_projet() {
    let store = MockGraphStore::new();
    let project = Uuid::parse_str("7c9e6679-7425-40de-944b-e07fc1f90ae7").unwrap();
    let a = "550e8400-e29b-41d4-a716-446655440001";
    let b = "550e8400-e29b-41d4-a716-446655440002";
    let c = "550e8400-e29b-41d4-a716-446655440003";

    // Trois plans du même projet, priorités désordonnées.
    for (id, titre, prio) in [
        (a, "un", 5),
        (b, "deux", 1),
        (c, "trois", 3),
    ] {
        store.plans.write().await.insert(
            Uuid::parse_str(id).unwrap(),
            plan(id, titre, prio, PlanStatus::InProgress),
        );
    }
    store.project_plans.write().await.insert(
        project,
        vec![
            Uuid::parse_str(a).unwrap(),
            Uuid::parse_str(b).unwrap(),
            Uuid::parse_str(c).unwrap(),
        ],
    );

    let adaptateur = LecturePlan { store: &store };
    let popule = adaptateur
        .populate(req(json!({
            "op": "list", "entity": "plan",
            "ctx": {"config": {"project_id": project.to_string()}}
        })))
        .await;

    let lignes = items(PlanModule::handle(popule));
    let titres: Vec<&str> = lignes
        .iter()
        .map(|l| l["title"].as_str().unwrap())
        .collect();
    // `priority` est le seul champ `sortable` de l'entité `plan` : le module trie
    // croissant, l'adaptateur n'a trié par rien.
    assert_eq!(titres, ["deux", "trois", "un"]);
    assert_eq!(lignes[0]["priority"], 1);
    assert_eq!(lignes[2]["priority"], 5);
}

#[tokio::test]
async fn le_pont_de_types_est_la_serialisation_de_plan_node() {
    let id = "550e8400-e29b-41d4-a716-446655440004";
    let node = plan(id, "Migration", 42, PlanStatus::Approved);
    let ligne = plan_en_ligne(&node);

    // Les champs que l'entité `plan` du module déclare sont présents, avec les bons types.
    assert_eq!(ligne["title"], "Migration");
    assert_eq!(ligne["description"], "Migration — description");
    assert_eq!(ligne["priority"], 42);
    assert_eq!(ligne["status"], "approved"); // PlanStatus sérialise en snake_case
    assert_eq!(ligne["created_by"], "po");

    // Le vocabulaire de statut est aligné des deux côtés : la chaîne `Display` de
    // PlanStatus est exactement ce que le module attend comme valeur de départ/défaut.
    assert_eq!(PlanStatus::Draft.to_string(), "draft");
    assert_eq!(PlanStatus::InProgress.to_string(), "in_progress");
    assert_eq!(PlanStatus::Completed.to_string(), "completed");

    // Et le manifeste relu par le vrai descripteur confirme `priority` triable sur `plan`.
    let manifeste = serde_json::to_value(PlanModule::manifest()).unwrap();
    let champs = manifeste["entities"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["name"] == "plan")
        .unwrap()["fields"]
        .as_array()
        .unwrap();
    let priority = champs
        .iter()
        .find(|f| f["name"] == "priority")
        .expect("champ priority");
    assert_eq!(priority["sortable"], true);
}
