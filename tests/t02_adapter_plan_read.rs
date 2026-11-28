//! T02 — l'adaptateur `plan` côté types : lecture (get/list) et écriture (create/update/
//! delete), contre les DTO et traits PO réels, sur le SHA exact `this` `99e58ed4`.
//!
//! Ce fichier reprend la preuve du relais `t02-suite-lecture-plan-20261128` (base `main`
//! `aafd1d41c`, branche `trial/t02-read-adapter`) et traite **trois limites** de la
//! première version, plus le **contrat minimal des écritures** :
//!
//! 1. **`get` vérifie la portée projet** — un `project_id` est une *portée*, pas un
//!    indice (sémantique PO, `create_plan`/`list_project_plans`) : hors portée, le plan
//!    est invisible (`not found`), jamais fuité.
//! 2. **Une erreur de store n'est pas une réponse vide** — `populate` rend `Err` et
//!    l'hôte le traduit en 500, au lieu de rendre `rows = []` (qui se déguise en 404).
//! 3. **Tri total (départage stable) avant découpage de page** — `list` lit *toutes* les
//!    lignes, le module trie l'ensemble, puis l'hôte découpe `limit`/`offset`. Même au-delà
//!    de 100 lignes, aucune ligne n'est perdue par une pagination prématurée du store.
//!
//! Le contrat minimal des écritures (`upsert`/`delete`) est validé sans API de ligne
//! générique (décision PO `442f2f43` reste ouverte) : l'adaptateur appelle les méthodes
//! typées existantes `create_plan`/`update_plan`(+`update_plan_status`)/`delete_plan`,
//! et ne crée ni second store, ni endpoint, ni modification du manifeste T01.
//!
//! Chaque limite est démontrée par une fixture **rouge** (l'adaptateur naïf du commit
//! `2dad09cd`) puis **verte** (l'adaptateur corrigé), au même SHA.

use chrono::{Duration, Utc};
use project_orchestrator::neo4j::mock::MockGraphStore;
use project_orchestrator::neo4j::{GraphStore, PlanNode, PlanStatus};
use project_orchestrator::plan::UpdatePlanRequest;
use this_module_plan::PlanModule;
use this_module_sdk::{Effect, Module, Op, Request, Response, Value, json};
use uuid::Uuid;

// --------------------------------------------------------------------------------------
// Le pont de types : `PlanNode` (DTO PO) ↔ `Value` (forme du module)
// --------------------------------------------------------------------------------------

/// `PlanNode` → ligne du module. La sérialisation de serde EST le pont : les noms de
/// champs de `PlanNode` sont ceux de l'entité `plan` du descripteur.
fn plan_en_ligne(node: &PlanNode) -> Value {
    this_module_sdk::json!(node)
}

/// Le pont inverse (écriture) : `status` string → `PlanStatus` (vocabulaire du module).
fn statut_de(s: &str) -> PlanStatus {
    match s {
        "approved" => PlanStatus::Approved,
        "in_progress" => PlanStatus::InProgress,
        "completed" => PlanStatus::Completed,
        "cancelled" => PlanStatus::Cancelled,
        _ => PlanStatus::Draft,
    }
}

/// Le pont inverse (écriture) : corps de `create` → `PlanNode` réel.
fn plan_de(body: &Value) -> PlanNode {
    PlanNode {
        id: Uuid::new_v4(),
        title: body["title"].as_str().unwrap_or_default().to_owned(),
        description: body["description"].as_str().unwrap_or_default().to_owned(),
        status: statut_de(body["status"].as_str().unwrap_or("draft")),
        created_at: Utc::now(),
        created_by: body["created_by"].as_str().unwrap_or("po").to_owned(),
        priority: body["priority"].as_i64().unwrap_or(0) as i32,
        project_id: body["project_id"]
            .as_str()
            .and_then(|s| Uuid::parse_str(s).ok()),
        execution_context: None,
        persona: None,
    }
}

// --------------------------------------------------------------------------------------
// L'adaptateur corrigé
// --------------------------------------------------------------------------------------

struct PlanAdapter<'a> {
    store: &'a dyn GraphStore,
}

impl PlanAdapter<'_> {
    /// Read path. Peuple `rows` pour `get`/`update`/`list` de l'entité `plan`.
    /// **Propagate** les erreurs de store : un `Err` ici est un 500 à l'hôte, jamais un
    /// `rows = []` (qui serait un faux 404).
    async fn read(&self, mut req: Request) -> Result<Request, String> {
        if req.entity.as_deref() != Some("plan") {
            return Ok(req);
        }
        let portee = req
            .ctx
            .config
            .get("project_id")
            .and_then(Value::as_str)
            .and_then(|s| Uuid::parse_str(s).ok());

        match req.op {
            Op::Get | Op::Update => {
                let id = req
                    .input
                    .get("id")
                    .and_then(Value::as_str)
                    .and_then(|s| Uuid::parse_str(s).ok());
                if let Some(id) = id {
                    match self.store.get_plan(id).await {
                        Ok(Some(node)) => {
                            // Portée projet : hors portée → invisible (sémantique PO).
                            let hors_portee = portee.is_some_and(|p| node.project_id != Some(p));
                            req.rows = if hors_portee { vec![] } else { vec![plan_en_ligne(&node)] };
                        }
                        Ok(None) => req.rows = vec![],
                        Err(e) => return Err(format!("get_plan: {e}")),
                    }
                }
            }
            Op::List => {
                if let Some(project_id) = portee {
                    // Tri total AVANT découpage : on lit tout, le module trie, l'hôte
                    // découpe ensuite (voir `paginer`). `usize::MAX` = pas de troncature.
                    let (nodes, _total) = self
                        .store
                        .list_plans_for_project(project_id, None, usize::MAX, 0)
                        .await
                        .map_err(|e| format!("list_plans_for_project: {e}"))?;
                    req.rows = nodes.iter().map(plan_en_ligne).collect();
                }
            }
            _ => {}
        }
        Ok(req)
    }

    /// Write path. Applique les effets du module aux méthodes typées PO. Un effet `Put`
    /// sans `id` est un `create`, avec `id` un `update` ; `Delete` est un `delete_plan`.
    async fn write(&self, resp: &Response) -> Result<(), String> {
        let Response::Ok { effects, .. } = resp else {
            return Ok(());
        };
        for e in effects {
            match e {
                Effect::Put { entity, body } if entity == "plan" => self.upsert(body).await?,
                Effect::Delete { entity, id } if entity == "plan" => self.delete(id).await?,
                _ => {}
            }
        }
        Ok(())
    }

    async fn upsert(&self, body: &Value) -> Result<(), String> {
        match body.get("id").and_then(Value::as_str) {
            Some(id_str) => {
                let id = Uuid::parse_str(id_str).map_err(|e| format!("id invalide: {e}"))?;
                let maj = UpdatePlanRequest {
                    title: body.get("title").and_then(Value::as_str).map(str::to_owned),
                    description: body
                        .get("description")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    priority: body.get("priority").and_then(Value::as_i64).map(|p| p as i32),
                };
                // Le statut n'entre pas dans `UpdatePlanRequest` : c'est une méthode à part.
                self.store
                    .update_plan(id, &maj)
                    .await
                    .map_err(|e| format!("update_plan: {e}"))?;
                if let Some(status) = body.get("status").and_then(Value::as_str) {
                    self.store
                        .update_plan_status(id, statut_de(status))
                        .await
                        .map_err(|e| format!("update_plan_status: {e}"))?;
                }
            }
            None => {
                self.store
                    .create_plan(&plan_de(body))
                    .await
                    .map_err(|e| format!("create_plan: {e}"))?;
            }
        }
        Ok(())
    }

    async fn delete(&self, id: &str) -> Result<(), String> {
        let id = Uuid::parse_str(id).map_err(|e| format!("id invalide: {e}"))?;
        self.store
            .delete_plan(id)
            .await
            .map_err(|e| format!("delete_plan: {e}"))
    }
}

// --------------------------------------------------------------------------------------
// L'adaptateur NAÏF du commit 2dad09cd, reproduit pour démontrer les cas rouges
// --------------------------------------------------------------------------------------

async fn populate_naif(store: &dyn GraphStore, mut req: Request) -> Request {
    if req.entity.as_deref() != Some("plan") {
        return req;
    }
    match req.op {
        Op::Get => {
            let id = req
                .input
                .get("id")
                .and_then(Value::as_str)
                .and_then(|s| Uuid::parse_str(s).ok());
            if let Some(id) = id {
                if let Ok(Some(node)) = store.get_plan(id).await {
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
                let (nodes, _) = store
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

// --------------------------------------------------------------------------------------
// Pagination de l'hôte : appliquée APRÈS le tri total du module
// --------------------------------------------------------------------------------------

fn paginer(mut output: Value, limite: usize, decalage: usize) -> Value {
    let lignes = output["items"].as_array().cloned().unwrap_or_default();
    let total = lignes.len();
    let page: Vec<Value> = lignes.into_iter().skip(decalage).take(limite).collect();
    output["items"] = Value::Array(page);
    output["total"] = json!(total);
    output
}

fn page_req(project: &Uuid, limite: usize, decalage: usize) -> Request {
    serde_json::from_value(json!({
        "op": "list", "entity": "plan",
        "ctx": {"config": {"project_id": project.to_string(), "limit": limite, "offset": decalage}}
    }))
    .unwrap()
}

// --------------------------------------------------------------------------------------
// Fixtures
// --------------------------------------------------------------------------------------

fn plan(id: &str, titre: &str, priorite: i32, statut: PlanStatus) -> PlanNode {
    plan_age(id, titre, priorite, statut, 0)
}

/// `age_secs` = ancienneté en secondes (0 = le plus récent). Plus grand = plus vieux.
fn plan_age(id: &str, titre: &str, priorite: i32, statut: PlanStatus, age_secs: i64) -> PlanNode {
    PlanNode {
        id: Uuid::parse_str(id).expect("uuid"),
        title: titre.to_owned(),
        description: format!("{titre} — description"),
        status: statut,
        created_at: Utc::now() - Duration::seconds(age_secs),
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

fn items(resp: &Response) -> Vec<Value> {
    match resp {
        Response::Ok { output, .. } => output["items"].as_array().unwrap().clone(),
        Response::Err(e) => panic!("liste attendue : {e:?}"),
    }
}

fn effets(resp: &Response) -> Vec<&Effect> {
    match resp {
        Response::Ok { effects, .. } => effects.iter().collect(),
        Response::Err(_) => vec![],
    }
}

// --------------------------------------------------------------------------------------
// Preuves de lecture (reprises du relais précédent, adaptateur corrigé)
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

    let adaptateur = PlanAdapter { store: &store };
    let popule = adaptateur
        .read(req(json!({"op": "get", "entity": "plan", "input": {"id": id}})))
        .await
        .expect("lecture sans erreur");

    match PlanModule::handle(popule) {
        Response::Ok { output, .. } => {
            assert_eq!(output["id"], id);
            assert_eq!(output["title"], "Parité");
            assert_eq!(output["priority"], 95);
            assert_eq!(output["status"], "draft");
        }
        Response::Err(e) => panic!("get attendu : {e:?}"),
    }
}

#[tokio::test]
async fn list_plans_trie_par_priorite_avec_contexte_projet() {
    let store = MockGraphStore::new();
    let project = Uuid::parse_str("7c9e6679-7425-40de-944b-e07fc1f90ae7").unwrap();
    for (id, titre, prio) in [
        ("550e8400-e29b-41d4-a716-446655440001", "un", 5),
        ("550e8400-e29b-41d4-a716-446655440002", "deux", 1),
        ("550e8400-e29b-41d4-a716-446655440003", "trois", 3),
    ] {
        store.plans.write().await.insert(
            Uuid::parse_str(id).unwrap(),
            plan(id, titre, prio, PlanStatus::InProgress),
        );
    }
    store.project_plans.write().await.insert(
        project,
        vec![
            Uuid::parse_str("550e8400-e29b-41d4-a716-446655440001").unwrap(),
            Uuid::parse_str("550e8400-e29b-41d4-a716-446655440002").unwrap(),
            Uuid::parse_str("550e8400-e29b-41d4-a716-446655440003").unwrap(),
        ],
    );

    let adaptateur = PlanAdapter { store: &store };
    let popule = adaptateur
        .read(page_req(&project, 100, 0))
        .await
        .expect("lecture sans erreur");
    let lignes = items(&PlanModule::handle(popule));
    let titres: Vec<&str> = lignes.iter().map(|l| l["title"].as_str().unwrap()).collect();
    assert_eq!(titres, ["deux", "trois", "un"], "trié par priorité croissante");
}

#[tokio::test]
async fn le_pont_de_types_est_la_serialisation_de_plan_node() {
    let node = plan("550e8400-e29b-41d4-a716-446655440004", "Migration", 42, PlanStatus::Approved);
    let ligne = plan_en_ligne(&node);
    assert_eq!(ligne["title"], "Migration");
    assert_eq!(ligne["priority"], 42);
    assert_eq!(ligne["status"], "approved");
    assert_eq!(PlanStatus::Draft.to_string(), "draft");
    assert_eq!(PlanStatus::InProgress.to_string(), "in_progress");
    assert_eq!(PlanStatus::Completed.to_string(), "completed");

    let manifeste = serde_json::to_value(PlanModule::manifest()).unwrap();
    let champs = manifeste["entities"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["name"] == "plan")
        .unwrap()["fields"]
        .as_array()
        .unwrap();
    let priority = champs.iter().find(|f| f["name"] == "priority").unwrap();
    assert_eq!(priority["sortable"], true);
}

// --------------------------------------------------------------------------------------
// Limite 1 — `get` vérifie la portée projet
// --------------------------------------------------------------------------------------

#[tokio::test]
async fn get_verifie_la_portee_projet() {
    let store = MockGraphStore::new();
    let projet_a = Uuid::parse_str("7c9e6679-7425-40de-944b-e07fc1f90ae1").unwrap();
    let projet_b = Uuid::parse_str("7c9e6679-7425-40de-944b-e07fc1f90ae2").unwrap();
    let id = "550e8400-e29b-41d4-a716-446655440010";
    let mut n = plan(id, "Secret", 7, PlanStatus::Draft);
    n.project_id = Some(projet_a);
    store.plans.write().await.insert(Uuid::parse_str(id).unwrap(), n);

    // ROUGE — l'adaptateur naïf rend la ligne même pour un autre projet (fuite) :
    let naif = populate_naif(
        &store,
        req(json!({
            "op": "get", "entity": "plan", "input": {"id": id},
            "ctx": {"config": {"project_id": projet_b.to_string()}}
        })),
    )
    .await;
    assert_eq!(naif.rows.len(), 1, "le naïf fuit le plan hors portée");

    // VERT — l'adaptateur corrigé rend le plan invisible hors portée :
    let adaptateur = PlanAdapter { store: &store };
    let hors_portee = adaptateur
        .read(req(json!({
            "op": "get", "entity": "plan", "input": {"id": id},
            "ctx": {"config": {"project_id": projet_b.to_string()}}
        })))
        .await
        .expect("lecture");
    assert!(hors_portee.rows.is_empty(), "hors portée = invisible (not found)");

    // … et le rend dans sa portée :
    let dans_la_portee = adaptateur
        .read(req(json!({
            "op": "get", "entity": "plan", "input": {"id": id},
            "ctx": {"config": {"project_id": projet_a.to_string()}}
        })))
        .await
        .expect("lecture");
    assert_eq!(dans_la_portee.rows.len(), 1);
}

// --------------------------------------------------------------------------------------
// Limite 2 — une erreur de store ne devient pas une réponse vide
// --------------------------------------------------------------------------------------

#[tokio::test]
async fn une_erreur_de_store_ne_devient_pas_une_reponse_vide() {
    let store = MockGraphStore::new();
    let id = "550e8400-e29b-41d4-a716-446655440020";
    store.plans.write().await.insert(
        Uuid::parse_str(id).unwrap(),
        plan(id, "Qui tombe", 1, PlanStatus::Draft),
    );
    store.fail_get_plan.lock().unwrap().insert(Uuid::parse_str(id).unwrap());

    // ROUGE — le naïf avale l'erreur et rend une liste vide (faux 404) :
    let naif = populate_naif(&store, req(json!({"op": "get", "entity": "plan", "input": {"id": id}}))).await;
    assert!(naif.rows.is_empty(), "le naïf déguise l'erreur en « introuvable »");

    // VERT — l'adaptateur corrigé propage l'erreur (l'hôte en fera un 500) :
    let adaptateur = PlanAdapter { store: &store };
    let resultat = adaptateur
        .read(req(json!({"op": "get", "entity": "plan", "input": {"id": id}})))
        .await;
    assert!(resultat.is_err(), "une erreur de store doit remonter, pas se taire");
}

// --------------------------------------------------------------------------------------
// Limite 3 — tri total (départage stable) avant découpage de page
// --------------------------------------------------------------------------------------

#[tokio::test]
async fn tri_total_avant_decoupage_plus_de_100_lignes() {
    let store = MockGraphStore::new();
    let project = Uuid::parse_str("7c9e6679-7425-40de-944b-e07fc1f90ae3").unwrap();

    // 150 plans, priorités 0..149, l'âge croît avec la priorité : le plan le plus
    // prioritaire (149) est le PLUS VIEUX, donc dernier dans l'ordre `created_at DESC`
    // du store — exactement la ligne qu'une pagination prématurée (limit=100) tronquerait.
    let mut ids = Vec::new();
    for i in 0..150 {
        let id = format!("550e8400-e29b-41d4-a716-44665544{i:04}");
        let uuid = Uuid::parse_str(&id).unwrap();
        store.plans.write().await.insert(
            uuid,
            plan_age(&id, &format!("plan-{i}"), i as i32, PlanStatus::InProgress, i as i64),
        );
        ids.push(uuid);
    }
    store.project_plans.write().await.insert(project, ids);

    // ROUGE — le naïf demande 100 au store : le plan de priorité 149 est absent.
    let naif = populate_naif(&store, page_req(&project, 100, 0)).await;
    let rendus = PlanModule::handle(naif);
    let lignes_naif = items(&rendus);
    assert_eq!(lignes_naif.len(), 100, "le naïf ne voit que la première page du store");
    let max_naif = lignes_naif
        .iter()
        .map(|l| l["priority"].as_i64().unwrap())
        .max()
        .unwrap();
    assert!(max_naif < 149i64, "le naïf a perdu le plan le plus prioritaire");

    // VERT — l'adaptateur lit tout, le module trie l'ENSEMBLE (150), puis l'hôte découpe.
    let adaptateur = PlanAdapter { store: &store };
    let popule = adaptateur.read(page_req(&project, 100, 0)).await.expect("lecture");
    let output_complet = match PlanModule::handle(popule) {
        Response::Ok { output, .. } => output,
        Response::Err(e) => panic!("liste attendue : {e:?}"),
    };

    let toutes = output_complet["items"].as_array().unwrap();
    assert_eq!(toutes.len(), 150, "tri total : le module a vu les 150 lignes avant découpage");
    let max_total = toutes
        .iter()
        .map(|l| l["priority"].as_i64().unwrap())
        .max()
        .unwrap();
    assert_eq!(max_total, 149i64, "la ligne la plus prioritaire est dans l'ensemble trié");

    // Pagination APRÈS tri : la page 2 (offset 100) expose le plan de priorité 149,
    // perdu par la version naïve. (Le module trie ASC : le plus prioritaire est en
    // queue d'ensemble — divergence de direction à arbitrer avec PO qui trie DESC.)
    let page1 = paginer(output_complet.clone(), 100, 0);
    assert_eq!(page1["total"], 150, "le total est celui de l'ensemble, pas de la page");
    assert_eq!(page1["items"].as_array().unwrap().len(), 100);
    let page2 = paginer(output_complet, 100, 100);
    let p2 = page2["items"].as_array().unwrap();
    assert_eq!(p2.len(), 50);
    assert!(
        p2.iter().any(|l| l["priority"] == 149),
        "la page 2 expose le plan le plus prioritaire (non perdu)"
    );
}

#[tokio::test]
async fn departage_stable_entre_priorites_egales() {
    let store = MockGraphStore::new();
    let project = Uuid::parse_str("7c9e6679-7425-40de-944b-e07fc1f90ae4").unwrap();
    // Deux priorités égales (5) : le plus récent doit rester devant le plus vieux
    // (le store rend `created_at DESC`, le tri stable du module le préserve).
    let recent = plan_age("550e8400-e29b-41d4-a716-446655440030", "recent", 5, PlanStatus::Draft, 10);
    let ancien = plan_age("550e8400-e29b-41d4-a716-446655440031", "ancien", 5, PlanStatus::Draft, 60);
    let recent_id = recent.id;
    let ancien_id = ancien.id;
    store.plans.write().await.insert(recent_id, recent);
    store.plans.write().await.insert(ancien_id, ancien);
    store.project_plans.write().await.insert(project, vec![recent_id, ancien_id]);

    let adaptateur = PlanAdapter { store: &store };
    let popule = adaptateur.read(page_req(&project, 100, 0)).await.expect("lecture");
    let lignes = items(&PlanModule::handle(popule));
    let titres: Vec<&str> = lignes.iter().map(|l| l["title"].as_str().unwrap()).collect();
    // Priorité égale → l'ordre d'entrée (created_at DESC) est conservé : récent d'abord.
    assert_eq!(titres, ["recent", "ancien"], "départage stable par l'ordre du store");
}

// --------------------------------------------------------------------------------------
// Contrat minimal des écritures (upsert / delete), sans API générique
// --------------------------------------------------------------------------------------

#[tokio::test]
async fn create_emmet_un_seul_effet_et_ecrit_une_fois() {
    let store = MockGraphStore::new();
    let adaptateur = PlanAdapter { store: &store };

    let resp = PlanModule::handle(req(json!({
        "op": "create", "entity": "plan",
        "input": {"title": "Nouveau", "description": "d", "priority": 9, "status": "approved"}
    })));

    let e = effets(&resp);
    assert_eq!(e.len(), 1, "exactement un effet (propriétaire unique)");
    assert!(matches!(e[0], Effect::Put { entity, .. } if entity == "plan"));

    adaptateur.write(&resp).await.expect("écriture sans erreur");
    assert_eq!(store.plans.read().await.len(), 1, "une seule ligne écrite");

    let ecrit = store.plans.read().await.values().next().unwrap().clone();
    assert_eq!(ecrit.title, "Nouveau");
    assert_eq!(ecrit.priority, 9);
    assert_eq!(ecrit.status, PlanStatus::Approved);
}

#[tokio::test]
async fn update_priorite_fusionne_et_ecrit_une_fois() {
    let store = MockGraphStore::new();
    let id = "550e8400-e29b-41d4-a716-446655440040";
    store.plans.write().await.insert(
        Uuid::parse_str(id).unwrap(),
        plan(id, "Titre", 1, PlanStatus::Draft),
    );
    let adaptateur = PlanAdapter { store: &store };

    // Le read fournit la ligne existante ; le module fusionne et émet un Put unique.
    let popule = adaptateur
        .read(req(json!({"op": "update", "entity": "plan", "input": {"id": id, "priority": 42}})))
        .await
        .expect("lecture");
    let resp = PlanModule::handle(popule);
    let e = effets(&resp);
    assert_eq!(e.len(), 1);
    assert!(matches!(e[0], Effect::Put { entity, .. } if entity == "plan"));

    adaptateur.write(&resp).await.expect("écriture sans erreur");
    let p = store.plans.read().await.get(&Uuid::parse_str(id).unwrap()).cloned().unwrap();
    assert_eq!(p.priority, 42, "priorité mise à jour");
    assert_eq!(p.title, "Titre", "le titre n'a pas bougé (fusion, pas remplacement)");
}

#[tokio::test]
async fn delete_emmet_un_seul_effet_et_supprime() {
    let store = MockGraphStore::new();
    let id = "550e8400-e29b-41d4-a716-446655440050";
    store.plans.write().await.insert(
        Uuid::parse_str(id).unwrap(),
        plan(id, "À supprimer", 1, PlanStatus::Draft),
    );
    let adaptateur = PlanAdapter { store: &store };

    let resp = PlanModule::handle(req(json!({"op": "delete", "entity": "plan", "input": {"id": id}})));
    let e = effets(&resp);
    assert_eq!(e.len(), 1);
    assert!(matches!(e[0], Effect::Delete { entity, .. } if entity == "plan"));

    adaptateur.write(&resp).await.expect("écriture sans erreur");
    assert!(store.plans.read().await.is_empty(), "la ligne a disparu");
}

#[tokio::test]
async fn mise_a_jour_inexistante_rend_introuvable_sans_ecrire() {
    let store = MockGraphStore::new();
    let adaptateur = PlanAdapter { store: &store };
    let id = "550e8400-e29b-41d4-a716-446655440060";

    // Le read ne trouve pas la ligne → le module rend « introuvable », aucun effet,
    // aucune écriture. C'est le conflit (update d'un absent) rendu par le module,
    // pas par un second store.
    let popule = adaptateur
        .read(req(json!({"op": "update", "entity": "plan", "input": {"id": id, "priority": 1}})))
        .await
        .expect("lecture");
    let resp = PlanModule::handle(popule);
    assert!(matches!(resp, Response::Err(_)), "update d'un absent = introuvable");
    assert!(effets(&resp).is_empty());
    adaptateur.write(&resp).await.expect("aucun effet à appliquer");
    assert!(store.plans.read().await.is_empty(), "rien n'a été écrit");
}
