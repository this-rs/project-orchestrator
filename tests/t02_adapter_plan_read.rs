#![cfg(feature = "mock-store")]
//! T02 — l'adaptateur `plan`, tranche **lecture + mises à jour à un seul effet**,
//! sur la consolidation attestée `602f66adf`, au SHA `this` exact `99e58ed4`.
//!
//! Ce témoin applique les **règles du raccord** (relais 20261129) :
//!
//! * **Ordre du store, pas du module.** Les deux stores réels trient
//!   `priority DESC, created_at DESC, id DESC` (`src/neo4j/plan.rs:684`,
//!   `src/obrain/plan.rs:82,497`). L'adaptateur rend la **page déjà triée** par le
//!   store, sans re-trier : aucun double tri module+hôte. L'ordre ascendant n'est
//!   appliqué **que s'il est demandé** (`Ordre::Asc`), et il est hors de cette tranche
//!   (il exigerait le chargement complet — interdit ici).
//! * **Page bornée.** `limit`/`offset` sont passés au store (`SKIP/LIMIT` Neo4j) :
//!   pas de `usize::MAX` (qui devient `-1` en `i64`), pas de chargement du projet
//!   entier. Le `total` est le compte complet, la page fait au plus `limit` lignes.
//! * **Égalité complète incluant l'id.** La page rendue est, ligne à ligne, celle du
//!   store (`json!(PlanNode)`, `id` compris), sans perte ni réordonnancement.
//! * **Mises à jour à un seul effet.** `update` n'appelle que `update_plan`
//!   (title/description/priority) — **le statut n'est pas modifié** dans cette tranche,
//!   ce qui évite le second appel `update_plan_status` et sa fenêtre d'effet partiel.
//! * La portée projet sur `get` et la propagation d'erreur sont conservées du relais
//!   précédent (`t02-portee-pagination-ecritures-20261129`).
//!
//! Aucune route n'est branchée, aucun second store ni API de ligne générique, manifeste
//! T01 et `pins.toml` intacts.

use chrono::{Duration, Utc};
use project_orchestrator::neo4j::mock::MockGraphStore;
use project_orchestrator::neo4j::{GraphStore, PlanNode, PlanStatus, PlanStore};
use project_orchestrator::plan::UpdatePlanRequest;
use this_module_plan::PlanModule;
use this_module_sdk::{json, Effect, Module, Op, Request, Response, Value};
use uuid::Uuid;

// --------------------------------------------------------------------------------------
// Ponts de types (identiques au relais précédent)
// --------------------------------------------------------------------------------------

fn plan_en_ligne(node: &PlanNode) -> Value {
    this_module_sdk::json!(node)
}

fn statut_de(s: &str) -> PlanStatus {
    match s {
        "approved" => PlanStatus::Approved,
        "in_progress" => PlanStatus::InProgress,
        "completed" => PlanStatus::Completed,
        "cancelled" => PlanStatus::Cancelled,
        _ => PlanStatus::Draft,
    }
}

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
// L'ordre demandé. Le défaut est celui du store (DESC). L'ascendant n'est appliqué que
// s'il est explicitement demandé, et il est hors tranche.
// --------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ordre {
    Desc,
    Asc,
}

// --------------------------------------------------------------------------------------
// L'adaptateur
// --------------------------------------------------------------------------------------

struct PlanAdapter<'a> {
    store: &'a dyn GraphStore,
}

impl PlanAdapter<'_> {
    /// Read path, `get`/`update` : la ligne par id, sous la portée projet, erreurs
    /// propagées. (Le `list` n'utilise pas le `handle` du module : le store trie.)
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
                            let hors_portee = portee.is_some_and(|p| node.project_id != Some(p));
                            req.rows = if hors_portee {
                                vec![]
                            } else {
                                vec![plan_en_ligne(&node)]
                            };
                        }
                        Ok(None) => req.rows = vec![],
                        Err(e) => return Err(format!("get_plan: {e}")),
                    }
                }
            }
            _ => {}
        }
        Ok(req)
    }

    /// Read path, `list` : la page bornée **déjà triée par le store**, sans re-tri.
    /// `total` est le compte complet ; la page fait au plus `limit` lignes à partir
    /// d'`offset`. L'ordre ascendant n'est pas supporté dans cette tranche (il exigerait
    /// de charger tout le projet pour trier — interdit). `limit`/`offset` sont **bornés
    /// avant le cast `i64`** du store (voir [`bornes`]).
    async fn list(
        &self,
        project_id: Uuid,
        status: Option<Vec<String>>,
        limit: usize,
        offset: usize,
        ordre: Ordre,
    ) -> Result<(Vec<Value>, usize), String> {
        match ordre {
            Ordre::Asc => Err("ordre ascendant hors tranche : le store trie DESC, l'ASC exigerait le chargement complet".into()),
            Ordre::Desc => {
                bornes(limit, offset)?;
                let (nodes, total) = self
                    .store
                    .list_plans_for_project(project_id, status, limit, offset)
                    .await
                    .map_err(|e| format!("list_plans_for_project: {e}"))?;
                Ok((nodes.iter().map(plan_en_ligne).collect(), total))
            }
        }
    }

    /// Write path : un effet → un appel de store. `create` (Put sans id) → `create_plan`
    /// (un nœud, atomique, statut compris) ; `update` (Put avec id) → `update_plan`
    /// (title/description/priority, le statut n'est PAS touché) ; `delete` → `delete_plan`.
    ///
    /// **Périmètre (preuve isolée, pas un raccord d'écriture).** `update` et `delete`
    /// mutent par **UUID seul** : aucune résolution de portée attestée ici. `update` est
    /// gardé uniquement parce que `read` ne fournit la ligne que dans la portée ; `delete`
    /// n'a aucune garde. Avant tout raccord d'écriture, il faudra : (a) une **résolution
    /// de portée attestée** — le `project_id` du porteur, vérifié contre le store, jamais
    /// dérivé d'un getter (`get_plan().project_id` n'est pas une autorité) ; (b) un examen
    /// d'**atomicité des effets multiples** (déjà évité ici : un seul effet par opération,
    /// le statut d'`update` n'est pas un second appel).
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
                // Un seul appel : update_plan. Le statut, s'il est présent dans le corps
                // fusionné, est IGNORÉ (pas de second appel update_plan_status → pas de
                // fenêtre d'effet partiel au second échec).
                let maj = UpdatePlanRequest {
                    title: body.get("title").and_then(Value::as_str).map(str::to_owned),
                    description: body
                        .get("description")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    priority: body
                        .get("priority")
                        .and_then(Value::as_i64)
                        .map(|p| p as i32),
                };
                self.store
                    .update_plan(id, &maj)
                    .await
                    .map_err(|e| format!("update_plan: {e}"))
            }
            None => self
                .store
                .create_plan(&plan_de(body))
                .await
                .map_err(|e| format!("create_plan: {e}")),
        }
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
// Fixtures
// --------------------------------------------------------------------------------------

fn plan(id: &str, titre: &str, priorite: i32, statut: PlanStatus) -> PlanNode {
    plan_age(id, titre, priorite, statut, 0)
}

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

fn effets(resp: &Response) -> Vec<&Effect> {
    match resp {
        Response::Ok { effects, .. } => effects.iter().collect(),
        Response::Err(_) => vec![],
    }
}

const PROJET: &str = "7c9e6679-7425-40de-944b-e07fc1f90ae7";

fn projet() -> Uuid {
    Uuid::parse_str(PROJET).unwrap()
}

/// Plafond de page : **100**, la valeur réelle de PO et du pin This.
///
/// La route historique refuse `limit > 100` (`PaginationParams::validate`, 400) et le pin
/// This a `MAX_LIMIT = 100`, refusé par `check` (`QUERY_PAGE_OUT_OF_RANGE`). Publié à 1000,
/// ce plafond promettait une borne que PO n'a pas.
///
/// Neo4j caste `limit`/`offset` en `i64` (`SKIP`/`LIMIT`) : un `usize` trop grand devient
/// négatif. On borne donc AVANT le cast, et on couvre les deux hors-plages.
const LIMITE_MAX: usize = 100;

fn bornes(limit: usize, offset: usize) -> Result<(), String> {
    if limit == 0 || limit > LIMITE_MAX {
        return Err(format!("limit hors plage (1..={LIMITE_MAX}) : {limit}"));
    }
    if offset > i64::MAX as usize {
        return Err(format!("offset hors plage (i64) : {offset}"));
    }
    Ok(())
}

// --------------------------------------------------------------------------------------
// Lecture : get (portée + erreur) et list (page du store, sans re-tri)
// --------------------------------------------------------------------------------------

#[tokio::test]
async fn get_rend_la_ligne_intacte_et_verifie_la_portee() {
    let store = MockGraphStore::new();
    let id = "550e8400-e29b-41d4-a716-446655440000";
    let mut n = plan(id, "Parité", 95, PlanStatus::Draft);
    n.project_id = Some(projet());
    store
        .plans
        .write()
        .await
        .insert(Uuid::parse_str(id).unwrap(), n);

    let adaptateur = PlanAdapter { store: &store };
    // Dans la portée : rendu.
    let popule = adaptateur
        .read(req(json!({
            "op": "get", "entity": "plan", "input": {"id": id},
            "ctx": {"config": {"project_id": PROJET}}
        })))
        .await
        .expect("lecture");
    match PlanModule::handle(popule) {
        Response::Ok { output, .. } => assert_eq!(output["title"], "Parité"),
        Response::Err(e) => panic!("get : {e:?}"),
    }

    // Hors portée : invisible.
    let autre = "7c9e6679-7425-40de-944b-e07fc1f90aee";
    let popule = adaptateur
        .read(req(json!({
            "op": "get", "entity": "plan", "input": {"id": id},
            "ctx": {"config": {"project_id": autre}}
        })))
        .await
        .expect("lecture");
    assert!(popule.rows.is_empty(), "hors portée = invisible");
}

#[tokio::test]
async fn une_erreur_de_store_est_propagee_pas_avalée() {
    let store = MockGraphStore::new();
    let id = "550e8400-e29b-41d4-a716-446655440020";
    store.plans.write().await.insert(
        Uuid::parse_str(id).unwrap(),
        plan(id, "Qui tombe", 1, PlanStatus::Draft),
    );
    store
        .fail_get_plan
        .lock()
        .unwrap()
        .insert(Uuid::parse_str(id).unwrap());

    let adaptateur = PlanAdapter { store: &store };
    let resultat = adaptateur
        .read(req(
            json!({"op": "get", "entity": "plan", "input": {"id": id}}),
        ))
        .await;
    assert!(resultat.is_err(), "l'erreur remonte, pas de faux 404");
}

#[tokio::test]
async fn list_rend_la_page_triee_du_store_sans_re_tri() {
    let store = MockGraphStore::new();
    // 3 plans, priorités/âges/id distincts : l'ordre du store (created_at DESC pour le
    // mock) diffère volontairement de l'ordre priorité, pour prouver que l'adaptateur ne
    // re-trie PAS (pas de double tri).
    let a = plan_age(
        "550e8400-e29b-41d4-a716-446655440001",
        "a",
        5,
        PlanStatus::Draft,
        0,
    );
    let b = plan_age(
        "550e8400-e29b-41d4-a716-446655440002",
        "b",
        9,
        PlanStatus::Draft,
        30,
    );
    let c = plan_age(
        "550e8400-e29b-41d4-a716-446655440003",
        "c",
        1,
        PlanStatus::Draft,
        60,
    );
    store.plans.write().await.insert(a.id, a.clone());
    store.plans.write().await.insert(b.id, b.clone());
    store.plans.write().await.insert(c.id, c.clone());
    store
        .project_plans
        .write()
        .await
        .insert(projet(), vec![a.id, b.id, c.id]);

    let adaptateur = PlanAdapter { store: &store };
    let (page, total) = adaptateur
        .list(projet(), None, 100, 0, Ordre::Desc)
        .await
        .expect("liste");

    // Égalité complète avec la page du store, id compris, ordre compris.
    let (reference, total_ref) = store
        .list_plans_for_project(projet(), None, 100, 0)
        .await
        .unwrap();
    let attendu: Vec<Value> = reference.iter().map(plan_en_ligne).collect();
    assert_eq!(total, total_ref);
    assert_eq!(
        page, attendu,
        "page == page du store, ligne à ligne (id compris)"
    );
    // Le store du mock trie par created_at DESC : l'adaptateur le préserve (a, b, c).
    let titres: Vec<&str> = page.iter().map(|l| l["title"].as_str().unwrap()).collect();
    assert_eq!(
        titres,
        ["a", "b", "c"],
        "pas de re-tri par priorité (pas de double tri)"
    );
}

#[tokio::test]
async fn list_page_bornee_avec_total_et_offset_sans_charger_le_projet() {
    let store = MockGraphStore::new();
    let mut ids = Vec::new();
    for i in 0..150 {
        let id = format!("550e8400-e29b-41d4-a716-44665544{i:04}");
        let n = plan_age(&id, &format!("p-{i}"), i, PlanStatus::InProgress, i as i64);
        ids.push(n.id);
        store.plans.write().await.insert(n.id, n);
    }
    store.project_plans.write().await.insert(projet(), ids);

    let adaptateur = PlanAdapter { store: &store };

    // Page 1 : 100 lignes, total complet = 150.
    let (page1, total) = adaptateur
        .list(projet(), None, 100, 0, Ordre::Desc)
        .await
        .expect("page 1");
    assert_eq!(total, 150, "total = compte complet, pas la page");
    assert_eq!(page1.len(), 100);

    // Page 2 (offset 100) : les 50 restantes. L'id des lignes est conservé exactement.
    let (page2, total2) = adaptateur
        .list(projet(), None, 100, 100, Ordre::Desc)
        .await
        .expect("page 2");
    assert_eq!(total2, 150);
    assert_eq!(page2.len(), 50);
    // Aucun id en commun entre les deux pages (pagination exacte, rien de perdu).
    let ids1: std::collections::HashSet<&str> =
        page1.iter().map(|l| l["id"].as_str().unwrap()).collect();
    let ids2: std::collections::HashSet<&str> =
        page2.iter().map(|l| l["id"].as_str().unwrap()).collect();
    assert!(ids1.is_disjoint(&ids2));
    assert_eq!(ids1.len() + ids2.len(), 150);
}

#[tokio::test]
async fn ordre_ascendant_n_est_applique_que_si_demande_et_hors_tranche() {
    let store = MockGraphStore::new();
    let adaptateur = PlanAdapter { store: &store };
    let r = adaptateur.list(projet(), None, 100, 0, Ordre::Asc).await;
    assert!(
        r.is_err(),
        "l'ascendant est refusé (hors tranche), le défaut reste DESC"
    );
}

// --------------------------------------------------------------------------------------
// Écriture : un effet → un appel ; update sans statut (tranche à un seul effet)
// --------------------------------------------------------------------------------------

#[tokio::test]
async fn create_emmet_un_effet_et_ecrit_un_noeud_statut_compris() {
    let store = MockGraphStore::new();
    let adaptateur = PlanAdapter { store: &store };

    let resp = PlanModule::handle(req(json!({
        "op": "create", "entity": "plan",
        "input": {"title": "Nouveau", "description": "d", "priority": 9, "status": "approved"}
    })));
    assert_eq!(effets(&resp).len(), 1, "un seul effet");

    adaptateur.write(&resp).await.expect("écriture");
    let ecrit = store.plans.read().await.values().next().unwrap().clone();
    assert_eq!(ecrit.title, "Nouveau");
    assert_eq!(ecrit.priority, 9);
    assert_eq!(
        ecrit.status,
        PlanStatus::Approved,
        "create porte le statut (un nœud atomique)"
    );
}

#[tokio::test]
async fn update_priorite_un_seul_appel_statut_inchange() {
    let store = MockGraphStore::new();
    let id = "550e8400-e29b-41d4-a716-446655440040";
    store.plans.write().await.insert(
        Uuid::parse_str(id).unwrap(),
        plan(id, "Titre", 1, PlanStatus::Draft),
    );
    let adaptateur = PlanAdapter { store: &store };

    let popule = adaptateur
        .read(req(
            json!({"op": "update", "entity": "plan", "input": {"id": id, "priority": 42}}),
        ))
        .await
        .expect("lecture");
    let resp = PlanModule::handle(popule);
    assert_eq!(effets(&resp).len(), 1, "un seul effet");

    adaptateur.write(&resp).await.expect("écriture");
    let p = store
        .plans
        .read()
        .await
        .get(&Uuid::parse_str(id).unwrap())
        .cloned()
        .unwrap();
    assert_eq!(p.priority, 42, "priorité mise à jour");
    assert_eq!(p.title, "Titre", "titre intact (fusion)");
    assert_eq!(
        p.status,
        PlanStatus::Draft,
        "statut inchangé : un seul appel, pas de update_plan_status"
    );
}

#[tokio::test]
async fn update_priorite_ignore_le_statut_meme_si_le_corps_le_porte() {
    // Le corps fusionné du module porte TOUJOURS le statut (ligne existante). L'adaptateur
    // ne doit PAS le re-écrire via un second appel : le statut reste celui du store.
    let store = MockGraphStore::new();
    let id = "550e8400-e29b-41d4-a716-446655440041";
    store.plans.write().await.insert(
        Uuid::parse_str(id).unwrap(),
        plan(id, "T", 1, PlanStatus::InProgress),
    );
    let adaptateur = PlanAdapter { store: &store };

    let popule = adaptateur
        .read(req(json!({
            "op": "update", "entity": "plan",
            "input": {"id": id, "priority": 7, "status": "completed"}
        })))
        .await
        .expect("lecture");
    let resp = PlanModule::handle(popule);
    assert_eq!(effets(&resp).len(), 1);

    adaptateur.write(&resp).await.expect("écriture");
    let p = store
        .plans
        .read()
        .await
        .get(&Uuid::parse_str(id).unwrap())
        .cloned()
        .unwrap();
    assert_eq!(p.priority, 7);
    assert_eq!(
        p.status,
        PlanStatus::InProgress,
        "statut non modifié (changement refusé hors tranche)"
    );
}

#[tokio::test]
async fn delete_emmet_un_effet_et_supprime() {
    let store = MockGraphStore::new();
    let id = "550e8400-e29b-41d4-a716-446655440050";
    store.plans.write().await.insert(
        Uuid::parse_str(id).unwrap(),
        plan(id, "À supprimer", 1, PlanStatus::Draft),
    );
    let adaptateur = PlanAdapter { store: &store };

    let resp = PlanModule::handle(req(
        json!({"op": "delete", "entity": "plan", "input": {"id": id}}),
    ));
    assert_eq!(effets(&resp).len(), 1);
    adaptateur.write(&resp).await.expect("écriture");
    assert!(store.plans.read().await.is_empty());
}

#[tokio::test]
async fn mise_a_jour_inexistante_rend_introuvable_sans_ecrire() {
    let store = MockGraphStore::new();
    let adaptateur = PlanAdapter { store: &store };
    let popule = adaptateur
        .read(req(json!({"op": "update", "entity": "plan", "input": {"id": "550e8400-e29b-41d4-a716-446655440060", "priority": 1}})))
        .await
        .expect("lecture");
    let resp = PlanModule::handle(popule);
    assert!(matches!(resp, Response::Err(_)));
    assert!(effets(&resp).is_empty());
    adaptateur.write(&resp).await.expect("rien à appliquer");
    assert!(store.plans.read().await.is_empty());
}

// --------------------------------------------------------------------------------------
// Bornes de page : limit / offset validés AVANT le cast i64 du store
// --------------------------------------------------------------------------------------

#[tokio::test]
async fn limite_hors_plage_refusee_avant_le_cast() {
    let store = MockGraphStore::new();
    let adaptateur = PlanAdapter { store: &store };
    // 0 = pas de page ; > LIMITE_MAX = page non bornée (usize::MAX deviendrait -1 en i64).
    for limite in [0, LIMITE_MAX + 1, usize::MAX] {
        let r = adaptateur
            .list(projet(), None, limite, 0, Ordre::Desc)
            .await;
        assert!(
            r.is_err(),
            "limit={limite} doit être refusé avant le cast i64"
        );
    }
}

#[tokio::test]
async fn offset_hors_plage_refuse_avant_le_cast() {
    let store = MockGraphStore::new();
    let adaptateur = PlanAdapter { store: &store };
    let r = adaptateur
        .list(projet(), None, 1, usize::MAX, Ordre::Desc)
        .await;
    assert!(
        r.is_err(),
        "offset=usize::MAX doit être refusé (cast i64 négatif)"
    );
    // Un offset légitime passe.
    let ok = adaptateur.list(projet(), None, 10, 5, Ordre::Desc).await;
    assert!(ok.is_ok());
}

// --------------------------------------------------------------------------------------
// Périmètre d'écriture : UUID seul, documenté (pas un raccord)
// --------------------------------------------------------------------------------------

#[tokio::test]
async fn delete_est_uuid_seul_et_documente_hors_perimetre() {
    // Le write path mute par UUID seul, sans résolution de portée attestée. C'est une
    // preuve ISOLÉE, documentée, pas un correctif : le plan orphelin (project_id = None)
    // est supprimé par son UUID, sans qu'aucune portée ne soit exigée.
    let store = MockGraphStore::new();
    let id = "550e8400-e29b-41d4-a716-446655440070";
    store.plans.write().await.insert(
        Uuid::parse_str(id).unwrap(),
        plan(id, "Orphelin", 1, PlanStatus::Draft),
    );
    let adaptateur = PlanAdapter { store: &store };

    let resp = PlanModule::handle(req(
        json!({"op": "delete", "entity": "plan", "input": {"id": id}}),
    ));
    assert_eq!(effets(&resp).len(), 1);
    adaptateur.write(&resp).await.expect("écriture");
    assert!(
        store.plans.read().await.is_empty(),
        "delete UUID seul, portée non résolue (documenté)"
    );
}

// --------------------------------------------------------------------------------------
// Le descripteur reste la source des colonnes (non modifié)
// --------------------------------------------------------------------------------------

#[tokio::test]
async fn le_descripteur_reste_la_source_des_colonnes_triables() {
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
    assert_eq!(
        priority["sortable"], true,
        "le descripteur (non modifié) déclare priority triable"
    );
}
