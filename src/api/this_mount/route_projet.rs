//! T02.5a — la route PO `GET /_framework/projects/{project_id}/tasks` : le lecteur typé
//! ([`lire_requete_typee`]) raccordé au composeur, sous l'authentification PO, au contrat
//! **D1** (décision `62f103d4-69c2-4f7e-afa8-2bba06ba7bd1`, acceptée ; `442f2f43` reste
//! `proposed` : aucune API de ligne générique, aucune refonte de `GraphStore`).
//!
//! # Contrat D1 — le projet est EXPLICITE, le store vérifie la relation
//!
//! * Le **projet** vient du chemin, indépendant du plan : `/projects/{project_id}/tasks`.
//!   Il n'est **jamais** dérivé du plan (`get_plan` → `project_id` rendrait le témoin
//!   « plan étranger » tautologique et perdrait les plans liés par `HAS_PLAN` seul).
//! * Le **JWT PO** authentifie l'utilisateur selon la politique globale de PO
//!   (`require_auth` : 401 sans jeton, 403 de la politique globale — domaine, révocation,
//!   jeton d'agent hors périmètre). Il n'accorde **aucun droit par projet** : PO n'en a pas
//!   (mesuré), et la route n'en invente pas. Aucun 403 « droit projet » n'existe ici.
//! * `auth_config = None` est **refusé** explicitement (401 nommé) : dans ce mode,
//!   `require_auth` seul injecterait un appelant anonyme, et la route exige un JWT.
//! * La **portée** est le seul filtre `plan` égal à un UUID ; [`lire_requete_typee`]
//!   valide schéma, filtre, tri et page AVANT l'autorité et le store (400, zéro appel).
//! * **Un seul appel** scopé : `list_plan_tasks_scoped(projet, plan, tri, limite, décalage)`
//!   vérifie la relation projet–plan (propriété `project_id` **ou** arête `HAS_PLAN`) et
//!   rend `None` pour un projet absent, un plan absent ou un couple incohérent → **404**
//!   `this.entity.not_found`, vérifiable (le store a été appelé une fois et a dit
//!   « invisible »). Aucun repli sur des tâches globales.
//! * La **réponse** a la forme filaire de `g_list` au pin : `{data, pagination{page, limit,
//!   total, total_pages}}`, `total` = cardinal exact, page = tranche du même ensemble
//!   ordonné (ordre du store, `id` dernier critère), chaque ligne portant `plan`.
//!   Normalisation de `parse_legacy` : `page=0` → 1, `limit` bornée à `1..=100`.
//!
//! # Ce que ce module ne fait PAS
//!
//! Aucun `register_module`, aucun catalogue descriptor-only (il exigerait fetcher **et**
//! creator pour les cinq entités du module), aucun `EntityCreator` artificiel ; aucune
//! écriture ; aucune modification de This, de `GraphStore` ou du front. La validation est
//! **partagée** avec le lecteur (`api::this_task_descripteur`), jamais réécrite.

use std::sync::Arc;

use async_trait::async_trait;
use axum::extract::{Path, Query, State};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::json;
use this::core::errors::ApiError;
use this::descriptor::engine::query::parse_legacy;
use this::descriptor::query::{Page, QuerySchema};
use this::descriptor::ContractError;
use uuid::Uuid;

use crate::api::handlers::{AppError, OrchestratorState};
use crate::api::this_mount::auth_sous_arbre::couches_d1;
use crate::api::this_task_descripteur::{
    autoriser, extraire_plan, lire_requete_typee, AutoriteTaches, ErreurLecture,
    LectureTachesScopee, ProjetAutorise,
};
use crate::neo4j::models::TaskNode;
use crate::neo4j::{GraphStore, TriTaches};

/// Le chemin de la route, relatif au sous-arbre (`/_framework` devant).
pub const CHEMIN_TACHES: &str = "/projects/{project_id}/tasks";

/// Le refus nommé quand PO tourne sans authentification configurée.
pub const REFUS_SANS_AUTH: &str = "montage This : la route projects/{project_id}/tasks exige \
                                   un JWT PO, et l'authentification PO n'est pas configurée";

/// Le `QuerySchema` de `task`, dérivé de la **projection** publiée par
/// [`crate::api::this_mount::catalogue`] : le schéma qui valide cette route et celui que le
/// catalogue implique sont la MÊME valeur, donc ils ne peuvent pas divergier. Le catalogue
/// This générique reste vide (aucun `register_module` ici) : ce que PO publie, c'est sa
/// projection, sous `/_framework/catalogue/plan`.
pub fn schema_effectif() -> Result<QuerySchema, String> {
    let projection = crate::api::this_mount::catalogue::Projection::construire()?;
    Ok((*projection.schema()).clone())
}

/// Le store PO vu comme le lecteur étroit de [`lire_requete_typee`]. Un `Arc<dyn GraphStore>`
/// ne se convertit pas en `Arc<dyn LectureTachesScopee>` (ce n'est pas un sur-trait) : ce
/// type-enveloppe le fait, et c'est aussi le point d'injection d'un lecteur compteur en test.
pub struct LecteurStore(pub Arc<dyn GraphStore>);

#[async_trait]
impl LectureTachesScopee for LecteurStore {
    async fn lire_taches_scopees(
        &self,
        projet: Uuid,
        plan: Uuid,
        tri: TriTaches,
        limite: usize,
        decalage: usize,
    ) -> anyhow::Result<Option<(Vec<TaskNode>, usize)>> {
        self.0
            .list_plan_tasks_scoped(projet, plan, tri, limite, decalage)
            .await
    }
}

/// Le lecteur de production : le store de l'orchestrateur.
pub fn lecteur_du_store(state: &OrchestratorState) -> Arc<dyn LectureTachesScopee> {
    Arc::new(LecteurStore(state.orchestrator.neo4j_arc()))
}

/// D1 : l'autorité ne fait que PORTER le projet explicite du chemin — elle ne le déduit de
/// rien, ne consulte aucun droit par projet (PO n'en a pas), et ne refuse donc jamais
/// (le 403 reste celui de la politique globale, dans `require_auth`). La relation
/// projet–plan est vérifiée ensuite, par le store, en un seul appel.
struct ProjetExplicite(Uuid);

impl AutoriteTaches for ProjetExplicite {
    fn projet_pour_plan(&self, _plan: Uuid) -> Result<ProjetAutorise, ContractError> {
        autoriser(&[self.0], self.0)
    }
}

/// L'état de la route : le lecteur et le schéma effectif, calculé une fois au montage.
#[derive(Clone)]
struct Etat {
    lecteur: Arc<dyn LectureTachesScopee>,
    schema: Arc<QuerySchema>,
}

/// `?filter=<json>&sort=<a,-b>&page=&limit=` — les mêmes paramètres et défauts que la
/// route `g_list` de This au pin (page 1, limite 20).
#[derive(Deserialize)]
struct Params {
    filter: Option<String>,
    sort: Option<String>,
    #[serde(default = "un")]
    page: usize,
    #[serde(default = "vingt")]
    limit: usize,
}

fn un() -> usize {
    1
}

fn vingt() -> usize {
    20
}

/// Le sous-routeur PO, à `merge` dans l'arbre This : la route, sous **sa** couche
/// `require_auth` PO et le refus explicite du mode sans authentification (couche externe).
/// `lecteur` est injecté : le store en production ([`lecteur_du_store`]), un compteur en test.
pub fn routeur(
    po: OrchestratorState,
    lecteur: Arc<dyn LectureTachesScopee>,
) -> Result<Router, String> {
    let schema = Arc::new(schema_effectif()?);
    routeur_avec(po, lecteur, schema)
}

/// Le même routeur, avec le schéma DÉJÀ dérivé de la projection partagée : c'est ce que le
/// montage réel utilise, pour n'appeler le manifeste qu'UNE fois pour les deux routes.
/// Les couches D1 sont celles de `couches_d1`, communes au catalogue.
pub fn routeur_avec(
    po: OrchestratorState,
    lecteur: Arc<dyn LectureTachesScopee>,
    schema: Arc<QuerySchema>,
) -> Result<Router, String> {
    Ok(couches_d1(
        Router::new()
            .route(CHEMIN_TACHES, get(lister))
            .with_state(Etat { lecteur, schema }),
        po,
        REFUS_SANS_AUTH,
    ))
}

/// `GET /projects/{project_id}/tasks` : `parse_legacy` (forme et schéma, 400 nommé), puis le
/// lecteur partagé (filtre `plan`, tri, page, autorité, UN appel scopé), puis la réponse à la
/// forme de `g_list`. L'ordre des refus est celui de [`lire_requete_typee`] : 400 avant tout
/// appel, 404 après l'unique appel qui a dit « invisible ».
async fn lister(
    State(etat): State<Etat>,
    Path(project_id): Path<Uuid>,
    Query(p): Query<Params>,
) -> Response {
    let requete = match parse_legacy(
        &etat.schema,
        p.filter.as_deref(),
        p.sort.as_deref(),
        p.page,
        p.limit,
    ) {
        Ok(q) => q,
        Err(e) => return ApiError(e).into_response(),
    };
    let autorite = ProjetExplicite(project_id);
    match lire_requete_typee(&*etat.lecteur, &etat.schema, &requete, &autorite).await {
        Ok((taches, total)) => {
            // Même calcul que `g_list` au pin : la page normalisée par `parse_legacy`.
            let (page, limit) = match &requete.page {
                Page::Offset { page, limit } => (*page as usize, *limit as usize),
                _ => (p.page, p.limit),
            };
            // Le plan de la portée, déjà validé par le lecteur ; chaque ligne le porte.
            let plan = extraire_plan(requete.filter.as_ref()).ok();
            let data: Vec<serde_json::Value> = taches
                .iter()
                .map(|t| {
                    let mut ligne = serde_json::to_value(t).unwrap_or_else(|_| json!({}));
                    if let (Some(plan), Some(obj)) = (plan, ligne.as_object_mut()) {
                        obj.insert("plan".into(), json!(plan));
                    }
                    ligne
                })
                .collect();
            Json(json!({
                "data": data,
                "pagination": {
                    "page": page,
                    "limit": limit,
                    "total": total,
                    "total_pages": total.div_ceil(limit.max(1)),
                },
            }))
            .into_response()
        }
        Err(ErreurLecture::Contrat(e)) => ApiError(e).into_response(),
        // Le store a échoué APRÈS validation : 500 sans détail (comme tout `AppError::Internal`).
        Err(ErreurLecture::Store(e)) => AppError::Internal(e).into_response(),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    //! Témoins HTTP du routeur, sur le **banc** du mock : le lecteur de recette est LOCAL à ce
    //! module ([`LecteurBanc`]), il compte les appels et rend la page du port. Le
    //! `MockGraphStore` GLOBAL garde son défaut `Err(non porté)` — c'est le témoin de
    //! `t02_port_scoped_ouvert` et de `t02_queryschema_tri` — et ce banc n'est PAS une
    //! requalification des deux adaptateurs réels, qui ont leurs propres témoins.
    //! Ils tournent dans la cible CI ON existante : `cargo test --features this-mount --lib
    //! api::this_mount`. Le compteur d'appels est le lecteur injecté, pas une heuristique.

    use super::*;
    use crate::api::handlers::ServerState;
    use crate::api::this_mount::{
        mount_if, mount_if_enabled_with_lecteur, mount_if_enabled_with_state, THIS_MOUNT_PREFIX,
    };
    use crate::auth::jwt::encode_jwt;
    use crate::neo4j::mock::MockGraphStore;
    use crate::neo4j::models::PlanNode;
    use crate::neo4j::traits::{PlanStore, ProjectStore};
    use crate::neo4j::{ChampTri, SensTri};
    use crate::orchestrator::{FileWatcher, Orchestrator};
    use crate::test_helpers::{
        mock_app_state, mock_neural_router, test_auth_config, test_project_named, test_task,
    };
    use crate::AuthConfig;
    use axum::body::Body;
    // `Request` vient d'ici, pas de `super::*` : le module de production ne l'importe plus
    // (l'extraction D1 a été extraite dans `auth_sous_arbre`), et le banc l'utilise.
    use axum::http::{HeaderMap, Method, Request, StatusCode};
    use serde_json::Value;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use this::descriptor::framework::codes;
    use tokio::sync::RwLock;
    use tower::ServiceExt; // oneshot

    const SPA: &str = "<html>spa</html>";

    /// L'ordre du port, recopié **pour le banc seulement** : le `MockGraphStore` global n'en
    /// porte rien, et les deux adaptateurs réels ont leurs propres témoins. `priority` nulle
    /// vaut 0 ; `due_date` et `updated_at` nulles passent AVANT les valeurs quel que soit le
    /// sens ; `id` ASC en dernier recours, toujours.
    fn comparer_taches(
        a: &TaskNode,
        b: &TaskNode,
        cles: &[(ChampTri, SensTri)],
    ) -> std::cmp::Ordering {
        use std::cmp::Ordering as Cmp;

        fn sens(s: SensTri, o: Cmp) -> Cmp {
            match s {
                SensTri::Asc => o,
                SensTri::Desc => o.reverse(),
            }
        }

        fn nuls_d_abord<T: Ord>(x: Option<T>, y: Option<T>, s: SensTri) -> Cmp {
            match (x, y) {
                (None, None) => Cmp::Equal,
                (None, Some(_)) => Cmp::Less,
                (Some(_), None) => Cmp::Greater,
                (Some(x), Some(y)) => sens(s, x.cmp(&y)),
            }
        }

        for &(champ, s) in cles {
            let o = match champ {
                ChampTri::Priorite => {
                    sens(s, a.priority.unwrap_or(0).cmp(&b.priority.unwrap_or(0)))
                }
                ChampTri::DateEcheance => nuls_d_abord(a.due_date, b.due_date, s),
                ChampTri::CreeLe => sens(s, a.created_at.cmp(&b.created_at)),
                ChampTri::MisAJourLe => nuls_d_abord(a.updated_at, b.updated_at, s),
            };
            if o != Cmp::Equal {
                return o;
            }
        }
        a.id.cmp(&b.id)
    }

    /// Le lecteur de recette du banc : il compte chaque appel scopé, puis rend la page du port
    /// LUI-MÊME. Le `MockGraphStore` global n'est pas modifié : son défaut reste
    /// `Err(non porté)`, ce dont dépendent deux cibles historiques.
    struct LecteurBanc {
        graph: Arc<MockGraphStore>,
        appels: AtomicUsize,
    }

    impl LecteurBanc {
        fn neuf(graph: Arc<MockGraphStore>) -> Arc<Self> {
            Arc::new(Self {
                graph,
                appels: AtomicUsize::new(0),
            })
        }

        fn appels(&self) -> usize {
            self.appels.load(Ordering::SeqCst)
        }

        /// La lecture du banc, sur le MÊME contrat que les deux adaptateurs réels : projet
        /// absent, plan absent, ou plan ni par `project_id` ni par HAS_PLAN dans ce projet →
        /// `None` (invisible) ; sinon `(page, total)` du même ensemble ordonné.
        ///
        /// Le `project_id` du plan est COPIÉ, puis le verrou `plans` est RELÂCHÉ avant de lire
        /// `project_plans` : les lecteurs existants prennent cet ordre-là, et aucun verrou
        /// n'est imbriqué ici.
        async fn page_scopees(
            &self,
            projet: Uuid,
            plan: Uuid,
            tri: TriTaches,
            limite: usize,
            decalage: usize,
        ) -> anyhow::Result<Option<(Vec<TaskNode>, usize)>> {
            if !self.graph.projects.read().await.contains_key(&projet) {
                return Ok(None);
            }
            let proprietaire = {
                let plans = self.graph.plans.read().await;
                match plans.get(&plan) {
                    None => return Ok(None),
                    Some(p) => p.project_id,
                }
            };
            let par_arete = self
                .graph
                .project_plans
                .read()
                .await
                .get(&projet)
                .is_some_and(|ids| ids.contains(&plan));
            if proprietaire != Some(projet) && !par_arete {
                return Ok(None);
            }
            let mut taches = self.graph.get_plan_tasks(plan).await?;
            let cles = tri.effectives();
            taches.sort_by(|a, b| comparer_taches(a, b, &cles));
            let total = taches.len();
            let page = taches.into_iter().skip(decalage).take(limite).collect();
            Ok(Some((page, total)))
        }
    }

    #[async_trait]
    impl LectureTachesScopee for LecteurBanc {
        async fn lire_taches_scopees(
            &self,
            projet: Uuid,
            plan: Uuid,
            tri: TriTaches,
            limite: usize,
            decalage: usize,
        ) -> anyhow::Result<Option<(Vec<TaskNode>, usize)>> {
            self.appels.fetch_add(1, Ordering::SeqCst);
            self.page_scopees(projet, plan, tri, limite, decalage).await
        }
    }

    /// Un `ServerState` PO sur ce store, avec l'authentification demandée.
    pub(crate) async fn etat_po(
        auth: Option<AuthConfig>,
        graph: Arc<dyn GraphStore>,
    ) -> OrchestratorState {
        let mut app = mock_app_state();
        app.neo4j = graph;
        let orchestrator = Orchestrator::new(app).await;
        let orchestrator = Arc::new(orchestrator.expect("orchestrateur de test"));
        let watcher = Arc::new(RwLock::new(FileWatcher::new(orchestrator.clone())));
        Arc::new(ServerState {
            orchestrator,
            watcher,
            chat_manager: None,
            event_bus: Arc::new(crate::events::HybridEmitter::new(Arc::new(
                crate::events::EventBus::default(),
            ))),
            nats_emitter: None,
            auth_config: auth,
            serve_frontend: false,
            frontend_path: String::new(),
            setup_completed: true,
            server_port: 0,
            public_url: None,
            remote_mcp: Default::default(),
            ingress: Default::default(),
            ws_ticket_store: Arc::new(crate::api::ws_auth::WsTicketStore::new()),
            registry_remote_url: None,
            oidc_client: None,
            neural_router: mock_neural_router(),
            trajectory_collector: std::sync::RwLock::new(None),
            trajectory_store: None,
            identity: None,
            reactor_counters: std::sync::OnceLock::new(),
            confidence_tracker: Arc::new(crate::graph::confidence::ConfidenceTracker::default()),
            mcp_registry: crate::mcp_federation::registry::new_shared_registry(),
            model_catalog: crate::chat::model_catalog::ModelCatalogCache::new(None),
            vault: crate::vault::VaultService::ephemeral(),
        })
    }

    /// Un routeur de la forme de celui de PO : le repli SPA répond 200 en HTML à tout.
    pub(crate) fn routeur_po_de_forme() -> Router {
        Router::new().fallback(|| async { ([("content-type", "text/html")], SPA) })
    }

    /// Un JWT PO valide pour `test_auth_config()`.
    pub(crate) fn jeton() -> String {
        encode_jwt(
            Uuid::new_v4(),
            "temoin@fixture.test",
            "témoin",
            &test_auth_config().jwt_secret,
            300,
        )
        .expect("jeton de test")
    }

    /// Le filtre `{"plan": "<uuid>"}` encodé pour l'URL (sans dépendance d'encodage).
    pub(crate) fn filtre_plan(plan: Uuid) -> String {
        format!("%7B%22plan%22%3A%22{plan}%22%7D")
    }

    fn url(projet: Uuid, plan: Option<Uuid>, extra: &str) -> String {
        match plan {
            Some(plan) => format!(
                "{THIS_MOUNT_PREFIX}/projects/{projet}/tasks?filter={}{extra}",
                filtre_plan(plan)
            ),
            None => format!("{THIS_MOUNT_PREFIX}/projects/{projet}/tasks{extra}"),
        }
    }

    pub(crate) async fn appel(
        app: &Router,
        uri: &str,
        jeton: Option<&str>,
    ) -> (StatusCode, Value, HeaderMap) {
        let mut req = Request::builder().method(Method::GET).uri(uri);
        if let Some(j) = jeton {
            req = req.header("authorization", format!("Bearer {j}"));
        }
        let resp = app
            .clone()
            .oneshot(req.body(Body::empty()).expect("requête"))
            .await
            .expect("le routeur répond");
        let status = resp.status();
        let headers = resp.headers().clone();
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .expect("corps");
        let body = serde_json::from_slice(&bytes)
            .unwrap_or_else(|_| json!(String::from_utf8_lossy(&bytes)));
        (status, body, headers)
    }

    /// Deux projets, trois plans, et les tâches qui les distinguent.
    pub(crate) struct Banc {
        pub(crate) graph: Arc<MockGraphStore>,
        compteur: Arc<LecteurBanc>,
        app: Router,
        pub(crate) jeton: String,
        pub(crate) projet_a: Uuid,
        projet_b: Uuid,
        /// Dans A par `project_id` ; cinq tâches de priorités 1..=5.
        pub(crate) plan_a: Uuid,
        /// Dans B par `project_id` ; une tâche.
        plan_b: Uuid,
        /// Sans `project_id`, lié à A par HAS_PLAN seul ; deux tâches de même priorité.
        plan_has: Uuid,
        /// (priorité, id) des tâches de `plan_a`.
        taches_a: Vec<(i32, Uuid)>,
        /// Les ids des deux tâches de `plan_has`.
        taches_has: Vec<Uuid>,
    }

    impl Banc {
        pub(crate) fn appels(&self) -> usize {
            self.compteur.appels()
        }

        /// Le lecteur compteur, en trait-objet : les témoins du catalogue montent les DEUX
        /// routes sans connaître le type privé du banc.
        pub(crate) fn lecteur(&self) -> Arc<dyn LectureTachesScopee> {
            self.compteur.clone()
        }
    }

    pub(crate) async fn banc(auth: Option<AuthConfig>) -> Banc {
        let graph = Arc::new(MockGraphStore::new());
        let projet_a = test_project_named("Projet A");
        let projet_b = test_project_named("Projet B");
        graph.create_project(&projet_a).await.unwrap();
        graph.create_project(&projet_b).await.unwrap();

        let plan_a =
            PlanNode::new_for_project("A".into(), "banc".into(), "banc".into(), 1, projet_a.id);
        let plan_b =
            PlanNode::new_for_project("B".into(), "banc".into(), "banc".into(), 1, projet_b.id);
        let mut plan_has =
            PlanNode::new_for_project("HAS".into(), "banc".into(), "banc".into(), 1, projet_a.id);
        plan_has.project_id = None; // lié à A par HAS_PLAN SEUL, jamais par la propriété
        for plan in [&plan_a, &plan_b, &plan_has] {
            graph.create_plan(plan).await.unwrap();
        }
        graph
            .project_plans
            .write()
            .await
            .entry(projet_a.id)
            .or_default()
            .push(plan_has.id);

        let mut taches_a = Vec::new();
        for priorite in 1..=5 {
            let mut t = test_task();
            t.title = Some(format!("tâche {priorite}"));
            t.priority = Some(priorite);
            taches_a.push((priorite, t.id));
            graph.create_task(plan_a.id, &t).await.unwrap();
        }
        let mut ailleurs = test_task();
        ailleurs.priority = Some(1);
        graph.create_task(plan_b.id, &ailleurs).await.unwrap();
        // Deux tâches de MÊME priorité, dont les `id` et les `created_at` sont FIXÉS et dans
        // des ordres OPPOSÉS : `u2` (le plus grand id) est inséré en PREMIER, avec le
        // `created_at` le plus ANCIEN. L'ordre historique (`priority` DESC puis `created_at`
        // ASC) rendrait donc `[u2, u1]` ; le témoin demande `sort=-priority`, où l'égalité de
        // priorité n'est départagée que par `id` ASC, soit `[u1, u2]` — ni l'ordre
        // d'insertion, ni `created_at`. C'est le départage FINAL par `id` qui est éprouvé.
        let u1 = Uuid::from_u128(0x1111_1111_1111_1111_1111_1111_1111_1111);
        let u2 = Uuid::from_u128(0x2222_2222_2222_2222_2222_2222_2222_2222);
        let base = chrono::Utc::now();
        for (id, anciennete) in [(u2, 20i64), (u1, 0i64)] {
            let mut t = test_task();
            t.id = id;
            t.priority = Some(7);
            t.created_at = base - chrono::Duration::seconds(anciennete);
            graph.create_task(plan_has.id, &t).await.unwrap();
        }
        let taches_has = vec![u1, u2]; // attendu : `id` ASC sous `sort=-priority`

        let po = etat_po(auth, graph.clone()).await;
        let compteur = LecteurBanc::neuf(graph.clone());
        let sous_arbre = routeur(po, compteur.clone()).expect("le routeur se construit");
        let app = mount_if(routeur_po_de_forme(), true, Some(sous_arbre));
        Banc {
            graph,
            compteur,
            app,
            jeton: jeton(),
            projet_a: projet_a.id,
            projet_b: projet_b.id,
            plan_a: plan_a.id,
            plan_b: plan_b.id,
            plan_has: plan_has.id,
            taches_a,
            taches_has,
        }
    }

    fn ids(body: &Value) -> Vec<Value> {
        body["data"]
            .as_array()
            .expect("data est un tableau")
            .iter()
            .map(|row| row["id"].clone())
            .collect()
    }

    #[tokio::test]
    async fn refus_sans_jwt_et_sans_configuration_auth_avant_tout_appel_store() {
        // Auth configurée, pas de JWT : 401 de PO, pas le 403 « deny-abstain » de This.
        let b = banc(Some(test_auth_config())).await;
        let (status, _, headers) = appel(&b.app, &url(b.projet_a, Some(b.plan_a), ""), None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert!(
            headers.get("x-this-rs-authz").is_none(),
            "c'est PO qui refuse, pas This"
        );
        let (status, _, _) = appel(
            &b.app,
            &url(b.projet_a, Some(b.plan_a), ""),
            Some("pas-un-jwt"),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "jeton invalide");
        assert_eq!(b.appels(), 0, "aucun appel store sans authentification");

        // Pas d'auth configurée : refus explicite, JWT ou non.
        let b = banc(None).await;
        let (status, body, _) = appel(&b.app, &url(b.projet_a, Some(b.plan_a), ""), None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{body}");
        assert!(
            body.to_string().contains("n'est pas configurée"),
            "le refus est nommé : {body}"
        );
        let (status, _, _) =
            appel(&b.app, &url(b.projet_a, Some(b.plan_a), ""), Some(&b.jeton)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "même avec un jeton signé");
        assert_eq!(b.appels(), 0);
    }

    #[tokio::test]
    async fn requetes_invalides_refusees_avant_tout_appel_store() {
        let b = banc(Some(test_auth_config())).await;
        let autre = Uuid::new_v4();
        // Le troisième membre est le code EXACT attendu, quand il est connu. On n'accepte
        // jamais « un 4xx » : un 404 de plan inconnu, un 403 ou un 500 ne doivent pas passer
        // pour un refus de requête.
        let invalides: Vec<(String, &str, Option<&str>)> = vec![
            (url(b.projet_a, None, ""), "aucun filtre", None),
            (
                url(b.projet_a, Some(b.plan_a), "&sort=status"),
                "tri non porté (status)",
                Some(codes::QUERY_FIELD_NOT_SORTABLE),
            ),
            (
                url(b.projet_a, Some(b.plan_a), "&sort=name"),
                "tri hérité surchargé (name)",
                Some(codes::QUERY_FIELD_NOT_SORTABLE),
            ),
            (
                url(b.projet_a, Some(b.plan_a), "&sort=title"),
                "tri non porté (title)",
                Some(codes::QUERY_FIELD_NOT_SORTABLE),
            ),
            (
                format!(
                    "{THIS_MOUNT_PREFIX}/projects/{}/tasks?filter=%7B%22id%22%3A%22{autre}%22%7D",
                    b.projet_a
                ),
                "filtre résiduel (id)",
                Some(codes::QUERY_FIELD_NOT_FILTERABLE),
            ),
            (
                // L'oracle du filtre COMPOSÉ : le schéma resserré refuse `id` AVANT que
                // `extraire_plan` ne voie un filtre composé. C'est l'ordre réel : le code est
                // donc celui du schéma, pas le message « aucun filtre composé ».
                format!(
                    "{THIS_MOUNT_PREFIX}/projects/{}/tasks?filter=%7B%22plan%22%3A%22{}%22%2C%22id%22%3A%22{autre}%22%7D",
                    b.projet_a, b.plan_a
                ),
                "filtre composé (plan + id)",
                Some(codes::QUERY_FIELD_NOT_FILTERABLE),
            ),
            (
                format!(
                    "{THIS_MOUNT_PREFIX}/projects/{}/tasks?filter=%7B%22plan%22%3A%22pas-un-uuid%22%7D",
                    b.projet_a
                ),
                "plan non UUID",
                None,
            ),
            (
                url(b.projet_a, Some(b.plan_a), "&limit=abc"),
                "limite non numérique",
                None,
            ),
            (
                format!(
                    "{THIS_MOUNT_PREFIX}/projects/pas-un-uuid/tasks?filter={}",
                    filtre_plan(b.plan_a)
                ),
                "projet non UUID",
                None,
            ),
        ];
        for (uri, quoi, code) in invalides {
            let (status, body, _) = appel(&b.app, &uri, Some(&b.jeton)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{quoi} : {body}");
            if let Some(attendu) = code {
                assert_eq!(body["code"], json!(attendu), "{quoi} : {body}");
            }
        }
        assert_eq!(
            b.appels(),
            0,
            "une requête refusée n'atteint jamais le store"
        );
    }

    #[tokio::test]
    async fn parent_absent_ou_couple_projet_plan_incoherent_rend_404_apres_un_seul_appel() {
        let b = banc(Some(test_auth_config())).await;
        let cas = [
            (
                url(b.projet_a, Some(b.plan_b), ""),
                "plan B demandé sous le projet A",
            ),
            (
                url(b.projet_b, Some(b.plan_a), ""),
                "plan A demandé sous le projet B",
            ),
            (url(Uuid::new_v4(), Some(b.plan_a), ""), "projet absent"),
            (url(b.projet_a, Some(Uuid::new_v4()), ""), "plan absent"),
            (
                url(b.projet_b, Some(b.plan_has), ""),
                "HAS_PLAN vers A, demandé sous B",
            ),
        ];
        for (i, (uri, quoi)) in cas.iter().enumerate() {
            let (status, body, _) = appel(&b.app, uri, Some(&b.jeton)).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{quoi} : {body}");
            assert_eq!(body["code"], codes::ENTITY_NOT_FOUND, "{quoi} : {body}");
            assert_eq!(
                b.appels(),
                i + 1,
                "{quoi} : exactement un appel scopé, répondu invisible"
            );
        }
    }

    #[tokio::test]
    async fn un_meme_jwt_lit_deux_projets_mais_jamais_hors_du_plan_demande() {
        let b = banc(Some(test_auth_config())).await;
        let (status, body, _) =
            appel(&b.app, &url(b.projet_a, Some(b.plan_a), ""), Some(&b.jeton)).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["pagination"]["total"], json!(5));
        assert!(
            body["data"]
                .as_array()
                .unwrap()
                .iter()
                .all(|row| row["plan"] == json!(b.plan_a)),
            "chaque ligne porte le plan demandé : {body}"
        );
        let (status, body, _) =
            appel(&b.app, &url(b.projet_b, Some(b.plan_b), ""), Some(&b.jeton)).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["pagination"]["total"], json!(1));
        assert!(body["data"][0]["plan"] == json!(b.plan_b));
        // Le même jeton, les couples croisés : 404, jamais un 403 de droit projet inventé.
        for uri in [
            url(b.projet_a, Some(b.plan_b), ""),
            url(b.projet_b, Some(b.plan_a), ""),
        ] {
            let (status, _, _) = appel(&b.app, &uri, Some(&b.jeton)).await;
            assert_eq!(status, StatusCode::NOT_FOUND);
        }
        assert_eq!(b.appels(), 4);
    }

    #[tokio::test]
    async fn has_plan_seul_suffit_et_les_egalites_se_departagent_par_id() {
        let b = banc(Some(test_auth_config())).await;
        // Tri EXPLICITE : `-priority` seul. L'égalité (7 et 7) n'est donc départagée que par
        // `id` ASC, alors que l'ordre d'insertion est décroissant et que `created_at` va dans
        // l'autre sens.
        let (status, body, _) = appel(
            &b.app,
            &url(b.projet_a, Some(b.plan_has), "&sort=-priority"),
            Some(&b.jeton),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["pagination"]["total"], json!(2));
        assert_eq!(
            ids(&body),
            b.taches_has.iter().map(|id| json!(id)).collect::<Vec<_>>(),
            "sous `-priority`, l'égalité se départage par `id` ASC"
        );
        // Contre-épreuve : sans `sort`, l'ordre historique commence par `created_at` et rend
        // l'INVERSE. Le témoin distingue donc bien les deux tris — il ne lit pas l'ordre
        // d'insertion, ni un tri par défaut déguisé.
        let (status, body, _) = appel(
            &b.app,
            &url(b.projet_a, Some(b.plan_has), ""),
            Some(&b.jeton),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(
            ids(&body),
            b.taches_has
                .iter()
                .rev()
                .map(|id| json!(id))
                .collect::<Vec<_>>(),
            "sans `sort`, `created_at` ASC passe avant `id`"
        );
        assert_eq!(b.appels(), 2);
    }

    #[tokio::test]
    async fn page_total_et_ordre_sont_ceux_du_port_ligne_a_ligne() {
        let b = banc(Some(test_auth_config())).await;
        let (status, body, _) = appel(
            &b.app,
            &url(b.projet_a, Some(b.plan_a), "&sort=-priority&limit=2&page=2"),
            Some(&b.jeton),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(
            body["pagination"],
            json!({ "page": 2, "limit": 2, "total": 5, "total_pages": 3 })
        );
        let id_de = |p: i32| json!(b.taches_a.iter().find(|(q, _)| *q == p).unwrap().1);
        assert_eq!(
            ids(&body),
            vec![id_de(3), id_de(2)],
            "-priority, 2e page de 2 : 3 puis 2"
        );

        // La même page, demandée directement au port DU BANC (le mock global, lui, ne porte
        // pas `list_plan_tasks_scoped`) : identique ligne à ligne.
        let tri = TriTaches {
            cles: vec![(ChampTri::Priorite, SensTri::Desc)],
        };
        let port = LecteurBanc::neuf(b.graph.clone());
        let (page, total) = port
            .lire_taches_scopees(b.projet_a, b.plan_a, tri, 2, 2)
            .await
            .unwrap()
            .expect("visible");
        assert_eq!(total, 5);
        assert_eq!(
            page.iter().map(|t| json!(t.id)).collect::<Vec<_>>(),
            ids(&body)
        );
        assert_eq!(b.appels(), 1, "un seul appel scopé pour la page 200");
    }

    #[tokio::test]
    async fn normalisation_de_g_list_page_zero_vaut_un_et_la_limite_est_bornee_a_cent() {
        let b = banc(Some(test_auth_config())).await;
        let (status, body, _) = appel(
            &b.app,
            &url(b.projet_a, Some(b.plan_a), "&page=0&limit=2"),
            Some(&b.jeton),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["pagination"]["page"], json!(1), "page 0 → 1 : {body}");
        assert_eq!(ids(&body).len(), 2);

        let (status, body, _) = appel(
            &b.app,
            &url(b.projet_a, Some(b.plan_a), "&limit=500"),
            Some(&b.jeton),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(
            body["pagination"]["limit"],
            json!(100),
            "limit > 100 → 100 : {body}"
        );
        assert_eq!(body["pagination"]["total_pages"], json!(1));
        assert_eq!(ids(&body).len(), 5);
        assert_eq!(b.appels(), 2);
    }

    /// Les deux features ensemble : le vrai composeur et le vrai lecteur du store, sur une base Obrain fermée
    /// puis rouverte. Un plan n'a que ses tâches, pas celles de l'autre plan du projet, dans l'ordre demandé et
    /// non dans celui où elles ont été écrites, page après page. Un couple qui ne va pas ensemble est
    /// introuvable, et personne ne lit sans jeton.
    #[cfg(feature = "obrain-backend")]
    #[tokio::test]
    async fn les_taches_d_un_plan_se_lisent_sur_obrain() {
        use crate::obrain::{Creation, ObrainGraphStore};
        let dossier = tempfile::tempdir().unwrap();
        let ouvrir = |creation| {
            let base = dossier.path().join("base");
            tokio::task::spawn_blocking(move || ObrainGraphStore::open(base, creation).unwrap())
        };
        let store = ouvrir(Creation::Permise).await.unwrap();
        let mut attendus = Vec::new();
        for nom in ["Projet A", "Projet B"] {
            let projet = test_project_named(nom);
            store.create_project(&projet).await.unwrap();
            for titre in [format!("{nom}, un"), format!("{nom}, deux")] {
                let moi = "banc".to_string();
                let plan = PlanNode::new_for_project(titre, moi.clone(), moi, 1, projet.id);
                store.create_plan(&plan).await.unwrap();
                let mut taches = std::collections::BTreeMap::new();
                for priorite in [2, 5, 1, 4, 3] {
                    let mut tache = test_task();
                    tache.priority = Some(priorite);
                    store.create_task(plan.id, &tache).await.unwrap();
                    taches.insert(priorite, json!(tache.id));
                }
                attendus.push((projet.id, plan.id, taches.into_values().collect::<Vec<_>>()));
            }
        }
        store.close().await.unwrap();
        drop(store);

        let store = Arc::new(ouvrir(Creation::Interdite).await.unwrap());
        let po = etat_po(Some(test_auth_config()), store).await;
        let app = mount_if_enabled_with_state(routeur_po_de_forme(), true, &po);
        let jeton = jeton();
        for (projet, plan, montantes) in &attendus {
            let descendantes: Vec<_> = montantes.iter().rev().cloned().collect();
            for (tri, taches) in [("priority", montantes), ("-priority", &descendantes)] {
                for (page, attendues) in taches.chunks(2).enumerate() {
                    let demande = format!("&sort={tri}&limit=2&page={}", page + 1);
                    let uri = url(*projet, Some(*plan), &demande);
                    let (status, body, _) = appel(&app, &uri, Some(&jeton)).await;
                    assert_eq!(status, StatusCode::OK, "{body}");
                    assert_eq!(ids(&body), attendues, "{demande}");
                    assert_eq!(body["pagination"]["total"], json!(5));
                    assert_eq!(body["pagination"]["total_pages"], json!(3));
                    let lignes = body["data"].as_array().unwrap();
                    assert!(lignes.iter().all(|ligne| ligne["plan"] == json!(plan)));
                    let (status, body, _) = appel(&app, &uri, None).await;
                    assert_eq!(status, StatusCode::UNAUTHORIZED, "{body}");
                }
            }
        }
        let [(projet_a, plan_a, _), _, (projet_b, plan_b, _), _] = &attendus[..] else {
            unreachable!("deux projets, deux plans chacun");
        };
        for (projet, plan) in [(projet_a, plan_b), (projet_b, plan_a)] {
            let uri = url(*projet, Some(*plan), "");
            let (status, body, _) = appel(&app, &uri, Some(&jeton)).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
        }
    }

    /// Le VRAI composeur (`mount_if_enabled_with_state`) : l'arbre This du pin ET la route PO
    /// vivent sous `/_framework` ; éteint, rien ne change.
    #[tokio::test]
    async fn le_vrai_composeur_monte_la_route_a_cote_de_la_sante_this() {
        let b = banc(Some(test_auth_config())).await;
        let po = etat_po(Some(test_auth_config()), b.graph.clone()).await;
        let off = mount_if_enabled_with_state(routeur_po_de_forme(), false, &po);
        let (status, body, _) =
            appel(&off, &url(b.projet_a, Some(b.plan_a), ""), Some(&b.jeton)).await;
        assert_eq!(status, StatusCode::OK);
        assert!(
            body.to_string().contains(SPA),
            "éteint : le repli SPA, comme avant"
        );

        // Le MÊME composeur que la production, avec le lecteur du banc injecté : le mock
        // global ne porte pas la lecture scopée, et le banc ne la lui demande pas.
        let on =
            mount_if_enabled_with_lecteur(routeur_po_de_forme(), true, &po, b.compteur.clone());
        let (status, body, _) = appel(&on, &format!("{THIS_MOUNT_PREFIX}/health"), None).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "la santé This répond toujours : {body}"
        );
        let (status, body, _) =
            appel(&on, &url(b.projet_a, Some(b.plan_a), ""), Some(&b.jeton)).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(
            body["pagination"]["total"],
            json!(5),
            "le store réel de l'état est lu"
        );
        let (status, _, headers) = appel(&on, &url(b.projet_a, Some(b.plan_a), ""), None).await;
        assert_eq!(
            status,
            StatusCode::UNAUTHORIZED,
            "401 de PO, pas 403 de This"
        );
        assert!(headers.get("x-this-rs-authz").is_none());
        let (status, body, _) = appel(&on, &format!("{THIS_MOUNT_PREFIX}/inconnu"), None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(
            !body.to_string().contains(SPA),
            "le repli du sous-arbre reste celui de This"
        );
    }
}
