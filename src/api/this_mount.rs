//! Montage du framework This à côté d'Axum — lot **T01** (`O-THISRS-1`).
//!
//! # Une seule décision, à un seul endroit
//!
//! Un routeur Axum déjà composé reçoit, ou ne reçoit pas, l'arbre This entier
//! sous un préfixe distinct. Le routeur de PO n'est jamais réécrit : la couture
//! tient en un appel dans [`super::routes::create_router_with_gate`], placé
//! **avant** `attach_frontend` pour que le repli SPA ne puisse pas répondre à la
//! place d'un chemin du sous-arbre.
//!
//! # Désactivé par défaut, deux fois
//!
//! 1. **À la compilation** : sans la feature `this-mount`, [`build_this_subtree`] rend
//!    une erreur nommée. Le cadre lui-même est toujours là : les domaines de
//!    `src/modules/` en sont des modules, sous `/api` et les couches de PO, sans ce montage.
//! 2. **À l'exécution** : avec la feature, rien n'est monté tant que
//!    `PO_THIS_MOUNT=1` n'est pas posé.
//!
//! # `/_this` n'est pas à nous
//!
//! `this-rs` sert déjà `/_this` (descripteurs, schéma, OpenAPI —
//! `src/server/exposure/descriptor.rs:35` au pin compilé). On monte donc l'arbre
//! **entier** sous un préfixe distinct : `/_this` reste, à l'intérieur, la
//! propriété du framework.
//!
//! C'est aussi pourquoi `merge` est exclu : la surface REST de This porte
//! `/health`, des routes d'entités et des routes de liens
//! (`RestExposure::build_router`), qui entreraient en collision avec celles de
//! PO. `nest` garde l'arbre This dans son sous-arbre.
//!
//! # La preuve de santé, et rien d'autre
//!
//! This arme son autorisation par défaut (`authorize: true`). Le garde-fou
//! `fence_writes`, lui, n'est armé **que** sous la feature `obrain` avec un
//! store (builder.rs:1230-1240 au pin) : le montage T01 est in-memory, sans
//! garde d'écriture. `POST /health → 405` prouve la méthode du probe, pas la
//! garde de toutes les écritures. La **seule** route publique
//! garantie est [`THIS_HEALTH_PATH`] (`GET /health` → `{"status":"ok"}`).
//!
//! **Rectification (relue au pin 99e58ed4).** Le catalogue vide supprime les routes
//! d'**entité**, pas les routes de **lien** : `RestExposure::build_router` monte
//! toujours `build_link_routes` (`src/server/router.rs`), qui enregistre, même sans
//! entité, `POST /{entity_type}/{entity_id}/{route_name}` (`create_linked_entity`) et
//! `POST|PUT|DELETE /{source_type}/{source_id}/{route_name}/{target_id}`
//! (`create_link`, `update_link`, `delete_link`). Ces routes **existent donc** dans le
//! sous-arbre. Ce qui empêche une écriture n'est pas leur absence : c'est la couche
//! d'autorisation de This, **armée par défaut** (`authorize: true`), où « l'abstention
//! est un refus » hors des chemins déclarés publics (`/health`, `/healthz`, `/auth/`) —
//! 403, en-tête `x-this-rs-authz: deny-abstain`
//! (`server/middleware/authorization.rs`, `authorization_middleware`, branche
//! `Decision::Abstain`). Un chemin dont le premier segment n'est le pluriel d'aucune
//! entité enregistrée s'abstient. Désarmer cette couche
//! (`ServerBuilder::without_authorization`) rouvrirait ces routes sur un store
//! in-memory. La preuve tient donc sur : santé publique 200, écriture de santé 405
//! (la méthode du probe seulement), **écritures de lien 403 sans aucun lien créé**
//! (`link_writes_under_the_mount_are_refused_by_this_authorization_and_write_nothing`,
//! feature ON), inconnu 404 sans repli SPA.
//!
//! # Porte avant T02 — l'ordre des couches
//!
//! `create_router_with_gate` applique ses couches (garde de lecture seule,
//! `TraceLayer`, CORS) **puis** `with_state`, et le `nest` arrive **après**. Le
//! sous-arbre This n'hérite donc **pas** de la garde de lecture seule de PO, de
//! la trace ni du CORS. C'est voulu pour ce lot : le catalogue est vide, il n'y
//! a rien à écrire, et This arme `authorize` (son `fence_writes` n'est armé
//! que sous `obrain` avec store, absent ici).
//! **Avant que T02 branche un store métier**, cet ordre doit être revu : un
//! chemin d'écriture dans le sous-arbre exigerait la trace et la garde PO, ou
//! une décision explicite qu'il n'en a pas besoin. Porte inscrite ici, pas
//! supposée.
//!
//! **Ce que T02 devra brancher, explicitement** — rien de ceci n'est hérité
//! automatiquement par les routes métier du nouveau sous-arbre :
//! - le **principal PO** (l'identité de l'appelant, aujourd'hui portée par la couche
//!   d'authentification de PO) : This ne le voit pas, son mappage d'identité reste à
//!   fournir (`with_principal_mapping_shared`) ;
//! - le **scope** et les politiques `auth:` des routes métier (sans politique
//!   déclarée, l'abstention reste un refus) ;
//! - la **garde d'écriture** : celle de PO (`ReadOnlyGate`) ne s'applique pas ici
//!   (constat : garde levée, écriture PO 503, santé This 200), et `fence_writes` de This
//!   n'est armé que sous `obrain` avec un store ;
//! - le **CORS** et la **trace** de PO, posés avant le `nest`.
//!
//! # Ce que ce module ne fait pas, volontairement
//!
//! - aucune route historique déplacée ; aucune règle d'autorisation touchée :
//!   This garde `authorize: true` et son propre `LinkService` ;
//! - aucun état de domaine PO injecté dans `ServerHost` — c'est **T02** (vertical
//!   Plan) qui branche un store. Ici **aucun module This n'est enregistré** : le
//!   `InMemoryLinkService` satisfait le constructeur et ne stocke rien ;
//! - aucune bascule : `PO_THIS_MOUNT` est le seul interrupteur.
//!
//! # T02.5a — la première route métier, et ce qu'elle emprunte à la porte ci-dessus
//!
//! [`route_projet`] ajoute **une** route PO au sous-arbre, par `merge` APRÈS
//! `ServerBuilder::build` : `GET /_framework/projects/{project_id}/tasks`. Elle n'enregistre
//! **aucun** module This (pas de `register_module`, pas de catalogue descriptor-only, pas de
//! `EntityCreator` artificiel) : au pin compilé, `EntityFetcher::list_query` ne reçoit pas
//! l'appelant et l'enregistrement descriptor-only exige un store pour les cinq entités.
//! La route porte donc **sa propre** couche `require_auth` PO (le `nest` est hors de la
//! couche `protected`), et un refus explicite si `auth_config` est `None` (dans ce mode,
//! `require_auth` seul laisserait passer l'anonyme). Lecture seule : la garde d'écriture
//! PO n'a rien à garder ici. Trace et CORS restent ceux de la porte (non hérités).
//!
//! # T02.5b — le catalogue, et la porte mise en commun
//!
//! Deuxième route métier du sous-arbre : `GET /_framework/catalogue/plan`, portée par
//! [`catalogue`]. Elle publie la **projection** du descripteur du module Plan — `task` et
//! `plan` (référence), la vue liste, les dix politiques standard explicites — et rien de ce
//! que PO ne sert. Le schéma qui valide la lecture et celui que le catalogue implique
//! sortent de la **même** projection : `build_this_subtree_with_po_routes` l'appelle une
//! fois et la passe aux deux routeurs.
//!
//! Les deux couches d'authentification ne sont plus recopiées : elles vivent dans
//! [`auth_sous_arbre::couches_d1`], et toute route ajoutée au sous-arbre doit passer par
//! là. Une projection invalide (référence orpheline, forme refusée) fait échouer le
//! montage — fail-closed : le sous-arbre n'est pas monté, et le journal dit pourquoi.
//! Ce que ce lot ne fait pas : aucun `/_this` publié, aucun OpenAPI, aucun rendu de vue
//! (`this-ui` reçoit un `Snapshot` de l'hôte et ne charge aucune ligne lui-même).

use axum::Router;

use super::handlers::OrchestratorState;

/// T02.5a — la route PO `GET /projects/{project_id}/tasks` du sous-arbre (contrat D1).
#[cfg(feature = "this-mount")]
pub mod route_projet;

/// T02.5b — le catalogue du montage : la projection du descripteur du module Plan, publiée
/// par `GET /catalogue/plan`. Même porte D1 que la lecture, même projection pour son schéma.
#[cfg(feature = "this-mount")]
pub mod catalogue;

/// Les deux couches d'authentification du sous-arbre, partagées par toutes ses routes
/// métier : une route ajoutée demain hérite de la même porte au lieu de la recopier.
#[cfg(feature = "this-mount")]
pub(crate) mod auth_sous_arbre;

/// Préfixe de l'arbre This. **Distinct de `/_this`**, qui appartient au framework.
pub const THIS_MOUNT_PREFIX: &str = "/_framework";

/// La route de santé publique de This, relative à l'arbre : elle devient
/// `/_framework/health`. C'est la seule route de preuve de ce lot.
pub const THIS_HEALTH_PATH: &str = "/health";

/// Interrupteur d'exécution. Absent ⇒ rien n'est monté.
pub const THIS_MOUNT_ENV: &str = "PO_THIS_MOUNT";

/// Le rev de `this-rs` que cette couture compile — le plus petit rev du vertical
/// (porte `this-module-plan` et `this-module-sdk`, T02). Même valeur que
/// `pins.toml` et que la dépendance de `Cargo.toml` ; un test le vérifie.
pub const THIS_PIN: &str = "4638d3d8cd03e3dc30ef9a863713d07e637c6e8b";

/// Lecture de l'interrupteur, **pure** : testable sans muter l'environnement.
pub fn enabled_from(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "true" | "yes"))
}

/// L'interrupteur tel que le processus le voit.
pub fn enabled() -> bool {
    enabled_from(std::env::var(THIS_MOUNT_ENV).ok().as_deref())
}

/// La décision de montage, **pure** elle aussi : elle ne lit ni l'environnement
/// ni le disque, donc elle se teste sans effet de bord.
pub fn mount_if(router: Router, enabled: bool, subtree: Option<Router>) -> Router {
    match (enabled, subtree) {
        (true, Some(subtree)) => router.nest(THIS_MOUNT_PREFIX, subtree),
        _ => router,
    }
}

/// Un chemin inconnu **dans** le sous-arbre rend 404, et ne remonte pas au repli
/// SPA de PO. C'est la garantie que le montage ne change pas la surface.
///
/// Compilée seulement là où elle sert : avec la feature (montage réel) ou en test
/// (sous-arbre de forme). Sans la feature, elle serait du code mort — et la CI
/// refuse un avertissement.
#[cfg(any(feature = "this-mount", test))]
async fn not_found_in_this_subtree() -> impl axum::response::IntoResponse {
    (
        axum::http::StatusCode::NOT_FOUND,
        "not found in the this subtree",
    )
}

/// Construit l'arbre This au pin compilé.
///
/// Aucun module n'est enregistré : le catalogue est vide, donc This ne sert que
/// sa propre surface — `/_this/...`, la santé `/health` et `/healthz`, et les
/// routes de **lien** génériques (sans données). Aucune route d'entité métier.
/// Les routes de lien en écriture (POST, PUT, DELETE) **existent** mais sont
/// refusées par l'autorisation de This (voir la rectification en tête de module).
#[cfg(feature = "this-mount")]
pub fn build_this_subtree() -> Result<Router, String> {
    build_this_subtree_over(this::prelude::InMemoryLinkService::new())
}

/// Même construction, avec le service de liens **fourni** : c'est ce qui permet à un
/// test d'observer, sur le même magasin partagé (`InMemoryLinkService` est `Clone` et
/// partage son état), qu'aucun lien n'a été écrit. Aucun changement de comportement
/// pour [`build_this_subtree`].
#[cfg(feature = "this-mount")]
fn build_this_subtree_over(links: this::prelude::InMemoryLinkService) -> Result<Router, String> {
    use this::prelude::ServerBuilder;
    ServerBuilder::new()
        .with_link_service(links)
        .build()
        .map(|router| router.fallback(not_found_in_this_subtree))
        .map_err(|e| format!("this-rs: ServerBuilder::build a échoué : {e}"))
}

/// Sans la feature, l'API n'existe pas : on le dit par son nom.
#[cfg(not(feature = "this-mount"))]
pub fn build_this_subtree() -> Result<Router, String> {
    Err(format!(
        "montage This non compilé : activer la feature `this-mount` (pin this-rs {THIS_PIN})"
    ))
}

/// Le point d'entrée unique, appelé par `create_router_with_gate` : il lit
/// l'interrupteur d'environnement et délègue à [`mount_if_enabled_with`].
pub fn mount_if_enabled(router: Router) -> Router {
    mount_if_enabled_with(router, enabled())
}

/// Comme [`mount_if_enabled`], mais le drapeau est fourni par l'appelant — c'est
/// le point d'injection qui rend le composeur réel testable **sans** écrire une
/// variable d'environnement globale (une course en test parallèle).
///
/// Éteint, il rend le routeur **tel quel**. Allumé mais non compilable, il rend
/// le routeur tel quel en le disant : un montage impossible ne doit jamais
/// empêcher PO de servir.
pub fn mount_if_enabled_with(router: Router, enabled: bool) -> Router {
    if !enabled {
        return router;
    }
    match build_this_subtree() {
        Ok(subtree) => {
            tracing::info!(
                prefix = THIS_MOUNT_PREFIX,
                pin = THIS_PIN,
                "montage This activé"
            );
            mount_if(router, true, Some(subtree))
        }
        Err(why) => {
            tracing::warn!(
                %why,
                "montage This demandé mais impossible ; routeur PO inchangé"
            );
            router
        }
    }
}

/// Le composeur réel (`create_router_with_gate_configured`) passe par ici : comme
/// [`mount_if_enabled_with`], plus la route PO de [`route_projet`] dans le même sous-arbre,
/// branchée sur le store de `state`. Éteint, le routeur est rendu **tel quel** ; allumé mais
/// non compilable (ou route non constructible), il est rendu tel quel en le disant.
pub fn mount_if_enabled_with_state(
    router: Router,
    enabled: bool,
    state: &OrchestratorState,
) -> Router {
    mount_if_enabled_with_state_impl(router, enabled, state)
}

/// Le lecteur du sous-arbre selon la feature : le store de `state` quand `this-mount` est
/// compilé ; sinon le montage T01 d'avant, qui n'a aucune route PO (donc aucun lecteur).
#[cfg(feature = "this-mount")]
fn mount_if_enabled_with_state_impl(
    router: Router,
    enabled: bool,
    state: &OrchestratorState,
) -> Router {
    mount_if_enabled_with_lecteur(
        router,
        enabled,
        state,
        route_projet::lecteur_du_store(state),
    )
}

#[cfg(not(feature = "this-mount"))]
fn mount_if_enabled_with_state_impl(
    router: Router,
    enabled: bool,
    state: &OrchestratorState,
) -> Router {
    let _ = state;
    mount_if_enabled_with(router, enabled)
}

/// Le MÊME montage, avec le lecteur **injecté** : c'est le point d'injection du banc HTTP
/// (`route_projet::tests`), qui compte les appels et rend la page du port SANS que le
/// `MockGraphStore` global porte `list_plan_tasks_scoped` — son défaut `Err(non porté)` est
/// le témoin de `t02_port_scoped_ouvert` et de `t02_queryschema_tri`. Un seul chemin de
/// composition, aucune variante de production.
#[cfg(feature = "this-mount")]
pub fn mount_if_enabled_with_lecteur(
    router: Router,
    enabled: bool,
    state: &OrchestratorState,
    lecteur: std::sync::Arc<dyn crate::api::this_task_descripteur::LectureTachesScopee>,
) -> Router {
    if !enabled {
        return router;
    }
    match build_this_subtree_with_po_routes(state, lecteur) {
        Ok(subtree) => {
            tracing::info!(
                prefix = THIS_MOUNT_PREFIX,
                pin = THIS_PIN,
                "montage This activé (routes PO projects/{{project_id}}/tasks et catalogue/plan)"
            );
            mount_if(router, true, Some(subtree))
        }
        Err(why) => {
            tracing::warn!(
                %why,
                "montage This demandé mais impossible ; routeur PO inchangé"
            );
            router
        }
    }
}

/// L'arbre This du pin, puis la route PO par `merge` : les couches de This (autorisation,
/// `fence_writes`) ne s'appliquent qu'aux routes déjà présentes au `build`, donc **pas** à
/// la route PO, qui porte les siennes (voir [`route_projet`]). Le repli 404 du sous-arbre
/// reste celui de This (un seul `fallback` entre les deux routeurs).
#[cfg(feature = "this-mount")]
fn build_this_subtree_with_po_routes(
    state: &OrchestratorState,
    lecteur: std::sync::Arc<dyn crate::api::this_task_descripteur::LectureTachesScopee>,
) -> Result<Router, String> {
    let this = build_this_subtree()?;
    // UN seul appel au manifeste pour les deux routes : le schéma de validation de la
    // lecture et le document du catalogue sortent de la MÊME projection, donc ne peuvent
    // pas diverger. Une projection invalide fait échouer le montage ici (fail-closed).
    let projection = std::sync::Arc::new(catalogue::Projection::construire()?);
    let taches = route_projet::routeur_avec(state.clone(), lecteur, projection.schema())?;
    let catalogue_po = catalogue::routeur(state.clone(), projection);
    Ok(this.merge(taches).merge(catalogue_po))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Method, Request, StatusCode};
    use axum::routing::{get, post};
    use tower::ServiceExt; // oneshot

    const SPA_MARKER: &str = "<html>spa</html>";

    /// Un routeur qui a la **forme** de celui de PO : un `/mcp` opt-in monté, un
    /// `/ws/events`, et le repli SPA qui répond 200 en HTML à tout le reste.
    fn po_shaped_router() -> Router {
        Router::new()
            .route("/mcp", post(|| async { "mcp-po" }))
            .route("/ws/events", get(|| async { "ws-po" }))
            .fallback(|| async { ([("content-type", "text/html")], SPA_MARKER) })
    }

    /// Un sous-arbre de la forme de celui que `build_this_subtree` rend : la
    /// santé publique en GET, et un 404 interne qui ne remonte pas au SPA.
    fn this_shaped_subtree() -> Router {
        Router::new()
            .route(THIS_HEALTH_PATH, get(|| async { "{\"status\":\"ok\"}" }))
            .fallback(not_found_in_this_subtree)
    }

    async fn call(app: Router, method: Method, uri: &str) -> (StatusCode, String) {
        let req = Request::builder()
            .method(method)
            .uri(uri)
            .body(Body::empty())
            .expect("requête");
        let resp = app.oneshot(req).await.expect("le routeur répond");
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
            .await
            .expect("corps");
        (status, String::from_utf8_lossy(&bytes).into_owned())
    }

    #[test]
    fn the_mount_is_off_unless_explicitly_asked_for() {
        assert!(!enabled_from(None), "absent ⇒ éteint");
        assert!(!enabled_from(Some("")), "vide ⇒ éteint");
        assert!(!enabled_from(Some("0")), "0 ⇒ éteint");
        assert!(!enabled_from(Some("non")), "toute autre valeur ⇒ éteint");
        assert!(enabled_from(Some("1")));
        assert!(enabled_from(Some(" true ")), "les espaces sont ignorés");
        assert!(enabled_from(Some("yes")));
    }

    #[tokio::test]
    async fn an_off_mount_leaves_the_router_identical() {
        // Éteint, `/_framework/health` n'existe pas : c'est le SPA qui répond,
        // exactement comme avant la couture.
        let (status, body) = call(
            mount_if(po_shaped_router(), false, None),
            Method::GET,
            "/_framework/health",
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(
            body.contains(SPA_MARKER),
            "le repli SPA est intact : {body}"
        );
    }

    #[tokio::test]
    async fn a_mounted_subtree_answers_its_public_health() {
        let app = mount_if(po_shaped_router(), true, Some(this_shaped_subtree()));
        let (status, body) = call(app, Method::GET, "/_framework/health").await;
        assert_eq!(status, StatusCode::OK);
        assert!(
            body.contains("\"status\":\"ok\""),
            "la santé publique répond : {body}"
        );
    }

    #[tokio::test]
    async fn an_unknown_route_in_the_this_subtree_is_404_and_not_the_spa() {
        let app = mount_if(po_shaped_router(), true, Some(this_shaped_subtree()));
        let (status, body) = call(app, Method::GET, "/_framework/inconnu").await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "un chemin inconnu du sous-arbre This rend 404"
        );
        assert!(
            !body.contains(SPA_MARKER),
            "il ne tombe PAS dans le repli SPA : {body}"
        );
    }

    #[tokio::test]
    async fn the_mount_does_not_claim_this_s_own_prefix() {
        // `/_this` appartient aux descripteurs du framework : monté ici, il reste
        // hors du sous-arbre, donc il n'est pas servi par PO.
        let app = mount_if(po_shaped_router(), true, Some(this_shaped_subtree()));
        let (status, body) = call(app, Method::GET, "/_this/descriptors").await;
        assert_eq!(status, StatusCode::OK, "le repli SPA répond, comme avant");
        assert!(body.contains(SPA_MARKER));
    }

    #[tokio::test]
    async fn mcp_and_ws_are_not_masked_by_the_mount() {
        // Invariant : la réponse avec le montage est identique à la réponse sans.
        let off = po_shaped_router();
        let (off_mcp_status, off_mcp) = call(off.clone(), Method::POST, "/mcp").await;
        let (off_ws_status, off_ws) = call(off, Method::GET, "/ws/events").await;

        let on = mount_if(po_shaped_router(), true, Some(this_shaped_subtree()));
        let (on_mcp_status, on_mcp) = call(on.clone(), Method::POST, "/mcp").await;
        let (on_ws_status, on_ws) = call(on, Method::GET, "/ws/events").await;

        assert_eq!(
            (off_mcp_status, off_mcp.as_str()),
            (on_mcp_status, on_mcp.as_str()),
            "POST /mcp est servi par PO, montage ou non"
        );
        assert_eq!(
            (off_ws_status, off_ws.as_str()),
            (on_ws_status, on_ws.as_str()),
            "GET /ws/events est servi par PO, montage ou non"
        );
        assert_eq!(on_mcp, "mcp-po");
        assert_eq!(on_ws, "ws-po");
    }

    /// Avec la feature, le pin compilé doit réellement construire un arbre : la
    /// **santé publique** répond 200, une écriture est refusée (405), et une route
    /// inconnue rend 404 sans repli SPA. C'est la preuve que le pin permet le
    /// montage — pas seulement que la couture existe.
    #[cfg(feature = "this-mount")]
    #[tokio::test]
    async fn the_compiled_pin_builds_a_this_subtree() {
        let subtree = build_this_subtree().expect("le pin 99e58ed4 doit construire un arbre");
        let app = mount_if(po_shaped_router(), true, Some(subtree));

        // vraie santé publique de this-rs
        let (status, body) = call(app.clone(), Method::GET, "/_framework/health").await;
        assert_eq!(
            status,
            StatusCode::OK,
            "la santé publique de this-rs répond"
        );
        assert!(
            body.contains("\"status\":\"ok\""),
            "corps de santé : {body}"
        );

        // la santé n'accepte que GET : ceci prouve la méthode du probe, PAS la
        // garde des écritures (les routes de lien en écriture existent et sont
        // refusées par l'autorisation : voir le test dédié)
        let (status, _) = call(app.clone(), Method::POST, "/_framework/health").await;
        assert_eq!(
            status,
            StatusCode::METHOD_NOT_ALLOWED,
            "la santé n'accepte que GET"
        );

        // route inconnue courte → 404, pas le repli SPA
        let (status, body) = call(app, Method::GET, "/_framework/inconnu").await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(!body.contains(SPA_MARKER), "pas de repli SPA : {body}");
    }

    /// **Écritures de lien sous le montage** : avec le pin compilé, les routes de lien
    /// en écriture EXISTENT (`create_linked_entity`, `create_link`, `update_link`,
    /// `delete_link`, `server/router.rs` au pin) et c'est l'autorisation de This qui les
    /// refuse — 403, `x-this-rs-authz: deny-abstain` — sans qu'aucun lien soit écrit.
    ///
    /// Les URL ont la **forme exacte** des routes enregistrées (UUID réels, 3 et 4
    /// segments) : un 403 ne peut donc pas venir d'une URL mal formée. Le témoin de
    /// contrôle l'établit : une forme qu'aucune route ne reconnaît rend le 404 du
    /// repli du sous-arbre, pas un 403.
    #[cfg(feature = "this-mount")]
    #[tokio::test]
    async fn link_writes_under_the_mount_are_refused_by_this_authorization_and_write_nothing() {
        use this::prelude::{InMemoryLinkService, LinkService};

        let links = InMemoryLinkService::new();
        let subtree = build_this_subtree_over(links.clone())
            .expect("le pin 99e58ed4 doit construire un arbre");
        let app = mount_if(po_shaped_router(), true, Some(subtree));

        async fn send(
            app: Router,
            method: Method,
            uri: &str,
        ) -> (StatusCode, Option<String>, String) {
            let req = Request::builder()
                .method(method)
                .uri(uri)
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .expect("requête");
            let resp = app.oneshot(req).await.expect("le routeur répond");
            let status = resp.status();
            let authz = resp
                .headers()
                .get("x-this-rs-authz")
                .and_then(|v| v.to_str().ok())
                .map(str::to_string);
            let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
                .await
                .expect("corps");
            (status, authz, String::from_utf8_lossy(&bytes).into_owned())
        }

        let (source, target) = (uuid::Uuid::new_v4(), uuid::Uuid::new_v4());
        let four = format!("/_framework/users/{source}/cars-owned/{target}");
        let three = format!("/_framework/users/{source}/cars-owned");
        let writes = [
            (Method::POST, four.clone()), // create_link
            (Method::PUT, four.clone()),  // update_link
            (Method::DELETE, four),       // delete_link
            (Method::POST, three),        // create_linked_entity
        ];
        for (method, uri) in writes {
            let (status, authz, body) = send(app.clone(), method.clone(), &uri).await;
            assert_eq!(
                status,
                StatusCode::FORBIDDEN,
                "{method} {uri} : refusé par l'autorisation de This, corps : {body}"
            );
            assert_eq!(
                authz.as_deref(),
                Some("deny-abstain"),
                "{method} {uri} : c'est bien la couche d'autorisation de This qui répond"
            );
            assert!(
                !body.contains(SPA_MARKER),
                "{method} {uri} : pas de repli SPA : {body}"
            );
        }

        // Non-mutation : le magasin partagé n'a reçu aucun lien.
        assert!(
            links.list().await.expect("liste").is_empty(),
            "aucune écriture de lien n'a abouti"
        );

        // Témoin de contrôle : une forme qu'aucune route ne reconnaît n'est PAS un 403 —
        // c'est le 404 du repli du sous-arbre. Le 403 ci-dessus vient donc bien d'une
        // route reconnue puis refusée, pas d'un chemin inconnu.
        let (status, authz, _) = send(app.clone(), Method::POST, "/_framework/inconnu").await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(authz, None, "le repli n'est pas la couche d'autorisation");

        // Contrôles PO inchangés : /mcp et /ws/events répondent comme sans montage.
        let (status, body) = call(app.clone(), Method::POST, "/mcp").await;
        assert_eq!((status, body.as_str()), (StatusCode::OK, "mcp-po"));
        let (status, body) = call(app, Method::GET, "/ws/events").await;
        assert_eq!((status, body.as_str()), (StatusCode::OK, "ws-po"));
    }

    /// **Unicité des révisions Cargo** : le rev de `this-rs` est déclaré une fois,
    /// et la constante, la dépendance de `Cargo.toml` et `pins.toml` disent la
    /// même chose. Trois sources, un seul rev — sinon le montage compile un
    /// framework et le pin en garde un autre.
    #[test]
    fn the_pin_is_unique_across_manifest_and_constant() {
        let manifest = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
            .expect("Cargo.toml lisible");
        let rev_in_dep = manifest
            .lines()
            .find(|l| l.trim_start().starts_with("this-rs = "))
            .and_then(|l| l.split("rev = \"").nth(1))
            .and_then(|s| s.split('"').next())
            .expect("this-rs doit déclarer un rev dans Cargo.toml");
        assert_eq!(rev_in_dep, THIS_PIN, "Cargo.toml et THIS_PIN divergent");

        let pins = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/pins.toml"))
            .expect("pins.toml lisible");
        let rev_in_pins = pins
            .lines()
            .skip_while(|l| !l.trim_start().starts_with("[repo.this]"))
            .skip(1)
            // `pins.toml` aligne ses `=` (`rev  = "…"`) : on ne présume pas l'espacement.
            .find(|l| {
                let l = l.trim_start();
                l.strip_prefix("rev")
                    .is_some_and(|rest| rest.trim_start().starts_with('='))
            })
            .and_then(|l| l.split('"').nth(1))
            .expect("pins.toml doit déclarer le rev du repo.this");
        assert_eq!(rev_in_pins, THIS_PIN, "pins.toml et THIS_PIN divergent");
    }
}
