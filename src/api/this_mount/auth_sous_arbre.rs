//! T02.5b — les DEUX couches d'authentification du sous-arbre This, en un seul endroit.
//!
//! Le contrat **D1** est le même pour toute route métier du sous-arbre. Sans `auth_config`,
//! un refus nommé en 401 — parce que `require_auth` seul injecterait un appelant anonyme et
//! laisserait passer la lecture. Avec, le JWT PO obligatoire : 401 sans jeton, 403 de la
//! politique globale (domaine refusé, jeton révoqué, jeton d'agent hors périmètre). Aucun
//! droit par projet n'est ajouté : PO n'en a pas, et une route n'en invente pas.
//!
//! Ce module existe pour qu'une route ajoutée demain hérite de la MÊME porte au lieu de
//! recopier deux couches qui divergeraient. Il ne porte aucune règle propre : il assemble
//! [`require_auth`] et le refus du mode sans authentification, dans l'ordre de la
//! production (le refus est la couche EXTERNE, il voit la requête d'abord).

use axum::extract::{Request, State};
use axum::middleware::{from_fn_with_state, Next};
use axum::response::{IntoResponse, Response};
use axum::Router;

use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::middleware::require_auth;

/// L'état de la couche « authentification PO configurée » : le serveur, et le refus nommé
/// de la route concernée — chaque route dit son nom, jamais un « unauthorized » anonyme.
#[derive(Clone)]
pub(crate) struct AuthConfiguree {
    po: OrchestratorState,
    refus: &'static str,
}

/// Sans `auth_config`, `require_auth` injecte des claims anonymes : cette couche refuse
/// avant lui, par son nom. C'est la seule chose qu'elle ajoute au middleware de PO.
async fn exiger_auth_configuree(
    State(s): State<AuthConfiguree>,
    req: Request,
    next: Next,
) -> Response {
    if s.po.auth_config.is_none() {
        return AppError::Unauthorized(s.refus.to_string()).into_response();
    }
    next.run(req).await
}

/// Les deux couches D1 sur un routeur qui porte DÉJÀ son état (`with_state` appliqué).
/// L'ordre reproduit exactement celui de la première route du sous-arbre : le refus du
/// mode sans authentification est posé en dernier, donc il est le plus externe.
pub(crate) fn couches_d1(router: Router, po: OrchestratorState, refus: &'static str) -> Router {
    router
        .layer(from_fn_with_state(po.clone(), require_auth))
        .layer(from_fn_with_state(
            AuthConfiguree { po, refus },
            exiger_auth_configuree,
        ))
}
