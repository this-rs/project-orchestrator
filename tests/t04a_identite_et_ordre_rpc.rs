//! T04a — témoin fictif de la frontière d'identité métier et d'ordre des messages.
//!
//! ## Ce que ce fichier prouve, et rien de plus
//!
//! 1. **Identité** — deux représentations fictives d'une MÊME personne (même
//!    `sub`, libellés synthétiques différents) franchissent la frontière et
//!    donnent le MÊME UUID métier ; deux personnes distinctes ne se confondent
//!    pas ; un `sub` qui n'est pas un UUID n'entre pas du tout.
//! 2. **Ordre** — deux messages JSON-RPC séquentiels traversent le même double
//!    de service dans l'ordre d'émission, et chaque `id` revient avec sa FORME
//!    d'origine (ici : nombre puis texte), jamais converti.
//!
//! ## Ce que ce fichier ne prouve PAS — et qu'il faut nommer
//!
//! Il prouve la RÈGLE, jamais le raccord. Aucun appel à un système
//! d'authentification, aucun service vivant, aucun jeton, aucun secret, aucune
//! écriture de registre, aucune activation d'autorisation, aucun raccord WAMI,
//! aucun flux WS/SSE, aucun rejeu ni curseur, aucun golden P02 nouveau. Les
//! entrées sont des `Claims` fictifs déjà authentifiés (`Claims::person`).
//!
//! `AuthUser::from_claims` est **privé** (`src/auth/extractor.rs:41`) : la
//! traduction `sub` texte → `Uuid` est donc REPRODUITE ici à l'identique
//! (`traduire`). Le témoin maintenu qui garde cette même règle côté production
//! est le module de tests du fichier lui-même
//! (`test_auth_user_from_valid_claims`, `test_auth_user_from_invalid_uuid`) :
//! si l'un bouge sans l'autre, c'est ce couple qu'il faut relire.
//!
//! ## Témoins maintenus RÉUTILISÉS (pas réécrits)
//!
//! - `src/mcp/protocol.rs` (module de tests) : `id` est un `serde_json::Value`
//!   opaque, éprouvé avec deux ids NUMÉRIQUES. Ici on ajoute la seule chose
//!   qu'il ne couvre pas : nombre puis texte dans une même trace, et le refus
//!   explicite de la conversion `1` → `"1"`.
//! - `src/auth/jwt.rs::Claims::person` : constructeur d'entrées fictives déjà
//!   authentifiées (c'est celui de la reprise de session).
//! - `src/auth/extractor.rs` (module de tests) : `sub` invalide refusé.
//! - This `src/core/auth/wami_bridge.rs` (module de tests) : le segment WAMI est
//!   DÉRIVÉ d'un UUID de tenant et jamais réutilisé. Conséquence pour ce
//!   raccord : un segment n'est pas une identité, donc rien à traduire au-delà
//!   de l'UUID.
//! - This `src/core/auth/wami_policy.rs::PrincipalDefinition` : un principal est
//!   indexé par `tenant: Uuid` + `user: Uuid`, explicitement « pas par les
//!   segments » : la clé d'identité est déjà un UUID des deux côtés.
//!
//! ## Matrice de correspondance (avant tout raccord T01/T02/H03/P02)
//!
//! | Sens | PO aujourd'hui | This aujourd'hui | Ce que le raccord doit tenir |
//! |---|---|---|---|
//! | Identité personne | `Claims.sub: String` → `AuthUser { user_id: Uuid, email, name }` (`src/auth/extractor.rs:25,41`) | `PrincipalDefinition { tenant: Uuid, user: Uuid }` (`src/core/auth/wami_policy.rs:427`) | le MÊME UUID traverse la frontière ; `email`/`name` voyagent comme libellés, jamais comme clé |
//! | Origine du `sub` | UUID **local PO** issu de `upsert_user` (`src/api/auth_handlers.rs:534-545`), pas le `sub` du fournisseur OIDC (`GoogleUserInfo.google_id` est un champ distinct) | idem | ne jamais laisser passer un `sub` de fournisseur : il n'est pas un UUID et `from_claims` le refuserait |
//! | Locataire | aucun type de tenant côté PO (workspace/projet) | `tenant: Uuid` (segment WAMI dérivé) | **décision à prendre** : quelle valeur PO devient le tenant (instance ? workspace ?) et qui l'écrit, en un seul endroit |
//! | Identifiant de requête | `JsonRpcRequest.id: Option<Value>` → `JsonRpcResponse.id: Value` (`src/mcp/protocol.rs:16,27`) | surface MCP du pin | `Value` opaque de bout en bout : aucun `as_str()`, aucun `parse`, aucune normalisation |
//! | Absence d'`id` | `Option<Value>` = `None` | idem | **décision à prendre** : `JsonRpcResponse.id` est non optionnel ; répondre à une notification exigerait `Value::Null` (JSON-RPC 2.0 dit : pas de réponse) |
//! | Ordre | séquentiel = ordre du tour ; concurrent = non promis | idem | l'`id` est la SEULE corrélation ; ne jamais déduire l'ordre d'arrivée, ne jamais renuméroter |
//!
//! ## Décisions à prendre avant raccord
//!
//! 1. **Tenant This** : nommer la valeur PO (instance de déploiement ou
//!    workspace) et son écrivain unique, avant que `PrincipalDefinition` ne
//!    reçoive un `tenant` inventé par l'adaptateur.
//! 2. **Notification** : trancher réponse absente ou `Value::Null`, une fois
//!    pour HTTP et pour stdio — ce fichier ne tranche pas.
//! 3. **Opacité de l'`id`** : inscrire au contrat que l'`id` ne subit aucun
//!    traitement ; le seul écart acceptable est de le recopier tel quel.
//! 4. **Ordre concurrent** : aucune promesse ; un client qui apparierait par rang
//!    est en faute, pas le serveur.

use std::collections::BTreeSet;

use project_orchestrator::auth::extractor::AuthUser;
use project_orchestrator::auth::jwt::Claims;
use project_orchestrator::mcp::protocol::{JsonRpcRequest, JsonRpcResponse};
use serde_json::{json, Value};
use uuid::Uuid;

/// L'UUID métier de la personne fictive. Une CONSTANTE, pas un aléa : c'est
/// précisément ce qui rend les deux représentations comparables.
const PERSONNE: &str = "6f1e5a2c-7b3d-4c19-9a10-0000000000a1";

/// La personne d'à côté, pour prouver que la traduction ne fond pas deux
/// personnes distinctes en une seule identité.
const AUTRE_PERSONNE: &str = "6f1e5a2c-7b3d-4c19-9a10-0000000000a2";

/// Miroir de `AuthUser::from_claims` (`src/auth/extractor.rs:41-48`, privé).
///
/// C'est le seul endroit du témoin qui réécrit une règle au lieu de l'appeler :
/// la fonction de production est privée, donc un test d'intégration ne peut pas
/// l'atteindre. Si la règle de production change, ce miroir doit changer dans le
/// même commit — c'est la limite nommée en tête de fichier.
fn traduire(claims: &Claims) -> Result<AuthUser, String> {
    let user_id: Uuid = claims
        .sub
        .parse()
        .map_err(|_| "Invalid user ID in token".to_string())?;
    Ok(AuthUser {
        user_id,
        email: claims.email.clone(),
        name: claims.name.clone(),
    })
}

/// Le « service double » : le domaine tel qu'il reçoit l'identité.
///
/// Il ne connaît ni `Claims` ni JSON-RPC — il ne voit que l'UUID métier et les
/// libellés. C'est la frontière qu'on veut prouver : la traduction se fait une
/// fois, en amont, et le domaine ne redevient jamais un annuaire.
#[derive(Debug, Default)]
struct ServiceDouble {
    /// Chaque arrivée, dans l'ordre où elle a été servie.
    arrivees: Vec<(Uuid, String, String)>,
    /// La forme brute de chaque `id` reçu, dans l'ordre de service.
    ids_servis: Vec<Value>,
}

impl ServiceDouble {
    fn accueillir(&mut self, identite: &AuthUser) {
        self.arrivees.push((
            identite.user_id,
            identite.email.clone(),
            identite.name.clone(),
        ));
    }

    fn personnes_distinctes(&self) -> usize {
        self.arrivees
            .iter()
            .map(|(uuid, _, _)| *uuid)
            .collect::<BTreeSet<_>>()
            .len()
    }

    /// Traite UNE frame JSON-RPC et rend la frame de réponse sérialisée.
    ///
    /// L'`id` est recopié tel quel : `Value` opaque, jamais `as_str()`, jamais
    /// `parse`, jamais de normalisation.
    fn traiter(&mut self, frame: &str) -> String {
        let requete: JsonRpcRequest =
            serde_json::from_str(frame).expect("frame JSON-RPC valide dans le témoin");
        let id = requete.id.clone().unwrap_or(Value::Null);
        self.ids_servis.push(id.clone());
        let reponse = JsonRpcResponse::success(id, json!({"ok": true}));
        serde_json::to_string(&reponse).expect("réponse sérialisable")
    }
}

/// L'adaptateur de frontière : c'est LUI qui connaît `Claims`, et lui seul.
struct FrontiereIdentite;

impl FrontiereIdentite {
    /// Traduit une fois, puis pousse l'identité métier au domaine.
    fn pousser(claims: &Claims, service: &mut ServiceDouble) -> Result<Uuid, String> {
        let identite = traduire(claims)?;
        let uuid = identite.user_id;
        service.accueillir(&identite);
        Ok(uuid)
    }
}

// ---------------------------------------------------------------------------
// Identité
// ---------------------------------------------------------------------------

#[test]
fn deux_representations_une_seule_identite_metier() {
    // Deux jeux de libellés synthétiques : casse et forme différentes, même `sub`.
    let premiere = Claims::person(PERSONNE, "ada.lovelace@example.test", "Ada Lovelace");
    let seconde = Claims::person(PERSONNE, "ADA.LOVELACE@EXAMPLE.TEST", "A. Lovelace");

    let mut service = ServiceDouble::default();
    let a = FrontiereIdentite::pousser(&premiere, &mut service).expect("première représentation");
    let b = FrontiereIdentite::pousser(&seconde, &mut service).expect("seconde représentation");

    assert_eq!(a, b, "même `sub` => même UUID métier");
    assert_eq!(
        a,
        Uuid::parse_str(PERSONNE).unwrap(),
        "l'UUID métier est constant"
    );
    assert_eq!(
        service.personnes_distinctes(),
        1,
        "le service double ne voit qu'une personne"
    );
    assert_eq!(
        service.arrivees.len(),
        2,
        "les deux libellés ont bien été servis"
    );
    assert_ne!(
        service.arrivees[0].1, service.arrivees[1].1,
        "les libellés diffèrent — c'est l'identité qui ne diffère pas"
    );
}

#[test]
fn deux_personnes_distinctes_ne_se_confondent_pas() {
    let premiere = Claims::person(PERSONNE, "ada.lovelace@example.test", "Ada Lovelace");
    let autre = Claims::person(AUTRE_PERSONNE, "grace.hopper@example.test", "Grace Hopper");

    let mut service = ServiceDouble::default();
    let a = FrontiereIdentite::pousser(&premiere, &mut service).expect("personne A");
    let b = FrontiereIdentite::pousser(&autre, &mut service).expect("personne B");

    assert_ne!(a, b, "deux UUID métier distincts restent distincts");
    assert_eq!(
        service.personnes_distinctes(),
        2,
        "aucune fusion d'identités distinctes"
    );
}

#[test]
fn un_sub_qui_n_est_pas_un_uuid_est_refuse_sans_rien_servir() {
    // Même refus que le témoin maintenu `test_auth_user_from_invalid_uuid` :
    // la valeur ne doit pas devenir une clé par défaut.
    let claims = Claims::person("not-a-uuid", "ada.lovelace@example.test", "Ada Lovelace");

    let mut service = ServiceDouble::default();
    let resultat = FrontiereIdentite::pousser(&claims, &mut service);

    assert!(resultat.is_err(), "un `sub` non-UUID est refusé");
    assert!(
        service.arrivees.is_empty(),
        "rien n'entre dans le domaine quand la traduction échoue"
    );
}

// ---------------------------------------------------------------------------
// Ordre et forme des identifiants JSON-RPC
// ---------------------------------------------------------------------------

#[test]
fn deux_messages_sequentiels_sont_servis_dans_l_ordre_et_gardent_leur_forme() {
    // Trace fictive : un id NUMÉRIQUE puis un id TEXTE, dans cet ordre.
    let premiere = r#"{"jsonrpc":"2.0","method":"tools/list","id":1}"#;
    let seconde = r#"{"jsonrpc":"2.0","method":"tools/list","id":"deuxieme"}"#;

    let mut service = ServiceDouble::default();
    let reponse_1 = service.traiter(premiere);
    let reponse_2 = service.traiter(seconde);

    assert_eq!(
        service.ids_servis,
        vec![json!(1), json!("deuxieme")],
        "l'ordre de service est l'ordre d'émission"
    );
    assert!(
        service.ids_servis[0].is_number(),
        "un id numérique reste numérique"
    );
    assert!(service.ids_servis[1].is_string(), "un id texte reste texte");
    assert!(
        reponse_1.contains("\"id\":1"),
        "restitué à l'identique : {reponse_1}"
    );
    assert!(
        reponse_2.contains("\"id\":\"deuxieme\""),
        "restitué à l'identique : {reponse_2}"
    );
}

#[test]
fn la_forme_de_l_id_n_est_jamais_normalisee() {
    // Le piège que ce témoin interdit : ramener tous les ids à du texte (ou
    // l'inverse) pour « simplifier » le transport.
    let numerique: Value = serde_json::from_str("1").unwrap();
    let texte: Value = serde_json::from_str("\"1\"").unwrap();
    assert!(numerique.is_number() && texte.is_string());
    assert_ne!(
        numerique, texte,
        "1 et \"1\" ne sont pas le même identifiant"
    );

    // Aller-retour par les types RÉELS de PO : la variante est conservée.
    let frame = r#"{"jsonrpc":"2.0","method":"tools/list","id":1}"#;
    let requete: JsonRpcRequest = serde_json::from_str(frame).unwrap();
    let id = requete.id.clone().expect("id présent");
    let rendu = serde_json::to_string(&JsonRpcResponse::success(id.clone(), json!({}))).unwrap();
    let relu: Value = serde_json::from_str(&rendu).unwrap();

    assert_eq!(relu["id"], id, "l'id relu est l'id envoyé");
    assert!(relu["id"].is_number(), "et il a gardé sa forme");
    assert_ne!(relu["id"], json!("1"), "aucune conversion texte");
}

#[test]
fn la_correlation_se_fait_sur_l_id_jamais_sur_le_rang() {
    // AUCUNE promesse d'ordre entre requêtes CONCURRENTES : les deux réponses
    // ci-dessous sont relues dans l'ordre INVERSE de l'émission, et restent
    // appariables parce que chacune porte son id.
    let mut service = ServiceDouble::default();
    let reponse_a = service.traiter(r#"{"jsonrpc":"2.0","method":"tools/list","id":"a"}"#);
    let reponse_b = service.traiter(r#"{"jsonrpc":"2.0","method":"tools/list","id":7}"#);

    let ids: Vec<Value> = [reponse_b, reponse_a]
        .iter()
        .map(|r| serde_json::from_str::<Value>(r).unwrap()["id"].clone())
        .collect();

    assert_eq!(
        ids,
        vec![json!(7), json!("a")],
        "l'ordre de complétion est l'inverse de l'émission"
    );
    assert_ne!(
        ids,
        vec![json!("a"), json!(7)],
        "un client qui apparierait par rang se tromperait : c'est l'id qui apparie"
    );
}

#[test]
fn une_frame_sans_id_reste_sans_id() {
    // JSON-RPC 2.0 : une notification n'a pas d'id, donc pas de réponse.
    // DÉCISION OUVERTE (matrice ci-dessus) : `JsonRpcResponse.id` est non
    // optionnel, donc répondre exigerait `Value::Null`. Ce témoin ne tranche
    // PAS : il constate seulement que l'absence est préservée à la lecture,
    // sans invention de valeur.
    let frame = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
    let requete: JsonRpcRequest = serde_json::from_str(frame).unwrap();

    assert!(
        requete.id.is_none(),
        "l'absence d'id n'est pas comblée à la lecture"
    );
    assert_eq!(requete.method, "notifications/initialized");
}
