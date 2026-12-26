//! T02.5b — le catalogue du montage PO : une **projection** du descripteur du module Plan,
//! publiée par `GET /_framework/catalogue/plan` sous l'authentification D1.
//!
//! # Ce que la projection est, et d'où elle sort
//!
//! La source est UN appel au manifeste du module (`PlanModule::manifest()`), relu par le
//! vrai descripteur et surchargé par [`descripteur_effectif`] — la même valeur que
//! [`crate::api::this_task_descripteur::schema_task`] dérive. La projection ne réécrit
//! aucun champ : elle **retire** ce que PO ne sert pas et rend explicites les politiques.
//!
//! # Ce qu'elle retire, et ce qu'elle garde
//!
//! Sont retirés : les entités `step`, `decision` et `constraint` (aucune route ne les
//! sert), les actions (`creer_tache`) et les opérations métier nommées, et la vue
//! formulaire (`nouvelle_tache`). Sont gardés : `task`, `plan` et la vue liste (`taches`).
//!
//! `plan` reste **parce que `task.plan` le référence** : un `Ref` vers une entité absente
//! n'est pas vu par `check` (qui ne vérifie que les références des `links`), il l'est par
//! `resolve` (`this.module.reference_unknown`). C'est la raison d'être du double contrôle
//! de [`verifier`] : `check` seul laisserait passer une projection amputée. `plan` est une
//! structure de RÉFÉRENCE : aucune donnée de plan n'est annoncée comme servie.
//!
//! # Les politiques sont explicites, et ne remplacent rien
//!
//! Au pin, une opération standard OMISE vaut `Authenticated` (`PermDesc::default_policy`).
//! La projection écrit donc les dix `Operation::STANDARD` : `Deny` partout, sauf
//! `task`/`List` qui vaut `Authenticated` — c'est la seule opération que PO sert.
//!
//! Ces métadonnées décrivent l'intention ; elles ne sont PAS un contrôle d'accès. Le
//! contrôle serveur reste la couche D1 de la route et la vérification projet–plan du store.
//! L'OpenAPI natif du pin annoncerait encore cinq opérations CRUD par entité malgré ce
//! `Deny` ; il n'est pas exposé dans cette tranche, et c'est pourquoi le catalogue porte
//! lui-même son bloc `served`.
//!
//! # Une vue déclarée ne prouve pas son rendu
//!
//! La vue `taches` est DÉCLARATIVE : elle dit ce que l'hôte doit dessiner, pas ce qu'il
//! dessine. `this-ui` reçoit un `Snapshot` fourni par l'hôte ; il ne charge aucune ligne
//! lui-même, et ce lot ne monte aucun rendu. Le catalogue publié est donc une promesse de
//! structure, vérifiée par [`verifier`] et par ses témoins — pas une preuve d'écran.

use std::sync::Arc;

use axum::extract::State;
use axum::routing::get;
use axum::{Json, Router};
use serde_json::{json, Value};
use this::descriptor::query::FilterOp;
use this::descriptor::query::QuerySchema;
use this::descriptor::resolve::resolve;
use this::descriptor::{CheckProfile, CustomRegistry, ModuleDescriptor, Operation, PolicyExpr};
use this_module_plan::PlanModule;
use this_module_sdk::Module as _;

use crate::api::handlers::OrchestratorState;
use crate::api::this_mount::auth_sous_arbre::couches_d1;
use crate::api::this_mount::route_projet::CHEMIN_TACHES;
use crate::api::this_mount::THIS_MOUNT_PREFIX;
use crate::api::this_task_descripteur::{
    descripteur_effectif, schema_task, CHAMP_PORTEE, ENTITE_TACHE,
};

/// Le chemin de la route, relatif au sous-arbre (`/_framework` devant).
pub const CHEMIN_CATALOGUE: &str = "/catalogue/plan";

/// Le refus nommé quand PO tourne sans authentification configurée.
pub const REFUS_SANS_AUTH: &str =
    "montage This : la route catalogue/plan exige un JWT PO, et l'authentification PO n'est \
     pas configurée";

/// L'entité de RÉFÉRENCE conservée : `task.plan` la référence, et `resolve` refuse une
/// référence orpheline. Aucune route ne la sert.
pub const ENTITE_REFERENCE: &str = "plan";

/// La seule vue conservée : la liste des tâches.
pub const VUE_LISTE: &str = "taches";

/// Les quatre champs triables de `task` dans la projection, et les seuls. `status` est
/// refusé malgré l'héritage de `Data` (le module le redéclare sans `.sortable()`), `name`
/// par la surcharge de [`descripteur_effectif`], `plan` parce que ce n'est pas un tri.
pub const TRIABLES: [&str; 4] = ["priority", "due_date", "created_at", "updated_at"];

/// La projection : le seul endroit où le descripteur effectif est amputé, où les politiques
/// sont rendues explicites, et où la surface de FILTRE est réduite à la portée servie. Elle
/// ne touche ni aux tris, ni aux `errors`, `i18n`, `custom` du module.
pub fn projeter(mut d: ModuleDescriptor) -> ModuleDescriptor {
    d.entities
        .retain(|e| e.name == ENTITE_TACHE || e.name == ENTITE_REFERENCE);
    d.views.retain(|v| v.name == VUE_LISTE);
    // Les actions et les opérations métier ne sont pas servies : aucune route ne les
    // atteint, et une action déclarée sans route serait un bouton mort.
    d.actions.clear();
    d.operations.clear();
    for e in &mut d.entities {
        // Les capacités de FILTRE publiées : `plan` Eq, et rien d'autre. Le TRI n'est pas
        // touché. Ce nettoyage porte sur les champs DÉCLARÉS ; les champs de base en lecture
        // seule (`id`, `type`, `created_at`, `updated_at`, `deleted_at`) ne peuvent PAS être
        // retirés du descripteur — `check` refuse leur overlay (`base_field_redeclared`,
        // check.rs:432, dès que `read_only` est vrai). C'est donc [`schema_projete`] qui les
        // retire du SCHÉMA, c'est-à-dire de ce que la route applique et de ce que le
        // catalogue publie comme surface interrogeable.
        for f in &mut e.fields {
            f.filterable.clear();
            if e.name == ENTITE_TACHE && f.name == CHAMP_PORTEE {
                f.filterable = vec![FilterOp::Eq];
            }
        }
        e.permissions.ops.clear();
        for op in Operation::STANDARD {
            // `task`/`list` est la SEULE opération servie. Tout le reste est refusé, y
            // compris les opérations de lien : la projection ne les sert pas.
            let politique = if e.name == ENTITE_TACHE && op == Operation::List {
                PolicyExpr::Authenticated
            } else {
                PolicyExpr::Deny
            };
            e.permissions.ops.insert(op, politique);
        }
    }
    d
}

/// Le `QuerySchema` EFFECTIF : dérivé du descripteur projeté, puis réduit à la seule surface
/// de filtre que la route accepte, `plan` Eq — exactement ce que [`extraire_plan`] exige.
/// Les tris sont conservés tels quels.
///
/// Pourquoi réduire ici et pas seulement dans le descripteur : `all_fields` réinjecte les
/// champs de base que l'entité ne déclare pas, et ceux-là sont en lecture seule, donc non
/// surchargeables (`check` les refuse). Le descripteur les publie donc encore comme
/// filtrables ; le schéma, lui, ne le fait plus — et c'est le schéma que la route applique
/// ET que le catalogue publie sous `query`. Un seul point de réduction, deux lecteurs.
///
/// [`extraire_plan`]: crate::api::this_task_descripteur::extraire_plan
pub fn schema_projete(descripteur: &ModuleDescriptor) -> Result<QuerySchema, String> {
    let mut schema = schema_task(descripteur)?;
    for (nom, champ) in schema.fields.iter_mut() {
        if nom == CHAMP_PORTEE {
            champ.ops = vec![FilterOp::Eq];
        } else {
            champ.ops.clear();
        }
    }
    Ok(schema)
}

/// La surface interrogeable, DÉRIVÉE du schéma effectif : les champs filtrables et leurs
/// opérateurs, puis les champs triables. Aucune liste écrite à la main — le catalogue ne peut
/// pas annoncer autre chose que ce que la route accepte.
pub fn surface(schema: &QuerySchema) -> Value {
    let mut filtres: Vec<Value> = Vec::new();
    let mut tris: Vec<&str> = Vec::new();
    for (nom, champ) in &schema.fields {
        if !champ.ops.is_empty() {
            let ops: Vec<&str> = champ.ops.iter().map(|o| o.as_str()).collect();
            filtres.push(json!({ "field": nom, "ops": ops }));
        }
        if champ.sortable {
            tris.push(nom.as_str());
        }
    }
    json!({ "filter": filtres, "sort": tris })
}

/// Le double contrôle, et pourquoi les deux : `check` valide la forme (noms, types, champs
/// de base, vues, actions) mais **pas** les références de champ ; `resolve` résout les
/// `Ref` contre la fermeture des modules visibles et rend `this.module.reference_unknown`
/// pour une entité absente. Une projection qui perd `plan` passe donc `check` et échoue
/// ici — c'est le témoin `resolve_est_le_seul_a_voir_la_reference_orpheline`.
pub fn verifier(d: &ModuleDescriptor) -> Result<(), String> {
    d.check(&CustomRegistry::default(), CheckProfile::Compiled)
        .map_err(|issues| {
            let details: Vec<String> = issues.iter().map(ToString::to_string).collect();
            format!("projection refusée par check : {}", details.join("; "))
        })?;
    resolve(&[d], &[]).map_err(|errs| {
        let details: Vec<String> = errs.iter().map(|e| e.code.as_str().to_string()).collect();
        format!("projection non résolue : {}", details.join("; "))
    })?;
    Ok(())
}

/// L'unique entrée `served` : `task`/`list`, sur le chemin RÉEL de la route
/// ([`CHEMIN_TACHES`], jamais une copie), avec les deux morceaux de portée que la route
/// exige — le paramètre de chemin `project_id`, et le filtre `plan` égal à un UUID, requis.
/// Déclarer le seul `project_id` serait une portée incomplète : le store vérifie ensuite la
/// relation projet–plan, en un appel.
/// Le chemin SERVI, tel qu'un client doit l'appeler : le préfixe du sous-arbre DEVANT le
/// chemin relatif de la route. Publier le seul chemin relatif obligeait chaque client à
/// recoller `/_framework` — c'est-à-dire à le deviner, et à se tromper le jour où il change.
/// La composition reste faite de la constante de la route, jamais d'une copie.
pub fn chemin_servi() -> String {
    format!("{THIS_MOUNT_PREFIX}{CHEMIN_TACHES}")
}

/// L'unique entrée `served` : `task`/`list`, sur le chemin COMPLET ([`chemin_servi`]), avec
/// les deux morceaux de portée que la route exige — le paramètre de chemin `project_id`, et le
/// filtre `plan` égal à un UUID NON NUL (`extraire_plan` écarte l'UUID nil), requis. Déclarer
/// le seul `project_id` serait une portée incomplète : le store vérifie ensuite la relation
/// projet–plan, en un appel.
pub fn servi() -> Value {
    json!({
        "entity": ENTITE_TACHE,
        "operation": Operation::List.as_str(),
        "path": chemin_servi(),
        "path_params": { "project_id": "uuid" },
        "filter": {
            "field": CHAMP_PORTEE,
            "op": FilterOp::Eq.as_str(),
            "type": "uuid",
            "non_nil": true,
            "required": true,
        },
    })
}

/// La projection construite une fois : le descripteur, le schéma de validation qui en
/// dérive, et le document publié. Un seul appel au manifeste les produit tous les trois.
pub struct Projection {
    descripteur: ModuleDescriptor,
    schema: QuerySchema,
    document: Value,
}

impl Projection {
    /// UN appel au manifeste, la surcharge existante, la projection, puis les deux
    /// contrôles. Le schéma de la route et le document du catalogue sortent de la MÊME
    /// valeur : ils ne peuvent pas diverger.
    pub fn construire() -> Result<Self, String> {
        let manifeste = serde_json::to_string(&PlanModule::manifest())
            .map_err(|e| format!("manifeste du module Plan non sérialisable : {e}"))?;
        let descripteur = projeter(descripteur_effectif(&manifeste)?);
        verifier(&descripteur)?;
        let schema = schema_projete(&descripteur)?;
        let module = serde_json::to_value(&descripteur)
            .map_err(|e| format!("descripteur non sérialisable : {e}"))?;
        // Trois blocs, trois rôles : `module` est le descripteur (rejouable tel quel par
        // `from_json`, donc `served` et `query` restent DEHORS) ; `served` est le contrat de
        // la route ; `query` est la surface interrogeable DÉRIVÉE du schéma effectif. Le
        // descripteur garde les filtres implicites des champs de base (le pin interdit de les
        // surcharger) : c'est `query` qui dit ce qui est réellement accepté.
        let document = json!({
            "module": module,
            "served": [servi()],
            "query": surface(&schema),
        });
        Ok(Self {
            descripteur,
            schema,
            document,
        })
    }

    /// Le descripteur projeté (témoins : entités, vues, politiques).
    pub fn descripteur(&self) -> &ModuleDescriptor {
        &self.descripteur
    }

    /// Le schéma de validation — celui de la route ET celui que le catalogue implique.
    pub fn schema(&self) -> Arc<QuerySchema> {
        Arc::new(self.schema.clone())
    }

    /// Le document publié par la route.
    pub fn document(&self) -> &Value {
        &self.document
    }
}

/// L'état de la route : le document, construit au montage. Aucun calcul par requête.
#[derive(Clone)]
struct Etat {
    document: Arc<Value>,
}

/// Le sous-routeur du catalogue, à `merge` dans l'arbre This, sous les mêmes couches D1
/// que la route de lecture. `projection` est déjà construite et vérifiée par l'appelant :
/// le montage est le seul endroit où elle peut échouer, et il le dit.
pub fn routeur(po: OrchestratorState, projection: Arc<Projection>) -> Router {
    let etat = Etat {
        document: Arc::new(projection.document().clone()),
    };
    couches_d1(
        Router::new()
            .route(CHEMIN_CATALOGUE, get(servir))
            .with_state(etat),
        po,
        REFUS_SANS_AUTH,
    )
}

/// `GET /catalogue/plan` : le document tel qu'il a été construit et vérifié au montage.
async fn servir(State(etat): State<Etat>) -> Json<Value> {
    Json((*etat.document).clone())
}

#[cfg(test)]
mod tests {
    //! Témoins de la projection et du montage. Ils tournent dans la cible ON existante :
    //! `cargo test --features this-mount --lib api::this_mount`.
    //!
    //! Le banc (état PO, JWT, store de recette, compteur d'appels) est celui de
    //! `route_projet::tests`, réutilisé : deux bancs divergeraient, et le contrat testé est
    //! le même. Aucun `MockGraphStore` global n'est modifié.

    use super::*;
    use crate::api::this_mount::route_projet::tests::{
        appel, banc, etat_po, routeur_po_de_forme, Banc,
    };
    use crate::api::this_mount::{
        mount_if_enabled_with_lecteur, mount_if_enabled_with_state, THIS_MOUNT_PREFIX,
    };
    use crate::test_helpers::test_auth_config;
    use crate::AuthConfig;
    use axum::body::Body;
    use axum::http::{Method, Request, StatusCode};
    use this::descriptor::engine::query::parse_legacy;
    use this::descriptor::framework::codes;
    use this::descriptor::DescriptorSet;
    use tower::ServiceExt;
    use uuid::Uuid;

    const SPA: &str = "<html>spa</html>";

    /// Un filtre `{<champ>: <valeur>}` encodé pour l'URL, construit depuis le CHAMP QUE LE
    /// CATALOGUE ANNONCE — jamais d'un nom recopié ici.
    fn filtre_encode(champ: &str, valeur: &str) -> String {
        let mut map = serde_json::Map::new();
        map.insert(champ.to_string(), json!(valeur));
        serde_json::Value::Object(map)
            .to_string()
            .replace('{', "%7B")
            .replace('}', "%7D")
            .replace('"', "%22")
            .replace(':', "%3A")
    }

    /// Le montage RÉEL : le composeur de production, avec le lecteur du banc injecté, donc
    /// les DEUX routes du sous-arbre (lecture et catalogue).
    async fn monte(auth: Option<AuthConfig>) -> (Banc, Router) {
        let b = banc(auth.clone()).await;
        let po = etat_po(auth, b.graph.clone()).await;
        let app = mount_if_enabled_with_lecteur(routeur_po_de_forme(), true, &po, b.lecteur());
        (b, app)
    }

    async fn appel_methode(
        app: &Router,
        methode: Method,
        uri: &str,
        jeton: Option<&str>,
    ) -> StatusCode {
        let mut req = Request::builder().method(methode).uri(uri);
        if let Some(j) = jeton {
            req = req.header("authorization", format!("Bearer {j}"));
        }
        let resp = app
            .clone()
            .oneshot(req.body(Body::empty()).expect("requête"))
            .await
            .expect("le routeur répond");
        resp.status()
    }

    // --- la projection, sans HTTP ---------------------------------------------------

    #[test]
    fn la_projection_ne_garde_que_task_et_plan_la_vue_liste_et_des_deny_explicites() {
        let p = Projection::construire().expect("la projection se construit");
        let d = p.descripteur();

        let mut entites: Vec<&str> = d.entities.iter().map(|e| e.name.as_str()).collect();
        entites.sort_unstable();
        assert_eq!(
            entites,
            vec![ENTITE_REFERENCE, ENTITE_TACHE],
            "step, decision et constraint ne sont pas publiés"
        );
        assert!(d.actions.is_empty(), "les actions ne sont pas servies");
        assert!(
            d.operations.is_empty(),
            "aucune opération métier n'est déclarée"
        );
        let vues: Vec<&str> = d.views.iter().map(|v| v.name.as_str()).collect();
        assert_eq!(vues, vec![VUE_LISTE], "la vue formulaire est retirée");

        // Les DIX opérations standard sont écrites : `Deny` partout sauf task/list.
        for e in &d.entities {
            for op in Operation::STANDARD {
                let politique = e.permissions.policy(&op).unwrap_or_else(|| {
                    panic!(
                        "`{}`/`{}` doit porter une politique EXPLICITE",
                        e.name,
                        op.as_str()
                    )
                });
                let attendu = if e.name == ENTITE_TACHE && op == Operation::List {
                    PolicyExpr::Authenticated
                } else {
                    PolicyExpr::Deny
                };
                assert_eq!(*politique, attendu, "`{}`/`{}`", e.name, op.as_str());
            }
        }
        // Le refus implicite du pin (`Authenticated` sur une opération omise) n'est plus
        // atteignable : plus une seule opération standard ne manque.
        let tache = d.entity(ENTITE_TACHE).expect("task");
        assert_eq!(tache.permissions.ops.len(), 10);
        let plan = d.entity(ENTITE_REFERENCE).expect("plan");
        assert_eq!(plan.permissions.ops.len(), 10);
    }

    #[test]
    fn resolve_est_le_seul_a_voir_la_reference_orpheline() {
        let p = Projection::construire().expect("projection");
        verifier(p.descripteur()).expect("check(Compiled) ET resolve passent sur la projection");

        // La MÊME projection privée de `plan` : `check` ne vérifie que les références des
        // `links`, donc il ne voit rien ; `resolve` refuse `task.plan`. C'est exactement le
        // trou que le double contrôle ferme — et la raison de garder `plan`.
        let mut ampute = p.descripteur().clone();
        ampute.entities.retain(|e| e.name != ENTITE_REFERENCE);
        if let Err(issues) = ampute.check(&CustomRegistry::default(), CheckProfile::Compiled) {
            assert!(
                !issues
                    .iter()
                    .any(|i| i.code.as_str() == "this.descriptor.reference_unknown"),
                "check ne signale PAS la référence orpheline : {issues:?}"
            );
        }
        let errs = resolve(&[&ampute], &[]).expect_err("resolve refuse la référence orpheline");
        assert!(
            errs.iter()
                .any(|e| e.code.as_str() == codes::MODULE_REFERENCE_UNKNOWN),
            "code attendu {} : {errs:?}",
            codes::MODULE_REFERENCE_UNKNOWN
        );
    }

    #[test]
    fn served_ne_declare_que_task_list_avec_la_portee_complete_et_sans_doublon() {
        let p = Projection::construire().expect("projection");
        let doc = p.document();
        let served = doc["served"].as_array().expect("served est un tableau");
        assert_eq!(served.len(), 1, "un seul service annoncé, aucun doublon");
        let s = &served[0];
        assert_eq!(s["entity"], json!(ENTITE_TACHE));
        assert_eq!(s["operation"], json!("list"));
        assert_eq!(
            s["path"],
            json!(chemin_servi()),
            "le chemin publié est COMPLET — préfixe du sous-arbre devant la constante"
        );
        assert_eq!(
            chemin_servi(),
            format!("{THIS_MOUNT_PREFIX}{CHEMIN_TACHES}"),
            "et il se compose de la constante de la route, jamais d'une copie"
        );
        assert!(
            s["path"]
                .as_str()
                .is_some_and(|p| p.starts_with(THIS_MOUNT_PREFIX)),
            "un client peut l'appeler tel quel, sans recoller le préfixe"
        );
        assert_eq!(s["path_params"]["project_id"], json!("uuid"));
        assert_eq!(s["filter"]["field"], json!(CHAMP_PORTEE));
        assert_eq!(s["filter"]["op"], json!("eq"));
        assert_eq!(s["filter"]["type"], json!("uuid"));
        assert_eq!(s["filter"]["required"], json!(true));

        assert!(
            !served
                .iter()
                .any(|e| e["entity"] == json!(ENTITE_REFERENCE)),
            "plan est une structure de référence : aucune donnée de plan n'est annoncée"
        );
        let module = doc["module"].to_string();
        for retire in [
            "\"step\"",
            "\"decision\"",
            "\"constraint\"",
            "nouvelle_tache",
            "creer_tache",
        ] {
            assert!(
                !module.contains(retire),
                "`{retire}` ne doit pas être publié"
            );
        }
    }

    #[test]
    fn le_schema_de_la_route_est_celui_du_catalogue_et_les_triables_sont_les_quatre() {
        let p = Projection::construire().expect("projection");
        let route = crate::api::this_mount::route_projet::schema_effectif()
            .expect("le schéma de la route se construit");
        assert_eq!(route, *p.schema(), "route et projection : le MÊME schéma");

        // Le module PUBLIÉ, relu tel quel, redonne le même schéma EFFECTIF — et le schéma
        // brut, lui, garde les filtres implicites des champs de base : c'est mesuré, pas
        // souhaité (le pin refuse l'overlay d'un champ de base en lecture seule). C'est
        // pourquoi la réduction vit dans `schema_projete`, pas dans le descripteur.
        let module: ModuleDescriptor = serde_json::from_value(p.document()["module"].clone())
            .expect("le module publié se relit sans clé inconnue");
        assert_eq!(
            schema_projete(&module).expect("schéma effectif dérivé du catalogue"),
            *p.schema()
        );
        let brut = schema_task(&module).expect("schéma brut du descripteur");
        assert!(
            brut.fields.get("id").is_some_and(|f| !f.ops.is_empty()),
            "le DESCRIPTEUR garde `id` filtrable (champ de base en lecture seule)"
        );

        let mut triables: Vec<&str> = route
            .fields
            .iter()
            .filter(|(_, f)| f.sortable)
            .map(|(n, _)| n.as_str())
            .collect();
        triables.sort_unstable();
        // L'attendu est trié COMME l'observé : `TRIABLES` est déclaré dans l'ordre de lecture
        // (priority d'abord), pas dans l'ordre alphabétique.
        let mut attendu = TRIABLES.to_vec();
        attendu.sort_unstable();
        assert_eq!(
            triables, attendu,
            "priority/due_date/created_at/updated_at, et rien d'autre"
        );
        // L'unicité est gardée pour elle-même : une égalité d'ensembles ne la dirait pas.
        let uniques: std::collections::BTreeSet<&str> = triables.iter().copied().collect();
        assert_eq!(uniques.len(), triables.len(), "aucun doublon de tri");
        for refuse in ["status", "name", CHAMP_PORTEE] {
            assert!(
                !route.fields.get(refuse).is_some_and(|f| f.sortable),
                "`{refuse}` ne doit pas être triable"
            );
        }
        assert_eq!(
            route.fields.get(CHAMP_PORTEE).expect("`plan` déclaré").ops,
            vec![FilterOp::Eq],
            "la portée est `plan` Eq, et seulement"
        );
    }

    /// Le point 3 : la surface de FILTRE publiée est `plan` Eq, et rien d'autre. Les
    /// contre-exemples sont refusés par le schéma que la route applique — donc avant le
    /// store — et le positif `plan` Eq passe.
    #[test]
    fn le_catalogue_ne_publie_que_plan_eq_et_refuse_id_et_dates() {
        let p = Projection::construire().expect("projection");
        let schema = p.schema();
        let plan_id = Uuid::from_u128(0x4242);

        // Aucun champ sauf `plan` n'accepte un filtre — y compris les champs de base que le
        // descripteur, lui, publie encore comme filtrables.
        let mut filtrables: Vec<&str> = schema
            .fields
            .iter()
            .filter(|(_, f)| !f.ops.is_empty())
            .map(|(n, _)| n.as_str())
            .collect();
        filtrables.sort_unstable();
        assert_eq!(filtrables, vec![CHAMP_PORTEE], "seul `plan` filtre");
        assert_eq!(schema.fields[CHAMP_PORTEE].ops, vec![FilterOp::Eq]);

        // Contre-exemples : `id` et `created_at`, refusés par le SCHÉMA, donc avant le store.
        for refus in ["id", "created_at"] {
            let filtre = format!(r#"{{"{refus}":"{plan_id}"}}"#);
            let err = parse_legacy(&schema, Some(&filtre), None, 1, 10)
                .expect_err(&format!("`{refus}` doit être refusé"));
            assert_eq!(
                err.code.as_str(),
                codes::QUERY_FIELD_NOT_FILTERABLE,
                "`{refus}` : {err:?}"
            );
            assert_eq!(err.http_status_code().as_u16(), 400, "`{refus}`");
        }
        // Positif, séparé : `plan` Eq passe.
        let ok = format!(r#"{{"{CHAMP_PORTEE}":"{plan_id}"}}"#);
        parse_legacy(&schema, Some(&ok), None, 1, 10).expect("`plan` Eq est la portée servie");
    }

    /// `served` déclare la valeur de la portée : un UUID **non nul** (`extraire_plan` écarte
    /// l'UUID nil), et la surface publiée sous `query` est dérivée du schéma effectif.
    #[test]
    fn served_exige_un_uuid_non_nul_et_query_est_derive_du_schema() {
        let p = Projection::construire().expect("projection");
        let doc = p.document();
        let f = &doc["served"][0]["filter"];
        assert_eq!(f["type"], json!("uuid"));
        assert_eq!(f["non_nil"], json!(true));
        assert_eq!(f["required"], json!(true));

        let query = &doc["query"];
        let filtres = query["filter"].as_array().expect("filtres");
        assert_eq!(filtres.len(), 1, "une seule surface de filtre publiée");
        assert_eq!(filtres[0]["field"], json!(CHAMP_PORTEE));
        assert_eq!(filtres[0]["ops"], json!(["eq"]));

        let mut tris: Vec<&str> = query["sort"]
            .as_array()
            .expect("tris")
            .iter()
            .filter_map(|t| t.as_str())
            .collect();
        tris.sort_unstable();
        let mut attendu = TRIABLES.to_vec();
        attendu.sort_unstable();
        assert_eq!(tris, attendu, "les quatre triables, dérivés du schéma");
    }

    #[test]
    fn la_vue_liste_ne_porte_ni_doublon_ni_tri_hors_des_quatre() {
        let p = Projection::construire().expect("projection");
        let doc = p.document();
        let vues = doc["module"]["views"].as_array().expect("views");
        assert_eq!(vues.len(), 1, "une seule vue : la liste des tâches");
        let vue = &vues[0];
        assert_eq!(vue["name"], json!(VUE_LISTE));
        assert_eq!(vue["root"]["brick"]["entity"], json!(ENTITE_TACHE));

        let tris = vue["root"]["brick"]["sort"].as_array().expect("sort");
        let champs: Vec<&str> = tris.iter().filter_map(|t| t["field"].as_str()).collect();
        assert!(!champs.is_empty(), "la vue liste déclare son tri");
        let uniques: std::collections::BTreeSet<&str> = champs.iter().copied().collect();
        assert_eq!(champs.len(), uniques.len(), "aucun doublon de tri");
        for c in &champs {
            assert!(
                TRIABLES.contains(c),
                "`{c}` n'est pas un tri porté par la route"
            );
        }
    }

    #[test]
    fn le_catalogue_s_inscrit_dans_un_descriptor_set_et_le_doublon_est_refuse() {
        let p = Projection::construire().expect("projection");
        let mut set = DescriptorSet::new();
        set.insert(p.descripteur().clone())
            .expect("la projection est un module valide pour un hôte");
        let err = set
            .insert(p.descripteur().clone())
            .expect_err("le doublon de module est refusé");
        assert_eq!(err.code.as_str(), codes::MODULE_DUPLICATE_MODULE);
        assert_eq!(set.generation(), 1, "le refus ne modifie pas l'ensemble");
    }

    // --- le montage réel ------------------------------------------------------------

    #[tokio::test]
    async fn le_catalogue_repond_derriere_d1_et_l_url_qu_il_annonce_sert_la_page_reelle() {
        let (b, app) = monte(Some(test_auth_config())).await;
        let catalogue = format!("{THIS_MOUNT_PREFIX}{CHEMIN_CATALOGUE}");

        // 1. Sans jeton : 401 de PO, et le store n'est jamais appelé.
        let (status, _, headers) = appel(&app, &catalogue, None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert!(
            headers.get("x-this-rs-authz").is_none(),
            "c'est PO qui refuse, pas le `deny-abstain` de This"
        );
        assert_eq!(b.appels(), 0, "aucun appel store sans authentification");

        // 2. Avec le JWT PO : le document, identique à celui construit et vérifié.
        let (status, doc, _) = appel(&app, &catalogue, Some(&b.jeton)).await;
        assert_eq!(status, StatusCode::OK, "{doc}");
        let attendu = Projection::construire()
            .expect("projection")
            .document()
            .clone();
        assert_eq!(doc, attendu, "le servi est la projection construite");

        // 3. L'URL SERVIE — chemin ET filtre pris dans le catalogue — répond 200. Le chemin
        // publié est COMPLET : on l'appelle TEL QUEL, sans recoller le préfixe du sous-arbre.
        let servi = &doc["served"][0];
        let chemin = servi["path"]
            .as_str()
            .expect("un chemin")
            .replace("{project_id}", &b.projet_a.to_string());
        assert!(
            chemin.starts_with(THIS_MOUNT_PREFIX),
            "le chemin annoncé porte son préfixe : {chemin}"
        );
        let champ = servi["filter"]["field"]
            .as_str()
            .expect("un champ de filtre");
        let uri = format!(
            "{chemin}?filter={}",
            filtre_encode(champ, &b.plan_a.to_string())
        );
        let (status, body, _) = appel(&app, &uri, Some(&b.jeton)).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["pagination"]["total"], json!(5), "{body}");
        assert_eq!(body["pagination"]["page"], json!(1));
        assert_eq!(body["pagination"]["limit"], json!(20));
        let lignes = body["data"].as_array().expect("data est un tableau");
        assert_eq!(lignes.len(), 5);
        for ligne in lignes {
            assert_eq!(
                ligne["plan"],
                json!(b.plan_a),
                "chaque ligne porte son plan"
            );
        }
        assert_eq!(b.appels(), 1, "un seul appel scopé pour la page");
    }

    /// Le point 3, au niveau HTTP : un filtre hors portée est refusé par le schéma effectif
    /// — donc **avant** le store (`appels() == 0`) — et la portée `plan` Eq reste la seule
    /// acceptée (`appels() == 1`). Les deux cas sont séparés, positifs et négatifs.
    #[tokio::test]
    async fn les_filtres_hors_portee_sont_refuses_avant_le_store_et_plan_eq_passe() {
        let (b, app) = monte(Some(test_auth_config())).await;
        let chemin = CHEMIN_TACHES.replace("{project_id}", &b.projet_a.to_string());

        // Négatifs : `id` (champ de base en lecture seule) et `created_at`.
        let hors_portee = [
            ("id", b.plan_a.to_string()),
            ("created_at", "2026-01-01T00:00:00Z".to_string()),
        ];
        for (champ, valeur) in hors_portee {
            let uri = format!(
                "{THIS_MOUNT_PREFIX}{chemin}?filter={}",
                filtre_encode(champ, &valeur)
            );
            let (status, body, _) = appel(&app, &uri, Some(&b.jeton)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "`{champ}` : {body}");
            assert_eq!(
                body["code"],
                json!(codes::QUERY_FIELD_NOT_FILTERABLE),
                "{body}"
            );
            assert_eq!(b.appels(), 0, "`{champ}` est refusé AVANT le store");
        }

        // Positif, séparé : la portée servie passe et atteint le store une fois.
        let uri = format!(
            "{THIS_MOUNT_PREFIX}{chemin}?filter={}",
            filtre_encode(CHAMP_PORTEE, &b.plan_a.to_string())
        );
        let (status, body, _) = appel(&app, &uri, Some(&b.jeton)).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["pagination"]["total"], json!(5), "{body}");
        assert_eq!(b.appels(), 1, "un seul appel scopé");
    }

    #[tokio::test]
    async fn methodes_et_ressources_absentes_sont_refusees_sous_le_sous_arbre() {
        let (b, app) = monte(Some(test_auth_config())).await;
        let taches = CHEMIN_TACHES.replace("{project_id}", &b.projet_a.to_string());

        // POST sur un chemin GET existant : 405, jamais 404 — la méthode est refusée, le
        // chemin existe. Valable pour les DEUX routes du sous-arbre.
        for chemin in [taches, CHEMIN_CATALOGUE.to_string()] {
            let uri = format!("{THIS_MOUNT_PREFIX}{chemin}");
            let status = appel_methode(&app, Method::POST, &uri, Some(&b.jeton)).await;
            assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED, "POST {chemin}");
        }

        // Aucune ressource générique n'est montée, et un catalogue inconnu n'existe pas :
        // 404 DANS le sous-arbre, jamais le repli SPA. Ces chemins ont UN ou DEUX segments,
        // donc ils ne peuvent rencontrer aucune route de lien de This (`/links/{id}` et les
        // gabarits à 3-4 segments) : le 404 est celui du sous-arbre, sans ambiguïté.
        for chemin in [
            "/tasks",
            "/plans",
            "/steps",
            "/decisions",
            "/constraints",
            "/catalogue",
            "/catalogue/inconnu",
        ] {
            let uri = format!("{THIS_MOUNT_PREFIX}{chemin}");
            let (status, body, _) = appel(&app, &uri, Some(&b.jeton)).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{chemin} : {body}");
            assert!(
                !body.to_string().contains(SPA),
                "{chemin} ne tombe pas dans le repli SPA"
            );
        }

        // Un chemin plus PROFOND (4 segments) entre dans les routes de LIEN que This monte
        // toujours, et c'est SON autorisation qui répond — pas PO, et pas 200. On l'épingle
        // comme refus, sans prétendre que ce soit un 404 de notre sous-arbre : la frontière
        // exacte entre nos deux routeurs est un fait à ne pas maquiller.
        let profond = format!("{THIS_MOUNT_PREFIX}/catalogue/plan/tasks");
        let (status, body, _) = appel(&app, &profond, Some(&b.jeton)).await;
        assert!(
            status.is_client_error(),
            "un chemin de lien est refusé, jamais servi : {status} {body}"
        );
        assert!(!body.to_string().contains(SPA), "et pas le SPA : {body}");

        // `/_this` reste la propriété du framework à la RACINE : monté ou non, PO n'y
        // répond pas — c'est le SPA, comme avant la couture.
        let (status, body, _) = appel(&app, "/_this/descriptors", Some(&b.jeton)).await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.to_string().contains(SPA), "{body}");
        assert_eq!(b.appels(), 0, "aucune de ces requêtes n'atteint le store");
    }

    #[tokio::test]
    async fn sans_configuration_d_authentification_le_catalogue_refuse_par_son_nom() {
        let (b, app) = monte(None).await;
        let uri = format!("{THIS_MOUNT_PREFIX}{CHEMIN_CATALOGUE}");
        let (status, body, _) = appel(&app, &uri, Some(&b.jeton)).await;
        assert_eq!(
            status,
            StatusCode::UNAUTHORIZED,
            "même avec un jeton signé : {body}"
        );
        assert!(
            body.to_string().contains("n'est pas configurée"),
            "le refus est nommé : {body}"
        );
        assert!(
            body.to_string().contains("catalogue/plan"),
            "il nomme SA route : {body}"
        );
        assert_eq!(b.appels(), 0);
    }

    #[tokio::test]
    async fn eteint_le_catalogue_n_existe_pas_et_le_spa_repond_comme_avant() {
        let b = banc(Some(test_auth_config())).await;
        let po = etat_po(Some(test_auth_config()), b.graph.clone()).await;
        let off = mount_if_enabled_with_state(routeur_po_de_forme(), false, &po);
        for chemin in [
            CHEMIN_CATALOGUE.to_string(),
            CHEMIN_TACHES.replace("{project_id}", &b.projet_a.to_string()),
        ] {
            let uri = format!("{THIS_MOUNT_PREFIX}{chemin}");
            let (status, body, _) = appel(&off, &uri, Some(&b.jeton)).await;
            assert_eq!(status, StatusCode::OK, "{chemin}");
            assert!(
                body.to_string().contains(SPA),
                "éteint : le repli SPA, exactement comme avant la couture ({chemin})"
            );
        }
        assert_eq!(b.appels(), 0);
    }

    #[tokio::test]
    async fn le_montage_pose_les_deux_routes_et_la_sante_this_reste_publique() {
        let (b, app) = monte(Some(test_auth_config())).await;
        let (status, body, _) = appel(&app, &format!("{THIS_MOUNT_PREFIX}/health"), None).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(body.to_string().contains("\"status\""), "{body}");

        // Les deux routes sont sous la MÊME porte : le même jeton les ouvre.
        let catalogue = format!("{THIS_MOUNT_PREFIX}{CHEMIN_CATALOGUE}");
        let (status, _, _) = appel(&app, &catalogue, Some(&b.jeton)).await;
        assert_eq!(status, StatusCode::OK);
    }
}
