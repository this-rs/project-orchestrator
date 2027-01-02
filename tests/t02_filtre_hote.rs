//! T02 — le FILTRE de la lecture scopée : `lire_requete_typee` ne valide plus un filtre pour
//! l'ignorer ensuite. Seul `filter={"plan": UUID}` est porté ; tout autre filtre, même accepté
//! par le schéma, est refusé AVANT l'autorité et le store ; le projet vient de l'autorité,
//! jamais de la requête.
//!
//! Chemin réel : `PlanModule::manifest()` → `descripteur_effectif` (le seul descripteur) →
//! `QuerySchema` → `parse_legacy` (celui du REST au pin) → `lire_requete_typee`. Le store est un
//! ESPION qui implémente le port étroit `LectureTachesScopee` : il compte les appels et leurs
//! arguments, sans mock-store ni base.
//!
//! Ce que ce témoin ne prouve PAS : le montage HTTP, `require_auth` (401), l'en-tête forgé. Ces
//! cas relèvent du témoin HTTP, qui appelle `lire_requete_typee` depuis `TaskPort::list_query`.
//!
//! Lancement (filtre unique, sans base externe) :
//! `cargo test --locked --offline --features obrain-backend,this-mount --test t02_filtre_hote`
//!
//! État : écrit, NON EXÉCUTÉ dans ce lot.
#![cfg(feature = "this-mount")]

use std::sync::Mutex;

use async_trait::async_trait;
use project_orchestrator::api::this_task_descripteur::{
    autoriser, descripteur_effectif, extraire_plan, lire_requete_typee, schema_task,
    AutoriteTaches, ErreurLecture, LectureTachesScopee, ProjetAutorise,
};
use project_orchestrator::neo4j::models::TaskNode;
use project_orchestrator::neo4j::{ChampTri, SensTri, TriTaches};
use this::descriptor::engine::query::parse_legacy;
use this::descriptor::framework::codes;
use this::descriptor::query::{FilterExpr, FilterOp, Query, QuerySchema, Untyped};
use this::descriptor::ContractError;
use this_module_plan::PlanModule;
use this_module_sdk::Module;
use uuid::Uuid;

#[derive(Debug, Clone, PartialEq)]
struct Appel {
    projet: Uuid,
    plan: Uuid,
    tri: TriTaches,
    limite: usize,
    decalage: usize,
}

/// Le store : il enregistre chaque appel scopé et rend la réponse réglée.
struct Espion {
    appels: Mutex<Vec<Appel>>,
    reponse: Option<(Vec<TaskNode>, usize)>,
}

impl Espion {
    fn repondant(reponse: Option<(Vec<TaskNode>, usize)>) -> Self {
        Self {
            appels: Mutex::new(Vec::new()),
            reponse,
        }
    }

    fn appels(&self) -> Vec<Appel> {
        self.appels.lock().unwrap().clone()
    }
}

#[async_trait]
impl LectureTachesScopee for Espion {
    async fn lire_taches_scopees(
        &self,
        projet: Uuid,
        plan: Uuid,
        tri: TriTaches,
        limite: usize,
        decalage: usize,
    ) -> anyhow::Result<Option<(Vec<TaskNode>, usize)>> {
        self.appels.lock().unwrap().push(Appel {
            projet,
            plan,
            tri,
            limite,
            decalage,
        });
        Ok(self.reponse.clone())
    }
}

/// Une autorité de FIXTURE : la session a ce projet, et le droit ou non. Pas un service
/// d'autorisation de production, et rien n'est lu dans une requête HTTP.
struct Autorite {
    projet: Uuid,
    droit: bool,
    plans_demandes: Mutex<Vec<Uuid>>,
}

impl Autorite {
    fn new(projet: Uuid, droit: bool) -> Self {
        Self {
            projet,
            droit,
            plans_demandes: Mutex::new(Vec::new()),
        }
    }

    fn demandes(&self) -> Vec<Uuid> {
        self.plans_demandes.lock().unwrap().clone()
    }
}

impl AutoriteTaches for Autorite {
    fn projet_pour_plan(&self, plan: Uuid) -> Result<ProjetAutorise, ContractError> {
        self.plans_demandes.lock().unwrap().push(plan);
        if self.droit {
            autoriser(&[self.projet], self.projet)
        } else {
            Err(ContractError::framework(codes::AUTH_FORBIDDEN))
        }
    }
}

fn schema() -> QuerySchema {
    let manifeste = serde_json::to_string(&PlanModule::manifest()).unwrap();
    schema_task(&descripteur_effectif(&manifeste).unwrap()).unwrap()
}

/// La requête telle que le REST la construit : `parse_legacy`, page 1-based.
// `ContractError` est le type d'erreur de l'hôte (152 octets), rendu tel quel par `parse_legacy`.
#[allow(clippy::result_large_err)]
fn requete(
    schema: &QuerySchema,
    filtre: Option<&str>,
    tri: Option<&str>,
    page: usize,
    limite: usize,
) -> Result<Query<Untyped>, ContractError> {
    parse_legacy(schema, filtre, tri, page, limite)
}

fn code_et_statut(e: &ContractError) -> (String, u16) {
    (e.code.as_str().to_string(), e.http_status_code().as_u16())
}

fn contrat(r: Result<(Vec<TaskNode>, usize), ErreurLecture>) -> ContractError {
    match r {
        Err(ErreurLecture::Contrat(e)) => e,
        autre => panic!("refus de contrat attendu : {autre:?}"),
    }
}

#[test]
fn plan_eq_est_le_seul_filtre_declare_dans_le_descripteur_effectif() {
    let schema = schema();
    let plan = Uuid::new_v4();
    assert!(requete(
        &schema,
        Some(&format!(r#"{{"plan": "{plan}"}}"#)),
        None,
        1,
        10
    )
    .is_ok());
    let refus = [
        // `In` sur plan : l'opérateur n'est pas déclaré.
        (
            format!(r#"{{"plan": ["{plan}", "{plan}"]}}"#),
            codes::QUERY_OP_NOT_ALLOWED,
        ),
        // `status` et `name` sont refusés par le descripteur effectif.
        (
            r#"{"status": "pending"}"#.to_string(),
            codes::QUERY_FIELD_NOT_FILTERABLE,
        ),
        (
            r#"{"name": "x"}"#.to_string(),
            codes::QUERY_FIELD_NOT_FILTERABLE,
        ),
        // Aucun `project_id` n'existe dans le schéma : le client ne peut pas en fournir un.
        (
            format!(r#"{{"project_id": "{plan}"}}"#),
            codes::QUERY_FIELD_NOT_FILTERABLE,
        ),
    ];
    for (filtre, code) in refus {
        let e = requete(&schema, Some(&filtre), None, 1, 10).expect_err(&filtre);
        assert_eq!(code_et_statut(&e), (code.to_string(), 400), "{filtre}");
    }
}

#[tokio::test]
async fn un_filtre_accepte_par_le_schema_mais_non_porte_est_refuse_avant_tout_appel() {
    // Ces filtres PASSENT `parse_legacy` : les champs de base `id` et `created_at` sont
    // filtrables. C'est l'écart que la contre-revue a relevé : ils étaient validés puis ignorés.
    let schema = schema();
    let plan = Uuid::new_v4();
    let cas = [
        (
            format!(r#"{{"id": "{}"}}"#, Uuid::new_v4()),
            codes::QUERY_FIELD_NOT_FILTERABLE,
        ),
        (
            r#"{"created_at>": "2026-01-01T00:00:00Z"}"#.to_string(),
            codes::QUERY_FIELD_NOT_FILTERABLE,
        ),
        (
            format!(r#"{{"plan": "{plan}", "id": "{}"}}"#, Uuid::new_v4()),
            codes::QUERY_MALFORMED_FILTER,
        ),
    ];
    for (filtre, code) in cas {
        let q = requete(&schema, Some(&filtre), None, 1, 10)
            .unwrap_or_else(|e| panic!("{filtre} doit passer le schéma : {e:?}"));
        let espion = Espion::repondant(Some((vec![], 0)));
        let autorite = Autorite::new(Uuid::new_v4(), true);
        let e = contrat(lire_requete_typee(&espion, &schema, &q, &autorite).await);
        assert_eq!(code_et_statut(&e), (code.to_string(), 400), "{filtre}");
        assert!(espion.appels().is_empty(), "{filtre} : store appelé");
        assert!(
            autorite.demandes().is_empty(),
            "{filtre} : autorité appelée"
        );
    }
}

#[tokio::test]
async fn sans_filtre_plan_ou_avec_un_plan_nul_la_lecture_est_refusee() {
    let schema = schema();
    let nul = Uuid::nil();
    let cas = [None, Some(format!(r#"{{"plan": "{nul}"}}"#))];
    for filtre in cas {
        let q = requete(&schema, filtre.as_deref(), None, 1, 10).unwrap();
        let espion = Espion::repondant(Some((vec![], 0)));
        let autorite = Autorite::new(Uuid::new_v4(), true);
        let e = contrat(lire_requete_typee(&espion, &schema, &q, &autorite).await);
        assert_eq!(
            code_et_statut(&e),
            (codes::QUERY_MALFORMED_FILTER.to_string(), 400),
            "{filtre:?}"
        );
        assert!(espion.appels().is_empty() && autorite.demandes().is_empty());
    }
}

#[tokio::test]
async fn un_tri_non_porte_est_refuse_en_400_avant_l_autorite() {
    // `status` n'est pas triable dans le descripteur effectif : le schéma le refuse déjà. Un
    // `Query` construit sans schéma (GraphQL/gRPC non vérifié) est refusé par notre garde.
    let schema = schema();
    let plan = Uuid::new_v4();
    let filtre = format!(r#"{{"plan": "{plan}"}}"#);
    let refus = requete(&schema, Some(&filtre), Some("status"), 1, 10).expect_err("status");
    assert_eq!(
        code_et_statut(&refus),
        (codes::QUERY_FIELD_NOT_SORTABLE.to_string(), 400)
    );
    let mut q = requete(&schema, Some(&filtre), None, 1, 10).unwrap();
    q.sort = vec![this::descriptor::query::SortSpec {
        field: "status".into(),
        dir: this::descriptor::query::SortDir::Asc,
    }];
    let espion = Espion::repondant(Some((vec![], 0)));
    let autorite = Autorite::new(Uuid::new_v4(), true);
    let e = contrat(lire_requete_typee(&espion, &schema, &q, &autorite).await);
    assert_eq!(
        code_et_statut(&e),
        (codes::QUERY_FIELD_NOT_SORTABLE.to_string(), 400)
    );
    assert!(espion.appels().is_empty() && autorite.demandes().is_empty());
}

#[tokio::test]
async fn sans_droit_la_lecture_est_refusee_en_403_avant_le_store() {
    let schema = schema();
    let plan = Uuid::new_v4();
    let filtre = format!(r#"{{"plan": "{plan}"}}"#);
    let q = requete(&schema, Some(&filtre), Some("priority"), 1, 10).unwrap();
    let espion = Espion::repondant(Some((vec![], 0)));
    let autorite = Autorite::new(Uuid::new_v4(), false);
    let e = contrat(lire_requete_typee(&espion, &schema, &q, &autorite).await);
    assert_eq!(code_et_statut(&e), (codes::AUTH_FORBIDDEN.to_string(), 403));
    assert_eq!(
        autorite.demandes(),
        vec![plan],
        "l'autorité décide sur CE plan"
    );
    assert!(
        espion.appels().is_empty(),
        "le store n'est pas appelé sans droit"
    );
}

#[tokio::test]
async fn un_plan_d_un_autre_projet_est_404_avec_un_seul_appel_scope() {
    let schema = schema();
    let plan = Uuid::new_v4();
    let projet_session = Uuid::new_v4();
    let filtre = format!(r#"{{"plan": "{plan}"}}"#);
    let q = requete(&schema, Some(&filtre), None, 1, 10).unwrap();
    // Le store répond `None` : le plan n'est pas dans le projet de la session.
    let espion = Espion::repondant(None);
    let autorite = Autorite::new(projet_session, true);
    let e = contrat(lire_requete_typee(&espion, &schema, &q, &autorite).await);
    assert_eq!(
        code_et_statut(&e),
        (codes::ENTITY_NOT_FOUND.to_string(), 404)
    );
    let appels = espion.appels();
    assert_eq!(appels.len(), 1, "un seul appel scopé");
    assert_eq!(appels[0].projet, projet_session, "projet de l'autorité");
    assert_eq!(appels[0].plan, plan);
}

#[tokio::test]
async fn la_page_2_triee_rend_le_vrai_total_en_un_seul_appel_scope() {
    let schema = schema();
    let plan = Uuid::new_v4();
    let projet_session = Uuid::new_v4();
    let filtre = format!(r#"{{"plan": "{plan}"}}"#);
    // Page 2 de 2 : décalage 2. Le total (5) n'est pas la taille de la page.
    let q = requete(&schema, Some(&filtre), Some("due_date:desc,priority"), 2, 2).unwrap();
    let page = vec![TaskNode::new("a".into()), TaskNode::new("b".into())];
    let espion = Espion::repondant(Some((page.clone(), 5)));
    let autorite = Autorite::new(projet_session, true);
    let (rendu, total) = lire_requete_typee(&espion, &schema, &q, &autorite)
        .await
        .expect("lecture hôte");
    assert_eq!((rendu.len(), total), (2, 5));
    assert_eq!(
        espion.appels(),
        vec![Appel {
            projet: projet_session,
            plan,
            tri: TriTaches {
                cles: vec![
                    (ChampTri::DateEcheance, SensTri::Desc),
                    (ChampTri::Priorite, SensTri::Asc),
                ],
            },
            limite: 2,
            decalage: 2,
        }],
        "exactement un appel, avec le projet de l'autorité et le tri typé"
    );
}

#[test]
fn extraire_plan_n_accepte_que_le_cmp_eq_sur_plan() {
    let plan = Uuid::new_v4();
    let eq = |champ: &str, op: FilterOp, valeur: serde_json::Value| FilterExpr::Cmp {
        field: champ.into(),
        op,
        value: valeur,
    };
    let bon = eq("plan", FilterOp::Eq, serde_json::json!(plan));
    assert_eq!(extraire_plan(Some(&bon)).unwrap(), plan);
    // Une référence `$context` n'est pas un UUID : refusée.
    let contexte = eq(
        "plan",
        FilterOp::Eq,
        serde_json::json!({"$context": "plan"}),
    );
    for refuse in [
        None,
        Some(&contexte),
        Some(&FilterExpr::And(vec![bon.clone()])),
        Some(&FilterExpr::Or(vec![bon.clone()])),
        Some(&FilterExpr::Not(Box::new(bon.clone()))),
    ] {
        let e = extraire_plan(refuse).expect_err("doit être refusé");
        assert_eq!(e.code.as_str(), codes::QUERY_MALFORMED_FILTER);
    }
    let autre_champ = eq("id", FilterOp::Eq, serde_json::json!(plan));
    assert_eq!(
        extraire_plan(Some(&autre_champ)).unwrap_err().code.as_str(),
        codes::QUERY_FIELD_NOT_FILTERABLE
    );
    let autre_op = eq("plan", FilterOp::Ne, serde_json::json!(plan));
    assert_eq!(
        extraire_plan(Some(&autre_op)).unwrap_err().code.as_str(),
        codes::QUERY_OP_NOT_ALLOWED
    );
}
