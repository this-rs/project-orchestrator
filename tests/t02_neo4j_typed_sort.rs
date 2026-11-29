use chrono::{NaiveDate, Utc};
use neo4rs::query;
use project_orchestrator::neo4j::{
    models::{PlanNode, ProjectNode, TaskNode},
    ChampTri, Neo4jClient, PlanStore, SensTri, TriTaches,
};
use serde_json::json;
use uuid::Uuid;

// Le helper partagé D02b/T02 : un Neo4j jetable, attesté, vide, nettoyé.
// Déclaré par un chemin explicite pour ne pas embarquer `harness`/`metamorphic`
// dans ce binaire ; il est aussi publié par `tests/common/mod.rs`.
#[path = "common/throwaway.rs"]
mod throwaway;
use throwaway::{assert_fresh, Throwaway};

// The name matches the Architecture disposable runner's exact test filter.
#[tokio::test]
#[ignore = "starts its own disposable Neo4j: needs Docker"]
async fn a_scoped_neo4j_page_preserves_the_visible_plan_and_total() {
    // L'instance est créée PAR CE TEST : port dynamique choisi par Docker
    // (`-p 127.0.0.1::7687`), label aléatoire relu par `docker inspect`, supprimée
    // au drop par son identifiant. Aucune base existante n'est nommée, aucune URI
    // fournie par l'appelant.
    let instance = Throwaway::start().await;

    // VACUITÉ avant toute écriture, sur une connexion NUE : `Neo4jClient::new`
    // appelle `init_schema`, qui écrit des contraintes. Une base non vide (nœud,
    // relation ou contrainte) est refusée ici, sans avoir rien écrit.
    let raw = instance.graph().await;
    assert_fresh(&raw).await;

    // Le client de PO, une fois la base prouvée neuve.
    let graph = Neo4jClient::new(&instance.uri, "", "").await.unwrap();

    let project_id = Uuid::new_v4();
    let project: ProjectNode = serde_json::from_value(json!({
        "id": project_id,
        "name": "T02 typed sort",
        "slug": format!("t02-sort-{project_id}"),
        "created_at": Utc::now(),
        "profile": "work",
        "watch_enabled": false,
    }))
    .unwrap();
    graph.create_project(&project).await.unwrap();
    let plan = PlanNode::new_for_project(
        "T02 typed sort".into(),
        "Disposable fixture".into(),
        "fixture".into(),
        1,
        project_id,
    );
    graph.create_plan(&plan).await.unwrap();

    let early = NaiveDate::from_ymd_opt(2027, 1, 15).unwrap();
    let late = NaiveDate::from_ymd_opt(2027, 3, 21).unwrap();
    for (id, priority, due_date) in [
        (50, Some(0), Some(early)),
        (20, Some(0), None),
        (40, Some(-2), Some(late)),
        (30, Some(5), Some(early)),
        (10, None, None),
    ] {
        let mut task = TaskNode::new(format!("Task {id}"));
        task.id = Uuid::from_u128(id);
        task.priority = priority;
        task.due_date = due_date;
        graph.create_task(plan.id, &task).await.unwrap();
    }

    // Normal creation writes "" and 0 for missing values. Only the fixture uses a
    // raw write to make row 10 stand for an older record with missing properties.
    let mut result = raw
        .execute(
            query(
                "MATCH (p:Plan {id: $plan_id})-[:HAS_TASK]->(n:Task {id: $missing_id})
                 MATCH (p)-[:HAS_TASK]->(e:Task {id: $empty_id})
                 REMOVE n.due_date, n.priority
                 RETURN n.due_date IS NULL AS date_missing,
                        n.priority IS NULL AS priority_missing,
                        e.due_date = '' AS date_empty",
            )
            .param("plan_id", plan.id.to_string())
            .param("missing_id", Uuid::from_u128(10).to_string())
            .param("empty_id", Uuid::from_u128(20).to_string()),
        )
        .await
        .unwrap();
    let row = result.next().await.unwrap().expect("scoped fixture rows");
    for condition in ["date_missing", "priority_missing", "date_empty"] {
        assert!(row.get::<bool>(condition).unwrap(), "{condition}");
    }
    assert!(result.next().await.unwrap().is_none());

    let store: &dyn PlanStore = &graph;
    let read = |keys, limit, offset| {
        store.list_plan_tasks_scoped(project_id, plan.id, TriTaches { cles: keys }, limit, offset)
    };

    // The two absent dates straddle a page boundary. Their raw representations
    // differ, but their order is by ascending UUID, in either direction.
    for (direction, expected) in [
        (SensTri::Asc, [30_u128, 50, 40, 10, 20]),
        (SensTri::Desc, [40_u128, 30, 50, 10, 20]),
    ] {
        for (page_index, ids) in expected.chunks(2).enumerate() {
            let (page, total) = read(vec![(ChampTri::DateEcheance, direction)], 2, page_index * 2)
                .await
                .unwrap()
                .expect("visible plan");
            assert_eq!(total, expected.len(), "{direction:?}");
            assert!(
                page.iter().map(|t| t.id.as_u128()).eq(ids.iter().copied()),
                "{direction:?}, page {page_index}: {page:?}"
            );
            assert!(page
                .iter()
                .all(|t| { t.due_date.is_none() == matches!(t.id.as_u128(), 10 | 20) }));
        }
    }

    // Negative, missing, zero and positive priorities distinguish the two keys.
    let composed = vec![
        (ChampTri::Priorite, SensTri::Asc),
        (ChampTri::DateEcheance, SensTri::Desc),
    ];
    let cases: &[(usize, usize, &[u128])] = &[
        (2, 0, &[40, 50]),
        (2, 2, &[10, 20]),
        (2, 4, &[30]),
        (usize::MAX, 1, &[50, 10, 20, 30]),
        (2, usize::MAX, &[]),
        (usize::MAX, usize::MAX, &[]),
        (0, 1, &[]),
    ];
    for &(limit, offset, ids) in cases {
        let (page, total) = read(composed.clone(), limit, offset)
            .await
            .unwrap()
            .expect("visible plan");
        assert_eq!(total, 5, "limit={limit}, offset={offset}");
        assert!(
            page.iter().map(|t| t.id.as_u128()).eq(ids.iter().copied()),
            "limit={limit}, offset={offset}: {page:?}"
        );
    }

    // Le même tri passe par le chemin de l'hôte : `query_from_args` (this) construit la requête
    // typée, `lire_requete_typee` (PO) la revérifie avec le descripteur effectif commun, puis
    // appelle le store. Attendu : priorité ASC puis date DESC, égalités par id, nuls à la fin.
    #[cfg(feature = "this-mount")]
    {
        use project_orchestrator::api::this_task_descripteur::{
            autoriser, descripteur_effectif, lire_requete_typee, schema_task, AutoriteTaches,
            ProjetAutorise,
        };
        use this::core::query::query_from_args;
        use this::descriptor::ContractError;
        use this_module_plan::PlanModule;
        use this_module_sdk::Module;

        // Autorité de fixture : la session a CE projet et le droit de lister. Pas un service
        // d'autorisation de production.
        struct Autorite(Uuid);
        impl AutoriteTaches for Autorite {
            fn projet_pour_plan(&self, _plan: Uuid) -> Result<ProjetAutorise, ContractError> {
                autoriser(&[self.0], self.0)
            }
        }

        let manifeste = serde_json::to_string(&PlanModule::manifest()).unwrap();
        let desc = descripteur_effectif(&manifeste).unwrap();
        let schema = schema_task(&desc).unwrap();
        let entite = desc.entity("task").expect("entité task");
        let autorite = Autorite(project_id);
        let attendu: [&[u128]; 3] = [&[40, 50], &[10, 20], &[30]];
        for (page_index, ids) in attendu.iter().enumerate() {
            let requete = query_from_args(
                Some(entite),
                Some(json!({"plan": plan.id})),
                Some("priority,-due_date"),
                Some(2),
                Some((page_index * 2) as u32),
            )
            .expect("tri et filtre valides par l'hôte");
            let (page, total) = lire_requete_typee(&graph, &schema, &requete, &autorite)
                .await
                .expect("lecture hôte");
            assert_eq!(total, 5, "hôte, page {page_index}");
            assert!(
                page.iter().map(|t| t.id.as_u128()).eq(ids.iter().copied()),
                "hôte, page {page_index}: {page:?}"
            );
        }
        // Un plan d'un AUTRE projet est invisible : 404, pas une page vide.
        let autre_projet = Autorite(Uuid::new_v4());
        let requete = query_from_args(
            Some(entite),
            Some(json!({"plan": plan.id})),
            None,
            Some(2),
            None,
        )
        .expect("filtre valide par l'hôte");
        match lire_requete_typee(&graph, &schema, &requete, &autre_projet).await {
            Err(project_orchestrator::api::this_task_descripteur::ErreurLecture::Contrat(e)) => {
                assert_eq!(e.http_status_code().as_u16(), 404)
            }
            autre => panic!("plan d'un autre projet : 404 attendu, obtenu {autre:?}"),
        }
    }
}
