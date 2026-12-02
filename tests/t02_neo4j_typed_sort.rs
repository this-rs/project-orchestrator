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
    let graph = Neo4jClient::new(instance.uri(), "", "").await.unwrap();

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
    // ----------------------------------------------------------------------------------
    // CONTRAT HISTORIQUE de `/api/tasks` (`list_all_tasks_filtered`), conservé tel quel :
    // * plan inconnu  -> 200, page vide et total 0 : le plan est un FILTRE (`MATCH`), pas
    //   une autorisation, donc « invisible » ne veut pas dire 404 ;
    // * `sort_by` inconnu -> ACCEPTÉ (pas de refus). MESURÉ : l'ordre n'est PAS celui
    //   par défaut (défaut 30,50,20,10,40 ; inconnu 30,10,20,50,40), cf. l'assertion plus bas.
    // Un 404 ou un 400 propre à une nouvelle route This ne se transpose pas ici sans
    // décision produit : ces deux-là sont le contrat de l'ancienne route et restent.
    // ----------------------------------------------------------------------------------
    let inconnu = Uuid::new_v4();
    let (page_inconnue, total_inconnu) = graph
        .list_all_tasks_filtered(
            Some(inconnu),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            100,
            0,
            None,
            "desc",
        )
        .await
        .unwrap();
    assert!(page_inconnue.is_empty(), "plan inconnu : page vide");
    assert_eq!(total_inconnu, 0, "plan inconnu : total 0");

    let defaut = graph
        .list_all_tasks_filtered(
            Some(plan.id),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            100,
            0,
            None,
            "desc",
        )
        .await
        .unwrap()
        .0;
    let tri_inconnu = graph
        .list_all_tasks_filtered(
            Some(plan.id),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            100,
            0,
            Some("ghost"),
            "desc",
        )
        .await
        .unwrap()
        .0;
    let defaut_ids: Vec<Uuid> = defaut.iter().map(|t| t.task.id).collect();
    let inconnu_ids: Vec<Uuid> = tri_inconnu.iter().map(|t| t.task.id).collect();
    assert_eq!(defaut_ids.len(), 5, "le plan porte ses 5 tâches");
    // MESURÉ (Neo4j 5.26.20, fixture ci-dessus) : un `sort_by` inconnu est ACCEPTÉ (pas de
    // refus) mais son ordre N'EST PAS celui par défaut.
    //   défaut (`sort_by = None`) : 30, 50, 20, 10, 40
    //   inconnu (`sort_by = "ghost"`) : 30, 10, 20, 50, 40
    // Cause, `src/neo4j/task.rs` : la branche `_` du `match` porte déjà
    // « COALESCE(t.priority, 0) DESC, t.created_at », et `order_dir` vaut « DESC » dès que
    // `sort_by.is_some()` ; le défaut, lui, n'ajoute AUCUNE direction (`order_dir = ""`,
    // direction implicite ASC). Le second critère s'inverse donc.
    // L'assertion porte sur l'ENSEMBLE, pas sur l'ordre : elle ne fige pas ce défaut et ne
    // casse pas le jour où quelqu'un aligne le repli sur le défaut.
    assert_eq!(
        inconnu_ids.len(),
        5,
        "repli : la page est complète, pas refusée"
    );
    let mut trie = inconnu_ids.clone();
    let mut defaut_trie = defaut_ids.clone();
    trie.sort();
    defaut_trie.sort();
    assert_eq!(
        trie, defaut_trie,
        "repli : le même ensemble de tâches, sans refus"
    );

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

        // Porteur de SESSION, pas une liste de droits : il dit seulement « session
        // authentifiée dont le projet est celui-ci ». Aucun refus n'est asserté ici, parce
        // que la politique PO n'a AUCUN droit par projet (mesuré) et qu'en inventer un est
        // une décision produit, hors de ce témoin.
        struct Session(Uuid);
        impl AutoriteTaches for Session {
            fn projet_pour_plan(&self, _plan: Uuid) -> Result<ProjetAutorise, ContractError> {
                autoriser(&[self.0], self.0)
            }
        }

        let manifeste = serde_json::to_string(&PlanModule::manifest()).unwrap();
        let desc = descripteur_effectif(&manifeste).unwrap();
        let schema = schema_task(&desc).unwrap();
        let entite = desc.entity("task").expect("entité task");
        let autorite = Session(project_id);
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
    }
}
