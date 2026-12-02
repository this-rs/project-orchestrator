//! T02 — la lecture scopée `PlanStore::list_plan_tasks_scoped`.
//!
//! Contrat :
//! * `None` = portée invisible (projet absent, plan absent, plan d'un autre projet, plan
//!   sans projet) ;
//! * `Some((page, total))` = visible (un plan sans tâche est `Some` vide) ; `total` fiable ;
//!   tri `COALESCE(priority,0) DESC, created_at ASC, id ASC` ;
//! * l'identité projet est **attestée** par l'hôte.
//!
//! Ce fichier contient :
//! * le témoin mock (le défaut `Err(non porté)`), sans base ;
//! * la suite **Obrain réelle** (`feature obrain-backend`) : de vrais `ObrainGraphStore`
//!   sur un `TempDir` neuf par scénario, sous-dossier `base` créé par l'ouverture, fermeture
//!   puis réouverture en `Creation::Interdite`. Aucune source ni URI externe.
//!
//! Lancement (filtre unique, sans base externe) :
//! `cargo test --locked --offline --features obrain-backend,mock-store --test t02_port_scoped_ouvert`
//!
//! **Neo4j : aucun test ici.** Le helper de conteneur neuf D02b (identité attestée, sans
//! `DETACH DELETE`, sans port réservé, sans URL fournie par l'appelant) n'existe pas dans
//! l'arbre ; `tests/common/harness.rs` (`Cleanup`, marqueur `__Harnais`, `NEO4J_URI`) ne
//! satisfait pas ces conditions et n'est pas dupliqué. Cas qui restent dus sur Neo4j, une
//! fois D02b disponible, avec les mêmes scénarios que ci-dessous : plan vide `Some`, projet
//! inconnu `None`, plan de B demandé par A `None`, tri exact (ties, priorité absente),
//! 150 tâches pages 100/50/vide, double appartenance (propriété ET arête), déliaison puis
//! rattachement A→B, et l'ordre réel de `collect` après `WITH … ORDER BY`.

#[cfg(feature = "mock-store")]
use project_orchestrator::neo4j::mock::MockGraphStore;
use project_orchestrator::neo4j::{PlanStore, TriTaches};
use uuid::Uuid;

/// Le mock hérite du défaut `Err(non porté)` : pas de réponse inventée.
#[cfg(feature = "mock-store")]
#[tokio::test]
async fn la_primitive_scopee_est_non_portee_sur_le_mock() {
    let store = MockGraphStore::new();
    let r = store
        .list_plan_tasks_scoped(Uuid::new_v4(), Uuid::new_v4(), TriTaches::default(), 100, 0)
        .await;
    assert!(r.is_err());
    assert!(r.unwrap_err().to_string().contains("non porté"));
}

#[cfg(feature = "obrain-backend")]
mod obrain_reel {
    use std::path::Path;

    use chrono::{NaiveDate, TimeZone, Utc};
    use project_orchestrator::neo4j::models::*;
    use project_orchestrator::neo4j::traits::*;
    use project_orchestrator::neo4j::{ChampTri, SensTri, TriTaches};
    use project_orchestrator::obrain::{Creation, ObrainGraphStore, MARQUEUR_PO, SCHEMA_PO};
    use uuid::Uuid;

    type Lecture = Option<(Vec<TaskNode>, usize)>;

    async fn open(path: &Path, creation: Creation) -> ObrainGraphStore {
        let path = path.to_path_buf();
        tokio::task::spawn_blocking(move || ObrainGraphStore::open(path, creation))
            .await
            .unwrap()
            .unwrap()
    }

    fn projet(nom: &str) -> ProjectNode {
        let id = Uuid::new_v4();
        ProjectNode {
            id,
            name: format!("{nom} {id}"),
            slug: format!("{nom}-{id}"),
            root_path: String::new(),
            description: None,
            created_at: Utc::now(),
            last_synced: None,
            analytics_computed_at: None,
            last_co_change_computed_at: None,
            default_note_energy: None,
            scaffolding_override: None,
            sharing_policy: None,
            watch_enabled: false,
            profile: Default::default(),
        }
    }

    fn un_plan(projet: Option<Uuid>) -> PlanNode {
        PlanNode {
            id: Uuid::new_v4(),
            title: "plan".into(),
            description: "d".into(),
            status: PlanStatus::Draft,
            created_at: Utc::now(),
            created_by: "test".into(),
            priority: 1,
            project_id: projet,
            execution_context: None,
            persona: None,
        }
    }

    /// Tâche à identité, priorité (éventuellement absente) et date maîtrisées.
    fn tache(id: u128, priority: Option<i32>, secondes: i64) -> TaskNode {
        TaskNode {
            id: Uuid::from_u128(id),
            title: Some(format!("t{id}")),
            description: format!("tâche {id}"),
            status: TaskStatus::Pending,
            assigned_to: None,
            interrupted_at: None,
            interrupted_reason: None,
            priority,
            tags: vec![],
            acceptance_criteria: vec![],
            affected_files: vec![],
            estimated_complexity: None,
            actual_complexity: None,
            due_date: None,
            estimated_minutes: None,
            created_at: Utc.timestamp_opt(1_700_000_000 + secondes, 0).unwrap(),
            updated_at: None,
            started_at: None,
            completed_at: None,
            frustration_score: 0.0,
            execution_context: None,
            persona: None,
            prompt_cache: None,
        }
    }

    async fn lire(
        s: &ObrainGraphStore,
        projet: Uuid,
        plan: Uuid,
        lim: usize,
        off: usize,
    ) -> Lecture {
        s.list_plan_tasks_scoped(projet, plan, TriTaches::default(), lim, off)
            .await
            .unwrap()
    }

    async fn lire_avec(
        s: &ObrainGraphStore,
        projet: Uuid,
        plan: Uuid,
        tri: TriTaches,
        lim: usize,
        off: usize,
    ) -> Lecture {
        s.list_plan_tasks_scoped(projet, plan, tri, lim, off)
            .await
            .unwrap()
    }

    fn ids(page: &[TaskNode]) -> Vec<Uuid> {
        page.iter().map(|t| t.id).collect()
    }

    fn est_none(l: &Lecture) -> bool {
        l.is_none()
    }

    /// Plan sans tâche : `Some` vide, total 0 ; projet inconnu, plan inconnu : `None`.
    /// Avant et après réouverture d'une base neuve.
    #[tokio::test]
    async fn plan_vide_some_projet_ou_plan_invalide_none_avant_et_apres_reouverture() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let (a, b) = (projet("a"), projet("b"));
        let vide = un_plan(Some(a.id));
        let chez_b = un_plan(Some(b.id));
        {
            let s = open(&base, Creation::Permise).await;
            s.create_project(&a).await.unwrap();
            s.create_project(&b).await.unwrap();
            s.create_plan(&vide).await.unwrap();
            s.create_plan(&chez_b).await.unwrap();
            s.create_task(chez_b.id, &tache(1, Some(1), 0))
                .await
                .unwrap();
            s.close().await.unwrap();
        }
        for tour in 0..2 {
            let s = open(&base, Creation::Interdite).await;
            let l = lire(&s, a.id, vide.id, 100, 0).await;
            let (page, total) = l.expect("plan vide visible : Some");
            assert!(page.is_empty() && total == 0, "tour {tour}");
            assert!(est_none(&lire(&s, Uuid::new_v4(), vide.id, 100, 0).await));
            assert!(est_none(&lire(&s, a.id, Uuid::new_v4(), 100, 0).await));
            // Plan de B, projet attesté A : invisible, pas `Some(vide)`.
            assert!(
                est_none(&lire(&s, a.id, chez_b.id, 100, 0).await),
                "tour {tour}"
            );
            // Le porteur de B voit sa tâche.
            let (p, t) = lire(&s, b.id, chez_b.id, 100, 0).await.unwrap();
            assert_eq!((p.len(), t), (1, 1));
            s.close().await.unwrap();
        }
    }

    /// Tri exact : priorité décroissante (absente = 0, négative en dernier), puis date
    /// croissante, puis id croissant ; ties complets départagés par l'id. Insertion
    /// volontairement désordonnée.
    #[tokio::test]
    async fn tri_exact_ties_et_priorite_absente_avant_et_apres_reouverture() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let a = projet("a");
        let plan = un_plan(Some(a.id));
        // Attendu (`ordre_du_plan`, src/obrain/task.rs : id CROISSANT en dernier recours) :
        // t1 (9) ; t2 puis t3 (5, même date : le plus petit id d'abord) ; t4 (5, plus
        // tard) ; t5 puis t6 (None ≡ 0 ≡ Some(0), même date, id croissant) ; t7 (-3).
        let attendu: Vec<Uuid> = [1u128, 2, 3, 4, 5, 6, 7].map(Uuid::from_u128).to_vec();
        {
            let s = open(&base, Creation::Permise).await;
            s.create_project(&a).await.unwrap();
            s.create_plan(&plan).await.unwrap();
            for t in [
                tache(4, Some(5), 20),
                tache(6, Some(0), 1),
                tache(2, Some(5), 10),
                tache(7, Some(-3), 0),
                tache(1, Some(9), 100),
                tache(5, None, 1),
                tache(3, Some(5), 10),
            ] {
                s.create_task(plan.id, &t).await.unwrap();
            }
            let (page, total) = lire(&s, a.id, plan.id, 100, 0).await.unwrap();
            assert_eq!((ids(&page), total), (attendu.clone(), 7));
            s.close().await.unwrap();
        }
        let s = open(&base, Creation::Interdite).await;
        let (page, total) = lire(&s, a.id, plan.id, 100, 0).await.unwrap();
        assert_eq!((ids(&page), total), (attendu.clone(), 7));
        // La page est une tranche de cet ordre, total constant.
        let (p, t) = lire(&s, a.id, plan.id, 3, 2).await.unwrap();
        assert_eq!((ids(&p), t), (attendu[2..5].to_vec(), 7));
        // L'ordre de la primitive est celui de `get_plan_tasks`.
        let brut = s.get_plan_tasks(plan.id).await.unwrap();
        assert_eq!(ids(&brut), attendu);
        s.close().await.unwrap();
    }

    /// 150 tâches : pages 100 puis 50, page vide au-delà, total 150 partout, avant et
    /// après réouverture. L'oracle est le tri du contrat recalculé ici, pas le code testé.
    #[tokio::test]
    async fn cent_cinquante_taches_pages_100_50_et_vide_avant_et_apres_reouverture() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let a = projet("a");
        let plan = un_plan(Some(a.id));
        let taches: Vec<TaskNode> = (1..=150u128)
            .map(|i| {
                let prio = if i % 13 == 0 {
                    None
                } else {
                    Some((i % 5) as i32)
                };
                tache(i, prio, ((i * 3) % 17) as i64)
            })
            .collect();
        let mut oracle = taches.clone();
        oracle.sort_by(|x, y| {
            y.priority
                .unwrap_or(0)
                .cmp(&x.priority.unwrap_or(0))
                .then(x.created_at.cmp(&y.created_at))
                .then(x.id.cmp(&y.id))
        });
        let attendu = ids(&oracle);
        {
            let s = open(&base, Creation::Permise).await;
            s.create_project(&a).await.unwrap();
            s.create_plan(&plan).await.unwrap();
            for t in taches.iter().rev() {
                s.create_task(plan.id, t).await.unwrap();
            }
            s.close().await.unwrap();
        }
        for tour in 0..2 {
            let s = open(&base, Creation::Interdite).await;
            let (p1, t1) = lire(&s, a.id, plan.id, 100, 0).await.unwrap();
            let (p2, t2) = lire(&s, a.id, plan.id, 100, 100).await.unwrap();
            assert_eq!(
                (p1.len(), p2.len(), t1, t2),
                (100, 50, 150, 150),
                "tour {tour}"
            );
            let mut tout = ids(&p1);
            tout.extend(ids(&p2));
            assert_eq!(tout, attendu, "tour {tour}");
            for off in [150usize, 151, 10_000, usize::MAX] {
                let (p, t) = lire(&s, a.id, plan.id, 100, off).await.unwrap();
                assert!(p.is_empty() && t == 150, "offset {off}, tour {tour}");
            }
            let (p, t) = lire(&s, a.id, plan.id, 0, 0).await.unwrap();
            assert!(p.is_empty() && t == 150, "limite 0");
            let (p, t) = lire(&s, a.id, plan.id, usize::MAX, 140).await.unwrap();
            assert_eq!((p.len(), t), (10, 150), "limite géante, borne saturée");
            s.close().await.unwrap();
        }
    }

    /// Double appartenance, PARCOURS COMMUN aux deux moteurs : le `HAS_PLAN` de A est
    /// établi par un `link` explicite avant le `link` vers B. Deux arêtes, un double `link`
    /// ne duplique rien : A et B voient une seule ligne, un tiers jamais.
    #[tokio::test]
    async fn double_appartenance_par_aretes_etablies_avant_et_apres_reouverture() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let (a, b, c) = (projet("a"), projet("b"), projet("c"));
        let plan = un_plan(Some(a.id));
        {
            let s = open(&base, Creation::Permise).await;
            for p in [&a, &b, &c] {
                s.create_project(p).await.unwrap();
            }
            s.create_plan(&plan).await.unwrap();
            s.create_task(plan.id, &tache(1, Some(1), 0)).await.unwrap();
            s.link_plan_to_project(plan.id, a.id).await.unwrap(); // HAS_PLAN A établi
            s.link_plan_to_project(plan.id, b.id).await.unwrap();
            s.link_plan_to_project(plan.id, b.id).await.unwrap(); // double lien
            s.close().await.unwrap();
        }
        let s = open(&base, Creation::Interdite).await;
        for projet_id in [a.id, b.id] {
            let (page, total) = lire(&s, projet_id, plan.id, 10, 0).await.unwrap();
            assert_eq!(
                (page.len(), total),
                (1, 1),
                "doublon de lien : une seule ligne"
            );
        }
        assert!(est_none(&lire(&s, c.id, plan.id, 10, 0).await));
        s.close().await.unwrap();
    }

    /// Déliaison puis rattachement A→B, PARCOURS COMMUN : `link(A)` établit le `HAS_PLAN`
    /// avant l'`unlink`, puis `link(B)`. PAS de transaction entre les deux écritures :
    /// on lit à chaque palier de l'état réel. Avant : A voit, B non. Au milieu
    /// (déliée) : ni A ni B (plan sans projet). Après : B voit, A non. Aucune tâche
    /// servie hors portée à aucun palier, y compris après réouverture.
    #[tokio::test]
    async fn deliaison_puis_rattachement_a_vers_b_palier_par_palier() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let (a, b) = (projet("a"), projet("b"));
        let plan = un_plan(Some(a.id));
        let s = open(&base, Creation::Permise).await;
        s.create_project(&a).await.unwrap();
        s.create_project(&b).await.unwrap();
        s.create_plan(&plan).await.unwrap();
        s.create_task(plan.id, &tache(1, Some(1), 0)).await.unwrap();
        s.link_plan_to_project(plan.id, a.id).await.unwrap(); // HAS_PLAN A établi

        // Avant.
        assert_eq!(lire(&s, a.id, plan.id, 10, 0).await.unwrap().1, 1);
        assert!(est_none(&lire(&s, b.id, plan.id, 10, 0).await));

        // Milieu : retrait fait, association pas encore.
        s.unlink_plan_from_project(plan.id).await.unwrap();
        assert!(
            est_none(&lire(&s, a.id, plan.id, 10, 0).await),
            "A hors scope"
        );
        assert!(
            est_none(&lire(&s, b.id, plan.id, 10, 0).await),
            "B pas encore"
        );
        s.close().await.unwrap();

        // Le milieu survit à la réouverture ; puis association à B.
        let s = open(&base, Creation::Interdite).await;
        assert!(est_none(&lire(&s, a.id, plan.id, 10, 0).await));
        assert!(est_none(&lire(&s, b.id, plan.id, 10, 0).await));
        s.link_plan_to_project(plan.id, b.id).await.unwrap();
        assert!(
            est_none(&lire(&s, a.id, plan.id, 10, 0).await),
            "A jamais servi"
        );
        assert_eq!(lire(&s, b.id, plan.id, 10, 0).await.unwrap().1, 1);
        s.close().await.unwrap();

        let s = open(&base, Creation::Interdite).await;
        assert!(est_none(&lire(&s, a.id, plan.id, 10, 0).await));
        assert_eq!(lire(&s, b.id, plan.id, 10, 0).await.unwrap().1, 1);
        s.close().await.unwrap();
    }

    /// Suppression de projet, deux bases distinctes.
    ///
    /// 1. Base avec tâches : un projet B qui porte un plan → `delete_project` REFUSE
    ///    (cascade non portée sur Obrain), nommément ; B, le plan et ses trois tâches
    ///    restent intacts et visibles de A et de B. Base fermée.
    /// 2. Base NEUVE contenant seulement A, C et un plan d'A sans tâche : la garde de
    ///    `delete_project` (`src/obrain/project.rs`) exige `node_count == projets + plans`,
    ///    toute tâche dans la base la ferait refuser. C existe et est déjà hors portée
    ///    AVANT la suppression ; A lit `Some(vide, 0)` ; après, C est absent et A lit le
    ///    même plan vide. La page non vide et la parité des ordres sont prouvées ailleurs.
    #[tokio::test]
    async fn projet_supprime_cascade_refusee_et_projet_vide_supprime() {
        // 1. Cascade refusée, trois tâches intactes.
        {
            let dir = tempfile::tempdir().unwrap();
            let base = dir.path().join("base");
            let (a, b) = (projet("a"), projet("b"));
            let plan = un_plan(Some(a.id));
            let s = open(&base, Creation::Permise).await;
            s.create_project(&a).await.unwrap();
            s.create_project(&b).await.unwrap();
            s.create_plan(&plan).await.unwrap();
            for i in 1..=3u128 {
                s.create_task(plan.id, &tache(i, Some(i as i32), i as i64))
                    .await
                    .unwrap();
            }
            s.link_plan_to_project(plan.id, a.id).await.unwrap();
            s.link_plan_to_project(plan.id, b.id).await.unwrap();

            let refus = s.delete_project(b.id, &b.name).await.unwrap_err();
            let refus = format!("{refus:#}");
            assert!(
                refus.contains("cascade") && refus.contains("non porté"),
                "{refus}"
            );
            assert!(s.get_project(b.id).await.unwrap().is_some(), "B intact");
            let attendu: Vec<Uuid> = [3u128, 2, 1].map(Uuid::from_u128).to_vec();
            for porteur in [a.id, b.id] {
                let (page, total) = lire(&s, porteur, plan.id, 10, 0).await.unwrap();
                assert_eq!((ids(&page), total), (attendu.clone(), 3), "tâches intactes");
            }
            s.close().await.unwrap();
        }

        // 2. Base neuve : A, C, un plan d'A sans tâche.
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let (a, c) = (projet("a"), projet("c"));
        let plan = un_plan(Some(a.id));
        let s = open(&base, Creation::Permise).await;
        s.create_project(&a).await.unwrap();
        s.create_project(&c).await.unwrap();
        s.create_plan(&plan).await.unwrap();

        assert!(s.get_project(c.id).await.unwrap().is_some(), "C existe");
        assert!(
            est_none(&lire(&s, c.id, plan.id, 10, 0).await),
            "C déjà hors portée avant la suppression"
        );
        let (page, total) = lire(&s, a.id, plan.id, 10, 0).await.unwrap();
        assert!(page.is_empty() && total == 0, "A : Some(vide, 0) avant");

        s.delete_project(c.id, &c.name).await.unwrap();

        assert!(s.get_project(c.id).await.unwrap().is_none(), "C supprimé");
        assert!(est_none(&lire(&s, c.id, plan.id, 10, 0).await), "C absent");
        let (page, total) = lire(&s, a.id, plan.id, 10, 0).await.unwrap();
        assert!(page.is_empty() && total == 0, "A : même plan vide après");
        s.close().await.unwrap();
    }

    /// Tri par défaut : la page relue est exactement l'ordre de `get_plan_tasks` (ordre
    /// historique PO), avant et après réouverture.
    #[tokio::test]
    async fn tri_defaut_egal_a_get_plan_tasks_avant_et_apres_reouverture() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let a = projet("a");
        let plan = un_plan(Some(a.id));
        {
            let s = open(&base, Creation::Permise).await;
            s.create_project(&a).await.unwrap();
            s.create_plan(&plan).await.unwrap();
            for t in [
                tache(9, Some(2), 5),
                tache(3, None, 1),
                tache(7, Some(2), 5),
                tache(1, Some(-1), 0),
                tache(5, Some(4), 9),
                tache(2, Some(2), 5),
            ] {
                s.create_task(plan.id, &t).await.unwrap();
            }
            let brut = ids(&s.get_plan_tasks(plan.id).await.unwrap());
            let (page, _) = lire(&s, a.id, plan.id, 100, 0).await.unwrap();
            assert_eq!(ids(&page), brut, "tri par défaut = get_plan_tasks");
            s.close().await.unwrap();
        }
        let s = open(&base, Creation::Interdite).await;
        let brut = ids(&s.get_plan_tasks(plan.id).await.unwrap());
        let (page, total) = lire(&s, a.id, plan.id, 100, 0).await.unwrap();
        assert_eq!((ids(&page), total), (brut, 6), "après réouverture");
        s.close().await.unwrap();
    }

    /// `due_date` : les nuls passent AVANT les valeurs dans les DEUX sens (règle explicite,
    /// identique à `x IS NULL ASC` côté Neo4j). Ties de date départagés par `id` ASC, y
    /// compris en sens décroissant (`id` reste ASC).
    #[tokio::test]
    async fn tri_date_echeance_nuls_avant_valeurs_dans_les_deux_sens() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let a = projet("a");
        let plan = un_plan(Some(a.id));
        let d1 = NaiveDate::from_ymd_opt(2026, 3, 1).unwrap();
        let d2 = NaiveDate::from_ymd_opt(2026, 1, 15).unwrap();
        let s = open(&base, Creation::Permise).await;
        s.create_project(&a).await.unwrap();
        s.create_plan(&plan).await.unwrap();
        let mut t1 = tache(1, Some(0), 0);
        t1.due_date = Some(d1);
        let t2 = tache(2, Some(0), 0); // due_date None
        let mut t3 = tache(3, Some(0), 0);
        t3.due_date = Some(d2);
        let mut t4 = tache(4, Some(0), 0);
        t4.due_date = Some(d1);
        for t in [&t4, &t2, &t1, &t3] {
            s.create_task(plan.id, t).await.unwrap();
        }
        let asc = TriTaches {
            cles: vec![(ChampTri::DateEcheance, SensTri::Asc)],
        };
        let desc = TriTaches {
            cles: vec![(ChampTri::DateEcheance, SensTri::Desc)],
        };
        let (p, _) = lire_avec(&s, a.id, plan.id, asc, 100, 0).await.unwrap();
        let attendu_asc: Vec<Uuid> = [3u128, 1, 4, 2].map(Uuid::from_u128).to_vec();
        assert_eq!(ids(&p), attendu_asc, "asc : d2, d1 (id 1), d1 (id 4), nul");
        let (p, _) = lire_avec(&s, a.id, plan.id, desc, 100, 0).await.unwrap();
        let attendu_desc: Vec<Uuid> = [1u128, 4, 3, 2].map(Uuid::from_u128).to_vec();
        assert_eq!(
            ids(&p),
            attendu_desc,
            "desc : d1 (id 1), d1 (id 4), d2, nul"
        );
        s.close().await.unwrap();
    }

    /// Retire la propriété `updated_at` d'une tâche par écriture directe du moteur, la base
    /// fermée (fixture historique : un nœud sans `updated_at`, que `create_task` ne produit
    /// jamais). Même mécanisme que `write_foreign` de `tests/obrain_taches.rs`.
    async fn retirer_updated_at(base: &Path, task: Uuid) {
        let base = base.to_path_buf();
        tokio::task::spawn_blocking(move || {
            let db = obrain_engine::ObrainDB::open(&base).unwrap();
            let noeud = {
                let store = db.store();
                store
                    .nodes_by_label("Task")
                    .into_iter()
                    .find(|n| {
                        db.get_node(*n).is_some_and(|x| {
                            x.get_property("id")
                                .and_then(|v| v.as_str().map(str::to_string))
                                == Some(task.to_string())
                        })
                    })
                    .unwrap()
            };
            let _ = db.remove_node_property(noeud, "updated_at");
            db.commit_wal().unwrap();
            db.close().unwrap();
            std::fs::write(base.join(MARQUEUR_PO), SCHEMA_PO).unwrap();
        })
        .await
        .unwrap();
    }

    /// `updated_at` par deux vrais chemins. (1) Création ordinaire : `create_task` pose
    /// `updated_at = created_at`, donc le tri suit `created_at`. (2) Fixture historique : une
    /// tâche sans `updated_at` passe APRÈS les valeurs, dans le sens DESC ; la page 2 de 2 à
    /// l'offset 2 est identique avant et après réouverture.
    #[tokio::test]
    async fn tri_mis_a_jour_creation_ordinaire_puis_fixture_historique_nulle() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let a = projet("a");
        let plan = un_plan(Some(a.id));
        let tri = || TriTaches {
            cles: vec![
                (ChampTri::MisAJourLe, SensTri::Desc),
                (ChampTri::CreeLe, SensTri::Asc),
            ],
        };
        // created : t1=1, t2=2, t3=0, t4=3 ; updated = created. DESC : 4, 2, 1, 3.
        {
            let s = open(&base, Creation::Permise).await;
            s.create_project(&a).await.unwrap();
            s.create_plan(&plan).await.unwrap();
            for t in [
                tache(1, Some(0), 1),
                tache(2, Some(0), 2),
                tache(3, Some(0), 0),
                tache(4, Some(0), 3),
            ] {
                s.create_task(plan.id, &t).await.unwrap();
            }
            let (p, total) = lire_avec(&s, a.id, plan.id, tri(), 100, 0).await.unwrap();
            let attendu: Vec<Uuid> = [4u128, 2, 1, 3].map(Uuid::from_u128).to_vec();
            assert_eq!((ids(&p), total), (attendu, 4), "création ordinaire");
            s.close().await.unwrap();
        }
        // Fixture historique : t2 sans updated_at. Non nuls DESC : 4, 1, 3 ; puis le nul, 2.
        retirer_updated_at(&base, Uuid::from_u128(2)).await;
        let s = open(&base, Creation::Interdite).await;
        let (p, _) = lire_avec(&s, a.id, plan.id, tri(), 100, 0).await.unwrap();
        let complet: Vec<Uuid> = [4u128, 1, 3, 2].map(Uuid::from_u128).to_vec();
        assert_eq!(ids(&p), complet, "le nul passe après les valeurs");
        let (p, total) = lire_avec(&s, a.id, plan.id, tri(), 2, 2).await.unwrap();
        let page2: Vec<Uuid> = [3u128, 2].map(Uuid::from_u128).to_vec();
        assert_eq!(
            (ids(&p), total),
            (page2, 4),
            "page 2 de 2 à l'offset 2, après réouverture"
        );
        s.close().await.unwrap();
    }

    /// Tri composé `due_date` DESC puis `priority` ASC, `id` ASC : les égalités sont coupées
    /// entre pages. La concaténation des pages de 2 est l'ordre complet, total 5 à chaque page,
    /// avant et après réouverture. Attendu : [2, 5, 1, 3, 4].
    #[tokio::test]
    async fn tri_compose_egalites_entre_pages_avant_et_apres_reouverture() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let a = projet("a");
        let plan = un_plan(Some(a.id));
        let d1 = NaiveDate::from_ymd_opt(2026, 3, 1).unwrap();
        let d2 = NaiveDate::from_ymd_opt(2026, 1, 15).unwrap();
        let tri = || TriTaches {
            cles: vec![
                (ChampTri::DateEcheance, SensTri::Desc),
                (ChampTri::Priorite, SensTri::Asc),
            ],
        };
        let mut t1 = tache(1, Some(3), 0);
        t1.due_date = Some(d1);
        let mut t2 = tache(2, Some(1), 1);
        t2.due_date = Some(d1);
        let mut t3 = tache(3, Some(0), 2);
        t3.due_date = Some(d2);
        let t4 = tache(4, Some(0), 3); // due_date absente
        let mut t5 = tache(5, Some(1), 4);
        t5.due_date = Some(d1);
        let attendu: Vec<Uuid> = [2u128, 5, 1, 3, 4].map(Uuid::from_u128).to_vec();
        {
            let s = open(&base, Creation::Permise).await;
            s.create_project(&a).await.unwrap();
            s.create_plan(&plan).await.unwrap();
            for t in [&t1, &t2, &t3, &t4, &t5] {
                s.create_task(plan.id, t).await.unwrap();
            }
            for (offset, attendu_page) in [
                (0usize, &attendu[0..2]),
                (2, &attendu[2..4]),
                (4, &attendu[4..5]),
            ] {
                let (p, total) = lire_avec(&s, a.id, plan.id, tri(), 2, offset)
                    .await
                    .unwrap();
                assert_eq!(
                    (ids(&p), total),
                    (attendu_page.to_vec(), 5),
                    "offset {offset}"
                );
            }
            s.close().await.unwrap();
        }
        let s = open(&base, Creation::Interdite).await;
        let (p, total) = lire_avec(&s, a.id, plan.id, tri(), 100, 0).await.unwrap();
        assert_eq!((ids(&p), total), (attendu, 5), "après réouverture");
        s.close().await.unwrap();
    }

    /// ÉCARTS D'ÉCRITURE HISTORIQUES, **attestés sur Obrain seulement**. Ce ne sont PAS
    /// des contrats de lecture et ne se portent pas sur Neo4j : là, `create_plan` crée
    /// déjà l'arête, un `unlink` ne retire pas une propriété sans `HAS_PLAN`, et un
    /// `link(B)` sans ancienne arête ne conserve pas A. Un écart Neo4j se prouve sur
    /// Neo4j (D02b), jamais en faisant réussir ce module.
    mod ecarts_obrain_attestes {
        use super::*;

        /// Obrain : `create_plan` pose la propriété sans arête ; la lecture accepte la
        /// propriété seule ; `link(B)` matérialise A puis ajoute B ; `unlink` d'un plan à
        /// propriété seule le détache.
        #[tokio::test]
        async fn propriete_seule_materialisee_par_link_et_retiree_par_unlink() {
            let dir = tempfile::tempdir().unwrap();
            let base = dir.path().join("base");
            let (a, b, c) = (projet("a"), projet("b"), projet("c"));
            let (garde, seul) = (un_plan(Some(a.id)), un_plan(Some(a.id)));
            let s = open(&base, Creation::Permise).await;
            for p in [&a, &b, &c] {
                s.create_project(p).await.unwrap();
            }
            s.create_plan(&garde).await.unwrap();
            s.create_plan(&seul).await.unwrap();
            // Propriété seule : A voit, B non.
            assert!(lire(&s, a.id, garde.id, 10, 0).await.is_some());
            assert!(est_none(&lire(&s, b.id, garde.id, 10, 0).await));
            // link(B) sans ancienne arête : A est conservé (matérialisé), B ajouté.
            s.link_plan_to_project(garde.id, b.id).await.unwrap();
            assert!(lire(&s, a.id, garde.id, 10, 0).await.is_some());
            assert!(lire(&s, b.id, garde.id, 10, 0).await.is_some());
            assert!(est_none(&lire(&s, c.id, garde.id, 10, 0).await));
            // unlink d'un plan à propriété seule : détaché.
            s.unlink_plan_from_project(seul.id).await.unwrap();
            assert!(est_none(&lire(&s, a.id, seul.id, 10, 0).await));
            s.close().await.unwrap();
        }
    }
}
