//! Ce que coûte une base de la taille de la production : son ouverture, sa mémoire, ses lectures.
//!
//! ```text
//! cargo run --release --features obrain-backend --example obrain_echelle -- <dossier> [pour cent]
//! ```
//!
//! Le dossier ne doit pas exister : la base y est écrite par les méthodes du contrat, aux comptes relevés sur
//! la base vivante le 11/11/2026 (`docs/cartographie/20-reference-migration.md`), à ce pourcentage (100 par
//! défaut). Les messages que l'on cherche étaient dans Meilisearch, et n'ont pas été comptés : cent par
//! conversation. S'il existe, la base qu'il tient est seulement mesurée. La mesure se fait dans un processus neuf :
//! la mémoire est celle de l'ouverture, pas de l'écriture.

#[cfg(not(feature = "obrain-backend"))]
fn main() {
    eprintln!("ce banc exige la feature obrain-backend");
    std::process::exit(2);
}

#[cfg(feature = "obrain-backend")]
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let filtre = tracing_subscriber::EnvFilter::from_default_env();
    let journal = tracing_subscriber::fmt().with_ansi(false);
    journal.with_env_filter(filtre).init();
    banc::executer().await
}

#[cfg(feature = "obrain-backend")]
mod banc {
    use std::path::Path;
    use std::time::{Duration, Instant};

    use anyhow::{anyhow, ensure, Result};
    use chrono::{DateTime, TimeZone, Utc};
    use nexus_claude::memory::MessageDocument;
    use project_orchestrator::meilisearch::indexes::CodeDocument;
    use project_orchestrator::meilisearch::SearchStore;
    use project_orchestrator::neo4j::models::*;
    use project_orchestrator::neo4j::traits::*;
    use project_orchestrator::notes::{EntityType, Note, NoteFilters, NoteType};
    use project_orchestrator::obrain::{Creation, ObrainGraphStore};
    use project_orchestrator::parser::FunctionCall;
    use serde_json::{from_value, json};
    use uuid::Uuid;

    const PROJETS: usize = 50;
    const FICHIERS: usize = 33_789;
    const SESSIONS: usize = 2_415;
    const EVENEMENTS_PAR_SESSION: usize = 1_115;
    const MESSAGES_PAR_SESSION: usize = 100;
    const NOTES: usize = 31_179;
    const LIENS_PAR_NOTE: usize = 13;
    const SYNAPSES_PAR_NOTE: usize = 3;
    const DECLENCHEMENTS: usize = 27_489;
    const PLANS: usize = 1_153;
    const TACHES_PAR_PLAN: usize = 6;
    const COMMITS: usize = 9_880;
    const MOTS: [&str; 16] = [
        "journal",
        "index",
        "verrou",
        "reprise",
        "graphe",
        "session",
        "outil",
        "réponse",
        "fichier",
        "lecture",
        "écriture",
        "projet",
        "étape",
        "décision",
        "moteur",
        "bascule",
    ];

    /// Le même tirage à chaque exécution.
    struct Hasard(u64);

    impl Hasard {
        fn sous(&mut self, borne: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % borne as u64) as usize
        }
        fn texte(&mut self, octets: usize) -> String {
            let mut texte = String::with_capacity(octets + 12);
            while texte.len() < octets {
                texte.push_str(MOTS[self.sous(MOTS.len())]);
                texte.push(' ');
            }
            texte
        }
        fn vecteur(&mut self) -> Vec<f32> {
            let mut v: Vec<f32> = (0..768)
                .map(|_| self.sous(2001) as f32 / 1000.0 - 1.0)
                .collect();
            let norme = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter_mut().for_each(|x| *x /= norme);
            v
        }
        fn uuid(&mut self) -> Uuid {
            Uuid::from_u64_pair(self.sous(usize::MAX) as u64, self.sous(usize::MAX) as u64)
        }
    }

    fn le(secondes: usize) -> DateTime<Utc> {
        Utc.timestamp_opt(1_700_000_000 + secondes as i64, 0)
            .unwrap()
    }

    fn ms(duree: Duration) -> f64 {
        duree.as_secs_f64() * 1000.0
    }

    fn chemin(fichier: usize) -> String {
        format!(
            "/echelle/{}/src/module_{}/fichier_{fichier}.rs",
            fichier % PROJETS,
            fichier % 97
        )
    }

    pub async fn executer() -> Result<()> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        ensure!(!args.is_empty(), "obrain_echelle <dossier> [pour cent]");
        let dossier = Path::new(&args[0]);
        let part = args.get(1).map_or(Ok(100), |p| p.parse::<usize>())?;
        if !dossier.exists() {
            let debut = Instant::now();
            ecrire(dossier, part).await?;
            println!("écrite en {:.0} s", debut.elapsed().as_secs_f64());
            // Un processus neuf pour la mesure.
            let etat = std::process::Command::new(std::env::current_exe()?)
                .args(&args)
                .status()?;
            ensure!(etat.success(), "la mesure a échoué");
            return Ok(());
        }
        mesurer(dossier).await
    }

    async fn ouvrir(dossier: &Path) -> Result<ObrainGraphStore> {
        let dossier = dossier.to_path_buf();
        tokio::task::spawn_blocking(move || ObrainGraphStore::open(dossier, Creation::Permise))
            .await?
    }

    fn projet(n: usize) -> ProjectNode {
        from_value(json!({
            "id": Hasard(n as u64 + 1).uuid(), "name": format!("Projet {n}"), "slug": format!("projet-{n}"),
            "root_path": format!("/echelle/{n}"), "created_at": le(n),
        }))
        .unwrap()
    }

    async fn ecrire(dossier: &Path, part: usize) -> Result<()> {
        let s = ouvrir(dossier).await?;
        let recherche = s.recherche();
        let messages = recherche.messages().expect("Obrain garde les messages");
        let h = &mut Hasard(42);
        let a = |tout: usize| (tout * part / 100).max(PROJETS);
        let projets: Vec<ProjectNode> = (0..PROJETS).map(projet).collect();
        for p in &projets {
            s.create_project(p).await?;
        }
        let debut = Instant::now();
        let etape = |quoi: &str| println!("{:7.0} s  {quoi}", debut.elapsed().as_secs_f64());

        // Le code, un projet après l'autre, par lots de fichiers comme la synchronisation.
        let fichiers = a(FICHIERS);
        for (n, p) in projets.iter().enumerate() {
            let siens: Vec<usize> = (n..fichiers).step_by(PROJETS).collect();
            for lot in siens.chunks(50) {
                ecrire_du_code(&s, &recherche, h, p, lot).await?;
            }
        }
        etape("code");

        let mut notes: Vec<Uuid> = Vec::new();
        for n in 0..a(NOTES) {
            let projet = projets[n % PROJETS].id;
            let note = Note::new(Some(projet), NoteType::Gotcha, h.texte(600), "banc".into());
            s.create_note(&note).await?;
            s.set_note_embedding(note.id, &h.vecteur(), "banc").await?;
            for _ in 0..LIENS_PAR_NOTE {
                let vers = chemin(h.sous(fichiers / PROJETS) * PROJETS + n % PROJETS);
                let signature = Some("5d41402abc4b2a76b9719d911017c592");
                s.link_note_to_entity(note.id, &EntityType::File, &vers, signature, None)
                    .await?;
            }
            let voisines: Vec<(Uuid, f64)> = (0..SYNAPSES_PAR_NOTE.min(notes.len()))
                .map(|_| (notes[h.sous(notes.len())], 0.8))
                .collect();
            s.create_synapses(note.id, &voisines).await?;
            notes.push(note.id);
        }
        etape("notes, leurs liens, leurs synapses");

        let mut declencheur = None;
        for n in 0..a(PLANS) {
            let plan = json!({"id": h.uuid(), "title": format!("Plan {n}"), "description": h.texte(300),
                "status": "in_progress", "created_at": le(n), "created_by": "banc", "priority": n % 10,
                "project_id": projets[n % PROJETS].id});
            let plan: PlanNode = from_value(plan)?;
            s.create_plan(&plan).await?;
            if declencheur.is_none() {
                let sien = json!({"id": h.uuid(), "plan_id": plan.id, "trigger_type": "schedule", "config": {},
                    "enabled": false, "cooldown_secs": 0, "last_fired": null, "fire_count": 0, "created_at": le(n)});
                declencheur = Some(s.create_trigger(&from_value(sien)?).await?.id);
            }
            for _ in 0..TACHES_PAR_PLAN {
                let mut tache = TaskNode::new(h.texte(400));
                tache.title = Some(h.texte(40));
                s.create_task(plan.id, &tache).await?;
                for ordre in 0..3 {
                    let etape = StepNode::new(ordre, h.texte(120), None);
                    s.create_step(tache.id, &etape).await?;
                }
            }
        }
        for n in 0..a(DECLENCHEMENTS) {
            let tir = json!({"id": h.uuid(), "trigger_id": declencheur, "plan_run_id": null, "fired_at": le(n),
                "source_payload": {"source": h.texte(100)}, "start_error": "aucune tâche"});
            s.record_trigger_firing(&from_value(tir)?).await?;
        }
        etape("plans, tâches, étapes, déclenchements");

        for n in 0..a(COMMITS) {
            let commit = CommitNode {
                hash: format!("{n:040x}"),
                message: h.texte(60),
                author: "banc".into(),
                timestamp: le(n),
            };
            s.create_commit(&commit).await?;
            let touche = FileChangedInfo {
                path: chemin(h.sous(fichiers)),
                additions: Some(1),
                deletions: None,
            };
            s.create_commit_touches(&commit.hash, &[touche]).await?;
        }
        etape("commits");

        for n in 0..a(SESSIONS) {
            let session = json!({"id": h.uuid(), "cwd": "/echelle", "model": "m", "title": h.texte(30),
                "project_slug": projets[n % PROJETS].slug, "created_at": le(n), "updated_at": le(n)});
            let session: ChatSessionNode = from_value(session)?;
            s.create_chat_session(&session).await?;
            let genres = [
                "assistant_text",
                "tool_use",
                "tool_result",
                "thinking",
                "user_message",
                "result",
            ];
            let mut evenements = Vec::with_capacity(EVENEMENTS_PAR_SESSION);
            for seq in 1..=EVENEMENTS_PAR_SESSION {
                let octets = 200 + h.sous(3600);
                evenements.push(ChatEventRecord {
                    id: h.uuid(),
                    session_id: session.id,
                    seq: seq as i64,
                    event_type: genres[h.sous(genres.len())].into(),
                    data: json!({"content": h.texte(octets)}).to_string(),
                    created_at: le(n * 2000 + seq),
                });
            }
            for lot in evenements.chunks(100) {
                s.store_chat_events(session.id, lot.to_vec()).await?;
            }
            let dits: Vec<MessageDocument> = (0..MESSAGES_PAR_SESSION)
                .map(|n| {
                    let role = ["user", "assistant"][n % 2];
                    let (id, conversation) = (h.uuid().to_string(), session.id.to_string());
                    MessageDocument::new(id, conversation, role, h.texte(600), n / 2, n as i64)
                })
                .collect();
            let ecrits = messages.store_messages(&dits).await;
            ecrits.map_err(|e| anyhow!("{e}"))?;
        }
        etape("conversations");
        s.close().await
    }

    async fn ecrire_du_code(
        s: &ObrainGraphStore,
        recherche: &dyn SearchStore,
        h: &mut Hasard,
        p: &ProjectNode,
        lot: &[usize],
    ) -> Result<()> {
        let (mut fichiers, mut fonctions, mut structs) = (Vec::new(), Vec::new(), Vec::new());
        let (mut impls, mut imports, mut appels) = (Vec::new(), Vec::new(), Vec::new());
        let (mut importes, mut documents) = (Vec::new(), Vec::new());
        for &n in lot {
            let ici = chemin(n);
            fichiers.push(FileNode {
                path: ici.clone(),
                language: "rust".into(),
                hash: format!("{n:064x}"),
                last_parsed: le(n),
                project_id: Some(p.id),
            });
            for f in 0..16 {
                let nom = format!("fonction_{n}_{f}");
                let fonction: FunctionNode = from_value(
                    json!({"name": nom, "visibility": "public",
                    "params": [{"name": "x", "type_name": "u64"}], "return_type": "Result<()>", "generics": [],
                    "is_async": f % 2 == 0, "is_unsafe": false, "complexity": f, "file_path": ici,
                    "line_start": f * 20 + 1, "line_end": f * 20 + 15, "docstring": h.texte(80)}),
                )?;
                for _ in 0..2 {
                    let vers = lot[h.sous(lot.len())];
                    appels.push(FunctionCall {
                        caller_id: format!("{ici}:{nom}:{}", fonction.line_start),
                        callee_name: format!("fonction_{vers}_{}", h.sous(16)),
                        line: fonction.line_start + 1,
                        confidence: 0.9,
                        reason: "import-resolved".into(),
                    });
                }
                fonctions.push(fonction);
            }
            for t in 0..2 {
                let nom = format!("Type_{n}_{t}");
                structs.push(from_value::<StructNode>(json!({"name": nom, "visibility": "public", "generics": [],
                    "file_path": ici, "line_start": 400 + t * 10, "line_end": 405 + t * 10, "docstring": h.texte(80)}))?);
                impls.push(from_value::<ImplNode>(json!({"for_type": nom, "trait_name": null, "generics": [],
                    "where_clause": null, "file_path": ici, "line_start": 500 + t * 10, "line_end": 505 + t * 10}))?);
            }
            for i in 0..9 {
                let import = json!({"path": format!("crate::module_{i}::Type_{n}"), "alias": null, "items": [],
                    "file_path": ici, "line": i + 1});
                imports.push(from_value::<ImportNode>(import)?);
            }
            for _ in 0..2 {
                let vers = lot[h.sous(lot.len())];
                importes.push((ici.clone(), chemin(vers), format!("crate::fichier_{vers}")));
            }
            documents.push(from_value::<CodeDocument>(json!({"id": format!("f{n}"), "path": ici, "language": "rust",
                "symbols": (0..16).map(|f| format!("fonction_{n}_{f}")).collect::<Vec<_>>(),
                "docstrings": h.texte(1200), "signatures": ["pub fn f(x: u64) -> Result<()>"], "imports": [],
                "project_id": p.id.to_string(), "project_slug": p.slug}))?);
        }
        s.batch_upsert_files(&fichiers).await?;
        s.batch_upsert_functions(&fonctions).await?;
        s.batch_upsert_structs(&structs).await?;
        s.batch_upsert_impls(&impls).await?;
        s.batch_upsert_imports(&imports).await?;
        s.batch_create_import_relationships(&importes).await?;
        s.batch_create_call_relationships(&appels, Some(p.id))
            .await?;
        for f in &fichiers {
            s.set_file_embedding(&f.path, &h.vecteur(), "banc").await?;
        }
        recherche.index_code_batch(&documents).await
    }

    /// La mémoire du processus : la sienne, et ce que le noyau lui prête des fichiers de la base.
    fn memoire() -> String {
        let statut = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let lignes = statut
            .lines()
            .filter(|l| l.starts_with("RssAnon") || l.starts_with("RssFile"));
        lignes
            .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect::<Vec<_>>()
            .join(", ")
    }

    async fn mesurer(dossier: &Path) -> Result<()> {
        println!("mémoire avant l'ouverture : {}", memoire());
        let debut = Instant::now();
        let s = ouvrir(dossier).await?;
        println!(
            "ouverture : {:.1} s ; {}",
            debut.elapsed().as_secs_f64(),
            memoire()
        );
        // Ce que PO demande lui-même dès qu'il a démarré, en arrière-plan.
        let recherche = s.recherche();
        let messages = recherche.messages().expect("Obrain garde les messages");
        macro_rules! preparer {
            ($quoi:expr, $lecture:expr) => {{
                let debut = Instant::now();
                std::hint::black_box($lecture.await)?;
                println!(
                    "ensuite, {} : {:.1} s ; {}",
                    $quoi,
                    debut.elapsed().as_secs_f64(),
                    memoire()
                );
            }};
        }
        preparer!("les noms du code", s.get_function_caller_count("", None));
        preparer!("le code que l'on cherche", recherche.get_code_stats());
        preparer!(
            "les messages que l'on cherche",
            messages.count_conversation_messages("")
        );
        let rapport = s.rapport_d_ouverture();
        ensure!(rapport.en_quarantaine.is_empty(), "{rapport:?}");

        let h = &mut Hasard(7);
        let p = projet(3);
        let slug = Some(p.slug.as_str());
        let (sessions, total) = s.list_chat_sessions(slug, None, 50, 0, true).await?;
        println!("{total} conversations dans un projet");
        let session = sessions[0].id;
        let taches = s.list_all_tasks_filtered(
            None,
            Some(p.id),
            None,
            None,
            None,
            None,
            None,
            None,
            50,
            0,
            None,
            "desc",
        );
        let (taches, _) = taches.await?;
        let ici = chemin(3);
        let vecteur = h.vecteur();

        // Une lecture, vingt fois ; la médiane et la plus longue.
        macro_rules! lire {
            ($quoi:expr, $lecture:expr) => {{
                let mut durees = Vec::new();
                for _ in 0..20 {
                    let debut = Instant::now();
                    std::hint::black_box($lecture.await?);
                    durees.push(debut.elapsed());
                }
                durees.sort();
                println!(
                    "{:10.3} ms (au pire {:.3})  {}",
                    ms(durees[10]),
                    ms(durees[19]),
                    $quoi
                );
            }};
        }
        lire!("un projet par son nom", s.get_project_by_slug(&p.slug));
        lire!(
            "la liste des projets",
            s.list_projects_filtered(None, 50, 0, None, "desc")
        );
        lire!("une tâche", s.get_task(taches[0].task.id));
        lire!(
            "les tâches d'un projet, une page",
            s.list_all_tasks_filtered(
                None,
                Some(p.id),
                None,
                None,
                None,
                None,
                None,
                None,
                50,
                0,
                None,
                "desc"
            )
        );
        lire!(
            "les conversations d'un projet, une page",
            s.list_chat_sessions(slug, None, 50, 0, true)
        );
        lire!(
            "le nombre d'événements d'une conversation",
            s.count_chat_events(session)
        );
        lire!(
            "les 200 derniers événements d'une conversation",
            s.get_chat_events_paginated(session, 915, 200)
        );
        lire!(
            "les événements depuis le 1100e",
            s.get_chat_events(session, 1100, 10_000)
        );
        lire!(
            "les notes d'un projet, une page",
            s.list_notes(
                Some(p.id),
                None,
                &NoteFilters {
                    limit: Some(50),
                    ..Default::default()
                }
            )
        );
        lire!(
            "les fonctions d'un fichier",
            s.get_file_functions_summary(&ici)
        );
        lire!(
            "qui dépend d'un fichier, à trois pas",
            s.find_dependent_files(&ici, 3, Some(p.id))
        );
        lire!(
            "qui appelle une fonction",
            s.get_function_callers_by_name("fonction_3_1", 2, Some(p.id))
        );
        lire!(
            "les notes proches d'un vecteur, dans un projet",
            s.vector_search_notes(&vecteur, 10, Some(p.id), None, None)
        );
        lire!(
            "les notes proches d'un vecteur, partout",
            s.vector_search_notes(&vecteur, 10, None, None, None)
        );
        lire!(
            "le code qui dit un mot, dans un projet",
            recherche.search_code_in_project("verrou", 10, None, slug)
        );
        lire!(
            "le code qui dit trois mots, partout",
            recherche.search_code("verrou reprise bascule", 10, None)
        );

        let evenement = |seq: i64| ChatEventRecord {
            id: Uuid::new_v4(),
            session_id: session,
            seq,
            event_type: "assistant_text".into(),
            data: "{}".into(),
            created_at: Utc::now(),
        };
        let mut seq = 1_000_000;
        lire!("écrire un événement", {
            seq += 1;
            s.store_chat_events(session, vec![evenement(seq)])
        });
        lire!(
            "changer l'état d'une tâche",
            s.update_task_status(taches[0].task.id, TaskStatus::InProgress)
        );
        println!("mémoire après les lectures : {}", memoire());
        s.close().await
    }
}
