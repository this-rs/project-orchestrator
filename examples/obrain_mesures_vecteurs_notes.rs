//! Mesure du vrai parcours NoteStore après fermeture et réouverture.
//!
//! ```text
//! cargo run --release --features obrain-backend --example obrain_mesures_vecteurs_notes -- <synthetic|real> <export.json> <sha256> [project_uuid]
//! ```
//!
//! L'export est un tableau JSON de lignes
//! `{"id":"<uuid>","project_id":null,"status":"active","embedding":[…]}`.
//! Chaque embedding a 768 coordonnées. `project_id` est un UUID ou null.
//! `scar_intensity` est facultatif et vaut zéro par défaut. Sans projet passé
//! au banc, la recherche est globale. Le mode est déclaré par l'appelant.
//! L'empreinte identifie les octets de l'export, dont l'autorisation et
//! l'origine doivent être attestées séparément pour un corpus réel.
//!
//! Au plus 200 requêtes échantillonnées à intervalles réguliers parmi les UUID
//! admissibles. Une passe à un lecteur et une à quatre lecteurs rejouent les
//! mêmes requêtes. La graine est exclue du top 10. La première recherche après
//! réouverture est affichée séparément. La RSS est observée par le préparateur
//! dans le processus de recherche, au repos puis pendant les deux passes.

#[cfg(not(feature = "obrain-backend"))]
fn main() {
    eprintln!("ce banc exige la feature obrain-backend");
    std::process::exit(2);
}

#[cfg(feature = "obrain-backend")]
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    banc::executer().await
}

#[cfg(feature = "obrain-backend")]
mod banc {
    use anyhow::{anyhow, ensure, Result};
    use project_orchestrator::neo4j::models::{ProjectNode, ProjectProfile};
    use project_orchestrator::neo4j::traits::{NoteStore, ProjectStore};
    use project_orchestrator::notes::{Note, NoteStatus, NoteType};
    use project_orchestrator::obrain::{Creation, ObrainGraphStore, RapportOuverture};
    use serde::{Deserialize, Serialize};
    use sha2::{Digest, Sha256};
    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};
    use std::process::Stdio;
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::sync::Barrier;
    use tokio::task::JoinSet;
    use uuid::Uuid;

    const DIMENSION: usize = 768;
    const TOP: usize = 10;
    const REQUETES_MAX: usize = 200;
    const LECTEURS: usize = 4;
    const ENFANT: &str = "--processus-recherche";

    #[derive(Serialize, Deserialize)]
    struct Requete {
        id: Uuid,
        embedding: Vec<f32>,
        attendus: Vec<Uuid>,
    }

    #[derive(Serialize, Deserialize)]
    struct Charge {
        base: PathBuf,
        scope: Option<Uuid>,
        requetes: Vec<Requete>,
    }

    #[derive(Serialize, Deserialize)]
    struct Mesure {
        rappel: f64,
        p50_ms: f64,
        p95_ms: f64,
    }

    #[derive(Serialize, Deserialize)]
    struct Mesures {
        froide_ms: f64,
        sequentielle: Mesure,
        concurrente: Mesure,
    }

    struct Observation {
        latence: Duration,
        hits: usize,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct NoteExportee {
        id: Uuid,
        project_id: Option<Uuid>,
        status: NoteStatus,
        embedding: Vec<f32>,
        #[serde(default)]
        scar_intensity: f64,
        #[serde(skip)]
        norme: f64,
    }

    fn lire_export(path: &Path, sha256: &str) -> Result<Vec<NoteExportee>> {
        let type_fichier = std::fs::symlink_metadata(path)
            .map_err(|_| anyhow!("export inaccessible"))?
            .file_type();
        ensure!(type_fichier.is_file(), "export local régulier attendu");
        let octets = std::fs::read(path).map_err(|_| anyhow!("export illisible"))?;
        let attendu = hex::decode(sha256).map_err(|_| anyhow!("SHA-256 invalide"))?;
        let calcule = Sha256::digest(&octets);
        ensure!(attendu.as_slice() == &calcule[..], "SHA-256 divergent");
        let mut notes: Vec<NoteExportee> =
            serde_json::from_slice(&octets).map_err(|_| anyhow!("format d'export invalide"))?;
        notes.sort_unstable_by_key(|n| n.id);
        ensure!(
            notes.windows(2).all(|p| p[0].id != p[1].id),
            "UUID de note en double"
        );
        for note in &mut notes {
            note.norme = note
                .embedding
                .iter()
                .map(|&v| f64::from(v).powi(2))
                .sum::<f64>()
                .sqrt();
            ensure!(
                note.embedding.len() == DIMENSION && note.norme.is_finite() && note.norme > 0.0,
                "embedding invalide"
            );
            ensure!(
                (0.0..=1.0).contains(&note.scar_intensity),
                "cicatrice invalide"
            );
        }
        Ok(notes)
    }

    fn projet(id: Uuid, i: usize) -> ProjectNode {
        ProjectNode {
            id,
            name: format!("projet de mesure {i}"),
            slug: format!("projet-mesure-{i}"),
            root_path: String::new(),
            description: None,
            created_at: chrono::Utc::now(),
            last_synced: None,
            analytics_computed_at: None,
            last_co_change_computed_at: None,
            default_note_energy: None,
            scaffolding_override: None,
            sharing_policy: None,
            watch_enabled: false,
            profile: ProjectProfile::Software,
        }
    }

    // Oracle scalaire indépendant du produit SIMD et de l'index du backend.
    fn score_brut(graine: &NoteExportee, candidate: &NoteExportee) -> f64 {
        let produit: f64 = graine
            .embedding
            .iter()
            .zip(&candidate.embedding)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum();
        (1.0 + (produit / (graine.norme * candidate.norme)).clamp(-1.0, 1.0)) * 0.5
    }

    pub async fn executer() -> Result<()> {
        let args: Vec<_> = std::env::args_os().skip(1).collect();
        if args.len() == 1 && args[0] == ENFANT {
            return mesurer().await;
        }
        ensure!(
            (3..=4).contains(&args.len()),
            "attendus : <synthetic|real> <export.json> <sha256> [project_uuid]"
        );
        let mode = match args[0].to_str() {
            Some("synthetic") => "synthetic",
            Some("real") => "real",
            _ => return Err(anyhow!("mode synthetic ou real attendu")),
        };
        let sha256 = args[2]
            .to_str()
            .ok_or_else(|| anyhow!("SHA-256 invalide"))?;
        let scope = args
            .get(3)
            .map(|p| {
                p.to_str()
                    .and_then(|p| Uuid::parse_str(p).ok())
                    .ok_or_else(|| anyhow!("UUID de projet invalide"))
            })
            .transpose()?;
        let notes = lire_export(Path::new(&args[1]), sha256)?;
        let admissibles: Vec<_> = notes
            .iter()
            .filter(|n| {
                scope.is_none_or(|p| n.project_id == Some(p))
                    && matches!(n.status, NoteStatus::Active | NoteStatus::NeedsReview)
            })
            .collect();
        ensure!(admissibles.len() >= 2, "moins de deux notes admissibles");

        let nombre_admissibles = admissibles.len();
        let nombre_requetes = REQUETES_MAX.min(nombre_admissibles);
        let voisins = TOP.min(nombre_admissibles - 1);
        let echantillon =
            (0..nombre_requetes).map(|i| admissibles[i * nombre_admissibles / nombre_requetes]);
        // Precompute the reference before loading or timing the actual store.
        let requetes = echantillon
            .map(|graine| {
                let mut scores: Vec<_> = admissibles
                    .iter()
                    .filter(|n| n.id != graine.id)
                    .map(|n| (n.id, score_brut(graine, n)))
                    .collect();
                // La pénalité de cicatrice intervient après cette sélection.
                scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
                Requete {
                    id: graine.id,
                    embedding: graine.embedding.clone(),
                    attendus: scores.into_iter().take(voisins).map(|(id, _)| id).collect(),
                }
            })
            .collect();

        let dir = tempfile::Builder::new()
            .prefix("po-ovec-")
            .tempdir()
            .map_err(|_| anyhow!("répertoire temporaire indisponible"))?;
        let base = dir.path().join("base");
        let store = ObrainGraphStore::open(&base, Creation::Permise)
            .map_err(|_| anyhow!("création de la base temporaire impossible"))?;
        let projets: BTreeSet<_> = notes.iter().filter_map(|n| n.project_id).collect();
        for (i, id) in projets.into_iter().enumerate() {
            store
                .create_project(&projet(id, i))
                .await
                .map_err(|_| anyhow!("chargement d'un projet impossible"))?;
        }
        for ligne in &notes {
            let mut note = Note::new(
                ligne.project_id,
                NoteType::Observation,
                "note de mesure".into(),
                "mesure".into(),
            );
            note.id = ligne.id;
            note.status = ligne.status;
            note.scar_intensity = ligne.scar_intensity;
            store
                .create_note(&note)
                .await
                .map_err(|_| anyhow!("chargement d'une note impossible"))?;
            store
                .set_note_embedding(note.id, &ligne.embedding, "mesure")
                .await
                .map_err(|_| anyhow!("chargement d'un embedding impossible"))?;
        }
        store
            .close()
            .await
            .map_err(|_| anyhow!("fermeture impossible"))?;
        drop(store);
        let nombre_notes = notes.len();
        drop(notes);
        let charge = Charge {
            base,
            scope,
            requetes,
        };
        let (mesures, rss_repos, rss_max) = observer(&charge).await?;

        println!("corpus\t{mode}");
        println!("notes\t{nombre_notes}");
        println!("notes_admissibles\t{nombre_admissibles}");
        println!("requêtes\t{nombre_requetes}");
        println!("voisins\t{voisins}");
        println!("première_recherche\t{:.3}\tms", mesures.froide_ms);
        println!("recall@10\t{:.6}", mesures.sequentielle.rappel);
        println!("p50\t{:.3}\tms", mesures.sequentielle.p50_ms);
        println!("p95\t{:.3}\tms", mesures.sequentielle.p95_ms);
        println!("lecteurs_concurrents\t{}", LECTEURS.min(nombre_requetes));
        println!("recall@10_concurrent\t{:.6}", mesures.concurrente.rappel);
        println!("p50_concurrent\t{:.3}\tms", mesures.concurrente.p50_ms);
        println!("p95_concurrent\t{:.3}\tms", mesures.concurrente.p95_ms);
        println!("rss_repos\t{rss_repos}\toctets");
        println!("rss_max_observée\t{rss_max}\toctets");
        println!("rss_écart_observé\t{}\toctets", rss_max - rss_repos);
        ensure!(
            mesures.sequentielle.rappel >= 0.95 && mesures.concurrente.rappel >= 0.95,
            "rappel inférieur à 0,95"
        );
        Ok(())
    }

    async fn mesurer() -> Result<()> {
        let mut entree = BufReader::new(tokio::io::stdin()).lines();
        let charge: Charge = serde_json::from_str(
            &entree
                .next_line()
                .await?
                .ok_or_else(|| anyhow!("charge absente"))?,
        )?;
        ensure!(
            charge.base.file_name().is_some_and(|n| n == "base")
                && charge
                    .base
                    .parent()
                    .and_then(Path::file_name)
                    .is_some_and(|n| { n.to_str().is_some_and(|s| s.starts_with("po-ovec-")) }),
            "base temporaire du banc attendue"
        );
        for path in [charge.base.as_path(), charge.base.parent().unwrap()] {
            ensure!(
                std::fs::symlink_metadata(path)?.file_type().is_dir(),
                "répertoire du banc sans lien symbolique attendu"
            );
        }
        ensure!(
            (2..=REQUETES_MAX).contains(&charge.requetes.len())
                && charge.requetes.iter().all(|r| {
                    r.embedding.len() == DIMENSION && (1..=TOP).contains(&r.attendus.len())
                }),
            "requêtes du banc invalides"
        );
        let store = ObrainGraphStore::open(&charge.base, Creation::Interdite)
            .map_err(|_| anyhow!("réouverture impossible"))?;
        ensure!(
            *store.rapport_d_ouverture() == RapportOuverture::default(),
            "réouverture avec réparation ou quarantaine"
        );

        let store = Arc::new(store);
        let charge = Arc::new(charge);
        let mut sortie = tokio::io::stdout();
        sortie.write_all(b"pret\n").await?;
        sortie.flush().await?;
        ensure!(
            entree.next_line().await?.as_deref() == Some("mesurer"),
            "départ absent"
        );
        let froide = chercher(&store, &charge.requetes[0], charge.scope).await?;
        let mesures = Mesures {
            froide_ms: froide.latence.as_secs_f64() * 1e3,
            sequentielle: passe(&store, &charge, 1).await?,
            concurrente: passe(&store, &charge, LECTEURS.min(charge.requetes.len())).await?,
        };
        sortie.write_all(b"termine\n").await?;
        sortie.flush().await?;
        ensure!(
            entree.next_line().await?.as_deref() == Some("fermer"),
            "fin absente"
        );
        store
            .close()
            .await
            .map_err(|_| anyhow!("fermeture impossible"))?;
        println!("{}", serde_json::to_string(&mesures)?);
        Ok(())
    }

    async fn chercher(
        store: &ObrainGraphStore,
        requete: &Requete,
        scope: Option<Uuid>,
    ) -> Result<Observation> {
        let debut = Instant::now();
        let resultats = store
            .vector_search_notes(&requete.embedding, TOP + 1, scope, None, None)
            .await
            .map_err(|_| anyhow!("recherche vectorielle impossible"))?;
        let latence = debut.elapsed();
        let mut uniques = BTreeSet::new();
        ensure!(
            resultats.len() <= TOP + 1
                && resultats.iter().all(|(note, _)| {
                    uniques.insert(note.id)
                        && scope.is_none_or(|p| note.project_id == Some(p))
                        && matches!(note.status, NoteStatus::Active | NoteStatus::NeedsReview)
                }),
            "résultat hors périmètre, inadmissible ou dupliqué"
        );
        let obtenus: BTreeSet<_> = resultats
            .iter()
            .filter(|(note, _)| note.id != requete.id)
            .take(requete.attendus.len())
            .map(|(note, _)| note.id)
            .collect();
        ensure!(
            obtenus.len() == requete.attendus.len(),
            "résultat incomplet"
        );
        let hits = requete
            .attendus
            .iter()
            .filter(|id| obtenus.contains(id))
            .count();
        Ok(Observation { latence, hits })
    }

    async fn passe(
        store: &Arc<ObrainGraphStore>,
        charge: &Arc<Charge>,
        n: usize,
    ) -> Result<Mesure> {
        let barriere = Arc::new(Barrier::new(n + 1));
        let mut lecteurs = JoinSet::new();
        for i in 0..n {
            let (store, charge, barriere) = (store.clone(), charge.clone(), barriere.clone());
            lecteurs.spawn(async move {
                let mut serie = Vec::with_capacity(charge.requetes.len().div_ceil(n));
                barriere.wait().await;
                for requete in charge.requetes.iter().skip(i).step_by(n) {
                    serie.push(chercher(&store, requete, charge.scope).await?);
                }
                Ok::<_, anyhow::Error>(serie)
            });
        }
        barriere.wait().await;
        let mut observations = Vec::with_capacity(charge.requetes.len());
        while let Some(serie) = lecteurs.join_next().await {
            observations.extend(serie??);
        }
        observations.sort_unstable_by_key(|o| o.latence);
        let percentile_ms = |p: usize| {
            let i = (observations.len() * p).div_ceil(100) - 1;
            observations[i].latence.as_secs_f64() * 1e3
        };
        let hits: usize = observations.iter().map(|o| o.hits).sum();
        let voisins: usize = charge.requetes.iter().map(|r| r.attendus.len()).sum();
        Ok(Mesure {
            rappel: hits as f64 / voisins as f64,
            p50_ms: percentile_ms(50),
            p95_ms: percentile_ms(95),
        })
    }

    async fn observer(charge: &Charge) -> Result<(Mesures, u64, u64)> {
        let mut enfant = tokio::process::Command::new(std::env::current_exe()?)
            .arg(ENFANT)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()?;
        let pid = enfant.id().ok_or_else(|| anyhow!("PID indisponible"))?;
        let mut entree = enfant.stdin.take().expect("entrée redirigée");
        let mut sortie = BufReader::new(enfant.stdout.take().expect("sortie redirigée")).lines();
        let mut charge = serde_json::to_vec(charge)?;
        charge.push(b'\n');
        entree.write_all(&charge).await?;
        drop(charge);
        ensure!(
            sortie.next_line().await?.as_deref() == Some("pret"),
            "processus de recherche indisponible"
        );
        let rss_repos = rss_octets(pid).ok_or_else(|| anyhow!("RSS indisponible"))?;
        let mut rss_max = rss_repos;
        let mut cadence = tokio::time::interval(Duration::from_millis(20));
        entree.write_all(b"mesurer\n").await?;
        loop {
            tokio::select! {
                line = sortie.next_line() => {
                    ensure!(line?.as_deref() == Some("termine"), "mesure interrompue");
                    break;
                }
                _ = cadence.tick() => {
                    if let Some(rss) = rss_octets(pid) {
                        rss_max = rss_max.max(rss);
                    }
                }
            }
        }
        if let Some(rss) = rss_octets(pid) {
            rss_max = rss_max.max(rss);
        }
        entree.write_all(b"fermer\n").await?;
        let bilan = sortie
            .next_line()
            .await?
            .ok_or_else(|| anyhow!("bilan absent"))?;
        ensure!(
            enfant.wait().await?.success(),
            "le processus de recherche a échoué"
        );
        Ok((serde_json::from_str(&bilan)?, rss_repos, rss_max))
    }

    #[cfg(target_os = "linux")]
    fn rss_octets(pid: u32) -> Option<u64> {
        let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
        let kib = status.lines().find_map(|line| {
            line.strip_prefix("VmRSS:")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        })?;
        kib.checked_mul(1024)
    }

    #[cfg(target_os = "macos")]
    fn rss_octets(pid: u32) -> Option<u64> {
        let mut info = std::mem::MaybeUninit::<libc::proc_taskinfo>::uninit();
        let taille = std::mem::size_of::<libc::proc_taskinfo>() as libc::c_int;
        // proc_pidinfo fills the structure when it returns exactly its size.
        let lus = unsafe {
            libc::proc_pidinfo(
                pid.try_into().ok()?,
                libc::PROC_PIDTASKINFO,
                0,
                info.as_mut_ptr().cast(),
                taille,
            )
        };
        if lus != taille {
            return None;
        }
        Some(unsafe { info.assume_init() }.pti_resident_size)
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    fn rss_octets(_pid: u32) -> Option<u64> {
        None
    }
}
