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
//! 200 requêtes séquentielles au plus, lancées à intervalles réguliers sur
//! les UUID admissibles. La graine est exclue du top 10. Un périmètre plus
//! petit utilise tous ses voisins disponibles. Les percentiles chronomètrent
//! uniquement l'appel NoteStore, y compris la première requête après réouverture.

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
    use serde::Deserialize;
    use sha2::{Digest, Sha256};
    use std::collections::BTreeSet;
    use std::path::Path;
    use std::time::Instant;
    use uuid::Uuid;

    const DIMENSION: usize = 768;
    const TOP: usize = 10;
    const REQUETES_MAX: usize = 200;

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

        let requetes = REQUETES_MAX.min(admissibles.len());
        let voisins = TOP.min(admissibles.len() - 1);
        let echantillon = (0..requetes).map(|i| admissibles[i * admissibles.len() / requetes]);
        // Precompute the reference before loading or timing the actual store.
        let references: Vec<_> = echantillon
            .map(|graine| {
                let mut scores: Vec<_> = admissibles
                    .iter()
                    .filter(|n| n.id != graine.id)
                    .map(|n| (n.id, score_brut(graine, n)))
                    .collect();
                // La pénalité de cicatrice intervient après cette sélection.
                scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
                let attendus: Vec<_> = scores.into_iter().take(voisins).map(|(id, _)| id).collect();
                (graine, attendus)
            })
            .collect();

        let dir = tempfile::tempdir().map_err(|_| anyhow!("répertoire temporaire indisponible"))?;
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
        let store = ObrainGraphStore::open(&base, Creation::Interdite)
            .map_err(|_| anyhow!("réouverture impossible"))?;
        ensure!(
            *store.rapport_d_ouverture() == RapportOuverture::default(),
            "réouverture avec réparation ou quarantaine"
        );

        let mut hits = 0;
        let mut latences = Vec::with_capacity(requetes);
        for (graine, attendus) in references {
            let debut = Instant::now();
            let r = store
                .vector_search_notes(&graine.embedding, TOP + 1, scope, None, None)
                .await
                .map_err(|_| anyhow!("recherche vectorielle impossible"))?;
            latences.push(debut.elapsed());
            let obtenus: BTreeSet<_> = r
                .iter()
                .filter(|(n, _)| n.id != graine.id)
                .take(voisins)
                .map(|(n, _)| n.id)
                .collect();
            hits += attendus.iter().filter(|id| obtenus.contains(*id)).count();
        }
        store
            .close()
            .await
            .map_err(|_| anyhow!("fermeture impossible"))?;
        latences.sort_unstable();
        let percentile_ms = |p: f64| {
            let i = ((latences.len() - 1) as f64 * p).round() as usize;
            latences[i].as_secs_f64() * 1e3
        };
        println!("corpus\t{mode}");
        println!("notes\t{}", notes.len());
        println!("notes_admissibles\t{}", admissibles.len());
        println!("requêtes\t{requetes}");
        println!("voisins\t{voisins}");
        println!(
            "recall@10\t{:.6}",
            hits as f64 / (requetes * voisins) as f64
        );
        println!("p50\t{:.3}\tms", percentile_ms(0.50));
        println!("p95\t{:.3}\tms", percentile_ms(0.95));
        Ok(())
    }
}
