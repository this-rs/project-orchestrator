//! Mesure manuelle de l'écrivain d'import sur une fixture synthétique, Linux/macOS.
//! Lancer le test ignoré seul. `PO_IMPORT_VOLUME_NOEUDS=20000` choisit le second
//! palier. Chaque profil tourne dans un enfant à environnement explicite et à
//! répertoire temporaire propre. Aucune configuration PO ni source Bolt.

use std::collections::BTreeMap;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use obrain_common::types::Value;
use obrain_engine::ObrainDB;

use super::{edge_print, engine_counts, node_print, read_back, Prints, Props, TargetWriter};
use crate::storage::migrator::Tuning;

const SELECTEUR: &str = "storage::migrator::target::mesure_volume::mesurer_volume_import";
const NOEUDS: &str = "PO_IMPORT_VOLUME_NOEUDS";
const PROFIL_ENFANT: &str = "PO_IMPORT_VOLUME_PROFIL_ENFANT";
const SLOTS_512: &str = "OBRAIN_PROPS_SLOTS_512";

fn etiquette(i: u32) -> &'static str {
    match i % 8 {
        0 => "SansProprietes",
        1..=4 => "Scalaires",
        5 => "TexteLong",
        6 => "Vecteur768",
        _ => "Liste768",
    }
}

fn props_noeud(i: u32) -> Props {
    match i % 8 {
        0 => vec![],
        1..=4 => vec![
            ("id", Value::from(format!("synthetique-{i:08}"))),
            ("name", Value::from(format!("nom {i}"))),
            ("kind", Value::from("fixture")),
            ("count", Value::Int64(-i64::from(i))),
            ("active", Value::Bool(i.is_multiple_of(2))),
            ("weight", Value::Float64(f64::from(i % 31) / 16.0)),
        ],
        5 => vec![("text", Value::from(format!("{i:08}:{}", "x".repeat(2048))))],
        6 => vec![(
            "embedding",
            Value::Vector(
                (0..768)
                    .map(|j| ((i + j) % 31) as f32 / 16.0)
                    .collect::<Vec<_>>()
                    .into(),
            ),
        )],
        _ => vec![(
            "context_embedding",
            Value::List(
                (0..768)
                    .map(|j| Value::Float64(f64::from((i + j) % 31) / 10.0))
                    .collect::<Vec<_>>()
                    .into(),
            ),
        )],
    }
}

fn type_arete(i: u32) -> &'static str {
    match i % 8 {
        0 => "VIDE",
        7 => "LONGUE",
        _ => "PONDEREE",
    }
}

fn props_arete(i: u32) -> Props {
    match i % 8 {
        0 => vec![],
        7 => vec![(
            "detail",
            Value::from(format!("{i:08}:{}", "y".repeat(1024))),
        )],
        _ => vec![("weight", Value::Float64(f64::from(i % 31) / 16.0))],
    }
}

fn ecrire_lots(
    nombre: u32,
    mut preparer: impl FnMut(u32) -> Props,
    mut ecrire: impl FnMut(u32, &[Props]) -> Result<u64>,
) -> Result<(u64, Duration)> {
    let batch = Tuning::default().batch;
    let mut total = 0;
    let mut duree = Duration::ZERO;
    for debut in (0..nombre).step_by(batch) {
        let fin = nombre.min(debut + batch as u32);
        let props: Vec<_> = (debut..fin).map(&mut preparer).collect();
        let chrono = Instant::now();
        total += ecrire(debut + 1, &props)?;
        duree += chrono.elapsed();
    }
    Ok((total, duree))
}

fn octets(dir: &Path, detail: bool) -> Result<(u64, u64)> {
    let mut fichiers = std::fs::read_dir(dir)?.collect::<std::io::Result<Vec<_>>>()?;
    fichiers.sort_by_key(|e| e.file_name());
    let mut total = (0, 0);
    for entree in fichiers {
        let meta = entree.metadata()?;
        let (logiques, alloues) = if meta.is_dir() {
            octets(&entree.path(), detail)?
        } else if meta.is_file() {
            // `st_blocks`, en unités de 512 octets sur macOS et Linux.
            let tailles = (meta.len(), meta.blocks() * 512);
            if detail {
                println!(
                    "zone\t{}\t{}\t{}",
                    entree.file_name().to_string_lossy(),
                    tailles.0,
                    tailles.1
                );
            }
            tailles
        } else {
            bail!(
                "entrée inattendue dans la fixture : {:?}",
                entree.file_name()
            );
        };
        total.0 += logiques;
        total.1 += alloues;
    }
    Ok(total)
}

fn taille(phase: &str, dir: &Path, detail: bool) -> Result<()> {
    let (logiques, alloues) = octets(dir, detail)?;
    println!("taille\t{phase}\t{logiques}\t{alloues}");
    Ok(())
}

fn verifier_format(base: &Path, arete_compacte: bool) -> Result<()> {
    let db = ObrainDB::open_read_only(base)?;
    let sub = db.substrate_handle().context("substrat absent")?;
    // Slot 2 = un nœud scalaire et une arête pondérée. Le bit 47 de l'U48 est
    // UNITE_SLOT_FLAG dans `obrain-substrate/src/unite.rs` au pin 345d5ea.
    const SLOT_PACK: u64 = 1 << 47;
    let noeud = sub.writer().read_node(2)?.context("nœud scalaire absent")?;
    let arete = sub
        .writer()
        .read_edge(2)?
        .context("arête scalaire absente")?;
    let n = noeud.first_prop_off.to_u64();
    let a = arete.first_prop_off.to_u64();
    ensure!(
        n != 0 && n & SLOT_PACK == 0,
        "le bulk nœud doit exercer une page 4 Kio"
    );
    ensure!(
        a != 0 && (a & SLOT_PACK != 0) == arete_compacte,
        "le format d'arête scalaire ne suit pas le profil"
    );
    Ok(())
}

fn mesurer_profil(noeuds: u32, profil: &str) -> Result<()> {
    let aretes = 3 * noeuds / 2;
    let labels: Vec<_> = (0..noeuds).map(etiquette).collect();
    let types: Vec<_> = (0..aretes).map(type_arete).collect();
    let sources: Vec<_> = (0..aretes).map(|i| i % noeuds + 1).collect();
    let cibles: Vec<_> = (0..aretes)
        .map(|i| (i + 1 + i / noeuds) % noeuds + 1)
        .collect();
    let dir = tempfile::tempdir()?;
    let base = dir.path().join("cible");
    println!("profil\t{profil}\t{noeuds}\t{aretes}");
    println!("colonnes_taille\tphase_ou_zone\toctets_logiques\toctets_alloues");
    let mut attendu = Prints::default();

    let debut = Instant::now();
    let cible = TargetWriter::create(&base)?;
    let structure = cible.structure(&labels, &sources, &cibles, &types)?;
    ensure!(
        structure == (noeuds, u64::from(aretes)),
        "structure importée incomplète : {structure:?}"
    );
    println!(
        "duree_ms\tcreation_structure\t{}",
        debut.elapsed().as_millis()
    );
    taille("structure", &base, false)?;

    let (proprietes_noeuds, duree_noeuds) = ecrire_lots(
        noeuds,
        |i| {
            let props = props_noeud(i);
            attendu
                .nodes
                .entry(etiquette(i).to_owned())
                .or_default()
                .add(node_print(etiquette(i), u64::from(i) + 1, &props));
            props
        },
        |slot, props| {
            let siennes = &labels[slot as usize - 1..][..props.len()];
            cible.node_props(slot, siennes, props.to_vec())
        },
    )?;
    let (proprietes_aretes, duree_aretes) = ecrire_lots(
        aretes,
        |i| {
            let props = props_arete(i);
            let j = i as usize;
            attendu
                .relationships
                .entry(types[j].to_owned())
                .or_default()
                .add(edge_print(types[j], sources[j], cibles[j], &props));
            props
        },
        |slot, props| cible.edge_props(slot, props),
    )?;
    // Le code au pin renvoie le compte des entrées de pages pour les nœuds.
    // Les blobs et vecteurs différés sont vérifiés par l'empreinte relue.
    assert_eq!(proprietes_noeuds, attendu.nodes["Scalaires"].properties);
    assert_eq!(
        proprietes_aretes,
        attendu
            .relationships
            .values()
            .map(|p| p.properties)
            .sum::<u64>()
    );
    let total_props_noeuds: u64 = attendu.nodes.values().map(|p| p.properties).sum();
    println!("proprietes\tnoeuds_inline={proprietes_noeuds}\tnoeuds_total={total_props_noeuds}\taretes_total={proprietes_aretes}");
    println!(
        "duree_ms\tecriture_proprietes_noeuds\t{}",
        duree_noeuds.as_millis()
    );
    println!(
        "duree_ms\tecriture_proprietes_aretes\t{}",
        duree_aretes.as_millis()
    );
    taille("avant_checkpoint", &base, false)?;

    let debut = Instant::now();
    cible.finish()?;
    println!(
        "duree_ms\tcheckpoint_et_fermeture\t{}",
        debut.elapsed().as_millis()
    );
    taille("apres_fermeture", &base, true)?;

    let debut = Instant::now();
    let relu = read_back(&base, noeuds.into(), aretes.into())?;
    if let Some(raison) = attendu.first_difference(&relu) {
        bail!("empreinte divergente : {raison}");
    }
    let (noeuds_reels, aretes_reelles) = engine_counts(&base)?;
    assert_eq!(
        noeuds_reels,
        attendu
            .nodes
            .into_iter()
            .map(|(k, p)| (k, p.entities))
            .collect::<BTreeMap<_, _>>()
    );
    assert_eq!(
        aretes_reelles,
        attendu
            .relationships
            .into_iter()
            .map(|(k, p)| (k, p.entities))
            .collect::<BTreeMap<_, _>>()
    );
    verifier_format(&base, profil == "defaut")?;
    println!(
        "duree_ms\trelecture_empreinte_compteurs_format\t{}",
        debut.elapsed().as_millis()
    );
    Ok(())
}

#[test]
#[ignore = "banc manuel de volume sur génération synthétique"]
fn mesurer_volume_import() -> Result<()> {
    let noeuds = match std::env::var(NOEUDS).as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("2000") => 2_000,
        Ok("20000") => 20_000,
        _ => bail!("{NOEUDS} doit être absent, 2000 ou 20000"),
    };
    if let Ok(profil) = std::env::var(PROFIL_ENFANT) {
        ensure!(
            std::env::var("OBRAIN_PROPS_V2").as_deref() == Ok("1"),
            "PropsZone v2 requise"
        );
        match (profil.as_str(), std::env::var(SLOTS_512).as_deref()) {
            ("defaut", Err(std::env::VarError::NotPresent)) | ("slots0", Ok("0")) => {}
            _ => bail!("profil ou mode de propriétés non autorisé pour ce banc"),
        }
        mesurer_profil(noeuds, &profil)?;
        println!("qualifie\t{profil}");
        return Ok(());
    }

    let racine = tempfile::tempdir()?;
    let executable = std::env::current_exe()?;
    for profil in ["defaut", "slots0"] {
        let mut enfant = Command::new(&executable);
        enfant
            .args([
                SELECTEUR,
                "--exact",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env_clear()
            .env("TMPDIR", racine.path())
            .env("OBRAIN_PROPS_V2", "1")
            .env(NOEUDS, noeuds.to_string())
            .env(PROFIL_ENFANT, profil)
            .current_dir(racine.path());
        if profil == "slots0" {
            enfant.env(SLOTS_512, "0");
        }
        let sortie = enfant
            .output()
            .with_context(|| format!("lancement du profil {profil}"))?;
        let stdout = String::from_utf8_lossy(&sortie.stdout);
        print!("{stdout}");
        eprint!("{}", String::from_utf8_lossy(&sortie.stderr));
        ensure!(
            sortie.status.success(),
            "le profil {profil} a échoué : {}",
            sortie.status
        );
        ensure!(
            stdout.lines().any(|l| l == format!("qualifie\t{profil}")),
            "aucune mesure vérifiée pour {profil}"
        );
    }
    Ok(())
}
