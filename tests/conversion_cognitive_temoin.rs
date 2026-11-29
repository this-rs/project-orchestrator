//! C03: the synthetic witness, and the module's own tests, through the SAME source file.
//!
//! The module is not declared in `src/storage/mod.rs` (that junction belongs to D03): this test
//! compiles `conversion_cognitive.rs` itself, so its unit tests run here. No store, no data.

#[path = "../src/storage/conversion_cognitive.rs"]
mod conversion_cognitive;

use conversion_cognitive::{inventorier, Disposition, EntreeSource};

fn temoin() -> Vec<EntreeSource> {
    serde_json::from_str(include_str!(
        "fixtures/conversion_cognitive/temoin_synthetique.json"
    ))
    .unwrap()
}

fn compte(m: &conversion_cognitive::Manifeste, d: &str, t: &str) -> u64 {
    let scope = conversion_cognitive::Scope {
        workspace: Some("ws-synth".into()),
        projet: Some("proj-synth".into()),
    };
    let k = serde_json::to_string(&(d, t, scope)).unwrap();
    m.comptes.get(&k).copied().unwrap_or(0)
}

#[test]
fn witness_counts_by_disposition_type_and_scope() {
    let m = inventorier(&temoin()).unwrap();
    assert_eq!(compte(&m, "importer_fidele", "synapse"), 1);
    assert_eq!(compte(&m, "reconstruire_derive", "note_energy"), 1);
    assert_eq!(compte(&m, "conserver_lecture_seule", "synapse"), 1);
    assert_eq!(m.lignes.len(), 3);
    assert!(m.lignes.iter().all(|l| !l.promotion_native));
    assert!(m
        .lignes
        .iter()
        .any(|l| l.disposition == Disposition::ConserverLectureSeule && l.regle == "syn-ambigue"));
}

#[test]
fn replay_gives_the_same_manifest_and_fingerprint() {
    let a = inventorier(&temoin()).unwrap();
    let mut deux = temoin();
    deux.extend(temoin());
    let b = inventorier(&deux).unwrap();
    assert_eq!(a.empreinte, b.empreinte);
    assert_eq!(
        serde_json::to_string(&a).unwrap(),
        serde_json::to_string(&b).unwrap()
    );
}
