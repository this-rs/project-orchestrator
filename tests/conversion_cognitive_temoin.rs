//! C03: the synthetic witness through the public API of the pure converter. No store, no data.

use project_orchestrator::storage::conversion_cognitive::{inventorier, Disposition, EntreeSource};

fn temoin() -> Vec<EntreeSource> {
    serde_json::from_str(include_str!(
        "fixtures/conversion_cognitive/temoin_synthetique.json"
    ))
    .unwrap()
}

#[test]
fn witness_counts_by_disposition_type_and_scope() {
    let m = inventorier(&temoin()).unwrap();
    let c = &m.comptes;
    assert_eq!(c["importer_fidele/synapse/ws-synth/proj-synth"], 1);
    assert_eq!(c["reconstruire_derive/note_energy/ws-synth/proj-synth"], 1);
    assert_eq!(c["conserver_lecture_seule/synapse/ws-synth/proj-synth"], 1);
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
