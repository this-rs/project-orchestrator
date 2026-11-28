//! P07 — the inverse of a `Project.description` write, and the ordered replay of
//! a two-operation sequence, on synthetic bases that die with their test.
//!
//! Lot P07, tâche `6c893b9a-96b2-4de5-9b57-5ed580d4e182`, fiche
//! `b96a81be-1fd1-4fac-b4ae-5d0fb20bdd9a`, plan `bf3ab074-467e-4b34-b92e-4b19040d8ece`.
//! Prototype in isolation: no production file is touched, every base lives in a
//! `tempfile::TempDir`, nothing is activated, pinned, merged nor deployed.
//!
//! # What this is not
//!
//! Not a journal. The journal — the intent made durable before the mutation, the
//! proof of commit after it — belongs to P09; the global refusal of a rollback
//! the base cannot prove belongs to P06 (`src/storage/migrate.rs`). The sequence
//! modelled below is a `Vec` alive for one test: no file, no format, nothing to
//! reconcile with the journal P09 will write. What is measured here is the
//! *shape* of one domain's inverse — preimage, postimage, idempotent id, order —
//! so that P06/P09 inherit numbers instead of an assumption.
//!
//! # The domain this leans on (read, never changed)
//!
//! - `create_project` writes `description` unconditionally, `None` becoming `""`
//!   (`src/obrain/project.rs:473`); an absent description therefore reads back as
//!   `Some("")` (`src/obrain/project.rs:11`), and the raw property exists and is
//!   empty — absence is not a state this backend can hold.
//! - `update_project` takes `description: Option<Option<String>>`: `None` leaves
//!   it alone, `Some(None)` *writes* `""` (`src/obrain/project.rs:612`). There is
//!   no "unset the property" operation.
//! - `update_project` on an id the base does not hold returns `Ok(())` without
//!   writing (`src/obrain/project.rs:598-600`): a silent success, not a refusal.
//!
//! # Limits, stated before the proofs
//!
//! - **No `updated_at`.** `ProjectNode` dates a creation (`created_at`) and three
//!   computations (`last_synced`, `analytics_computed_at`,
//!   `last_co_change_computed_at`); no field says when the *description* last
//!   changed. An inverse therefore cannot be dated by the domain, and a replay
//!   cannot dedup on a timestamp: the idempotent id below is the only key, and it
//!   is carried by the caller, not by the row.
//! - **Side effects.** A description write touches no other property — asserted
//!   by comparing the whole decoded node. `update_project_synced` and
//!   `update_project_analytics_timestamp` do write a date, and are not part of a
//!   description inverse: an entry that merged them would undo more than it wrote.
//! - **The interruption is placed between two acknowledged operations, not inside
//!   one.** The hard kill inside a write is the `Interruption` witnesses of
//!   `tests/obrain_backend.rs` (`ApresLeChemin`, line 2152) — reused below for the
//!   one point that matters here — and P08's kill campaign.
//! - **`None` is never a preimage in this backend** (creation normalises it), so
//!   the "absent" branch of [`defaire`] is unreachable through the domain and is
//!   exercised by hand: it refuses rather than pass `""` off as an absence.
//! - **Single writer.** One store is open at a time on each base; concurrent
//!   writers are outside the v0.0.1 guarantees and outside this prototype.
#![cfg(feature = "obrain-backend")]

use std::path::Path;

use chrono::Utc;
use project_orchestrator::neo4j::models::{ProjectNode, ProjectProfile};
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::obrain::{Creation, Interruption, ObrainGraphStore};
use uuid::Uuid;

// ---------------------------------------------------------------------------
// A synthetic project: the SAME UUID for every write of a scenario, so that
// "the node was not recreated" is a check and not a hope.
// ---------------------------------------------------------------------------

fn projet(id: Uuid, description: Option<&str>) -> ProjectNode {
    ProjectNode {
        id,
        name: "p07 synthétique".to_string(),
        slug: format!("p07-synthetique-{id}"),
        root_path: String::new(),
        description: description.map(str::to_string),
        created_at: Utc::now(),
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

fn base(dir: &Path, nom: &str) -> ObrainGraphStore {
    ObrainGraphStore::open(dir.join(nom), Creation::Permise)
        .unwrap_or_else(|e| panic!("the fictitious base {nom} must open: {e:#}"))
}

/// The whole decoded node: the comparable state an inverse has to put back.
async fn etat(store: &ObrainGraphStore, id: Uuid) -> serde_json::Value {
    let p = store
        .get_project(id)
        .await
        .expect("read must not fail")
        .expect("the project must exist");
    serde_json::to_value(&p).expect("ProjectNode is serialisable")
}

async fn description(store: &ObrainGraphStore, id: Uuid) -> Option<String> {
    store
        .get_project(id)
        .await
        .expect("read must not fail")
        .expect("the project must exist")
        .description
}

// ---------------------------------------------------------------------------
// The sequence under test: operations carrying their own idempotent id and the
// preimage they overwrote. Data, in memory, for the length of one test.
// ---------------------------------------------------------------------------

/// What an operation proposes to write. `Effacer` is the domain's `Some(None)`.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Mutation {
    Poser(String),
    Effacer,
}

/// One applied operation: its idempotent id, what it wrote, and the two images
/// READ from the base — never guessed.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Operation {
    id: Uuid,
    mutation: Mutation,
    preimage: Option<String>,
    postimage: Option<String>,
}

/// Applies one operation, recording the preimage the base held at that instant.
async fn appliquer(
    store: &ObrainGraphStore,
    projet_id: Uuid,
    id: Uuid,
    mutation: Mutation,
) -> anyhow::Result<Operation> {
    let avant = store.get_project(projet_id).await?.ok_or_else(|| {
        anyhow::anyhow!("aucun projet {projet_id} : l'opération n'a pas de cible")
    })?;
    let nouvelle = match &mutation {
        Mutation::Poser(v) => Some(Some(v.clone())),
        Mutation::Effacer => Some(None),
    };
    store
        .update_project(projet_id, None, nouvelle, None, None)
        .await?;
    let apres = store
        .get_project(projet_id)
        .await?
        .expect("le projet vient d'être écrit");
    Ok(Operation {
        id,
        mutation,
        preimage: avant.description,
        postimage: apres.description,
    })
}

/// The inverse of one operation, and its three refusals.
async fn defaire(store: &ObrainGraphStore, projet_id: Uuid, op: &Operation) -> anyhow::Result<()> {
    // 1. The target must exist. `update_project` answers `Ok(())` without writing
    //    on an id the base does not hold (`src/obrain/project.rs:598-600`): an
    //    inverse that did not check here would report a success it never performed.
    let courant = store
        .get_project(projet_id)
        .await?
        .ok_or_else(|| anyhow::anyhow!("opération inconnue : aucun projet {projet_id}"))?;
    // 2. The base must still hold the postimage this operation left: undoing
    //    otherwise erases a write that is not ours.
    if courant.description != op.postimage {
        anyhow::bail!(
            "divergence de préimage : l'opération {} attend {:?}, la base porte {:?}",
            op.id,
            op.postimage,
            courant.description
        );
    }
    // 3. `None` has no inverse in this domain: `Some(None)` writes `""`
    //    (`src/obrain/project.rs:612`), it does not remove the property. Refuse
    //    rather than pass `""` off as an absence.
    let Some(preimage) = op.preimage.as_ref() else {
        anyhow::bail!(
            "préimage absente : le domaine n'offre pas « effacer la propriété » \
             (src/obrain/project.rs:612)"
        );
    };
    store
        .update_project(projet_id, None, Some(Some(preimage.clone())), None, None)
        .await?;
    Ok(())
}

/// Applies a sequence in order, skipping what is already applied (its id is in
/// `faites`), and returns what this pass actually wrote.
async fn rejouer(
    store: &ObrainGraphStore,
    projet_id: Uuid,
    sequence: &[(Uuid, Mutation)],
    faites: &mut Vec<Uuid>,
) -> anyhow::Result<Vec<Operation>> {
    let mut appliquees = Vec::new();
    for (id, mutation) in sequence {
        if faites.contains(id) {
            continue;
        }
        appliquees.push(appliquer(store, projet_id, *id, mutation.clone()).await?);
        faites.push(*id);
    }
    Ok(appliquees)
}

// ---------------------------------------------------------------------------
// 1. Absent and empty are one state, and the UUID does not move
// ---------------------------------------------------------------------------

#[tokio::test]
async fn une_description_absente_relit_une_chaine_vide_et_la_propriete_existe() {
    let dir = tempfile::tempdir().unwrap();
    let store = base(dir.path(), "b");
    let id = Uuid::new_v4();
    let p = projet(id, None);
    let slug = p.slug.clone();
    store.create_project(&p).await.unwrap();

    let apres_creation = etat(&store, id).await;
    assert_eq!(
        description(&store, id).await,
        Some(String::new()),
        "a creation without a description reads back Some(\"\")"
    );

    // On the raw properties the property EXISTS and holds the empty string: it is
    // not absent. `proprietes_brutes` renders the engine's `Value`, so an empty
    // text reads `String("")` — measured on the DGX, not guessed.
    let brutes = store.proprietes_brutes(id).expect("the node exists");
    assert!(
        brutes
            .iter()
            .any(|(cle, valeur)| cle.as_str() == "description" && valeur == "String(\"\")"),
        "the raw property must exist holding the empty text, not be missing: {brutes:?}"
    );

    // Clearing explicitly produces the SAME state: "never written" and "cleared"
    // are one state here, so no inverse can tell them apart afterwards.
    store
        .update_project(id, None, Some(None), None, None)
        .await
        .unwrap();
    assert_eq!(
        etat(&store, id).await,
        apres_creation,
        "clearing a description leaves the very same node as never having had one"
    );
    assert_eq!(description(&store, id).await, Some(String::new()));

    // The UUID did not move: neither write recreated the node, and the slug still
    // addresses the same project.
    assert_eq!(
        store
            .get_project_by_slug(&slug)
            .await
            .unwrap()
            .map(|p| p.id),
        Some(id)
    );
}

// ---------------------------------------------------------------------------
// 2. The inverse carries the preimage and renders the initial state
// ---------------------------------------------------------------------------

#[tokio::test]
async fn l_inverse_porte_la_preimage_et_rend_l_etat_initial() {
    let dir = tempfile::tempdir().unwrap();
    let store = base(dir.path(), "b");
    let id = Uuid::new_v4();
    store.create_project(&projet(id, Some("v0"))).await.unwrap();
    let initial = etat(&store, id).await;

    let o1 = appliquer(&store, id, Uuid::new_v4(), Mutation::Poser("v1".into()))
        .await
        .unwrap();
    let o2 = appliquer(&store, id, Uuid::new_v4(), Mutation::Poser("v2".into()))
        .await
        .unwrap();
    let o3 = appliquer(&store, id, Uuid::new_v4(), Mutation::Effacer)
        .await
        .unwrap();

    // The chain a journal has to preserve: my preimage is the previous postimage.
    assert_eq!(o1.mutation, Mutation::Poser("v1".to_string()));
    assert_eq!(o1.preimage.as_deref(), Some("v0"));
    assert_eq!(o1.postimage.as_deref(), Some("v1"));
    assert_eq!(o2.preimage, o1.postimage);
    assert_eq!(o2.postimage.as_deref(), Some("v2"));
    assert_eq!(o3.mutation, Mutation::Effacer);
    assert_eq!(o3.preimage, o2.postimage);
    // A clear leaves `Some("")` — the very state a creation without a description
    // writes (test 1). The postimage alone can no longer say which of the two it
    // was: that is why the preimage travels with the operation.
    assert_eq!(o3.postimage, Some(String::new()));

    defaire(&store, id, &o3).await.unwrap();
    assert_eq!(
        description(&store, id).await.as_deref(),
        Some("v2"),
        "the inverse of a clear renders what it cleared"
    );
    defaire(&store, id, &o2).await.unwrap();
    assert_eq!(
        description(&store, id).await.as_deref(),
        Some("v1"),
        "the inverse of the second write renders the first"
    );
    defaire(&store, id, &o1).await.unwrap();
    assert_eq!(
        etat(&store, id).await,
        initial,
        "every inverse, in reverse order, renders the exact initial state — UUID, \
         slug, dates and profile included: a description write has no side effect"
    );
}

// ---------------------------------------------------------------------------
// 3. Interruption between two operations, then ordered resume
// ---------------------------------------------------------------------------

#[tokio::test]
async fn l_interruption_entre_deux_operations_laisse_la_premiere_et_la_reprise_est_ordonnee() {
    let dir = tempfile::tempdir().unwrap();
    let id = Uuid::new_v4();
    let (o1_id, o2_id) = (Uuid::new_v4(), Uuid::new_v4());
    let sequence = [
        (o1_id, Mutation::Poser("v1".to_string())),
        (o2_id, Mutation::Poser("v2".to_string())),
    ];
    let mut faites: Vec<Uuid> = Vec::new();

    let premiere = {
        let store = base(dir.path(), "b");
        store.create_project(&projet(id, Some("v0"))).await.unwrap();
        let ops = rejouer(&store, id, &sequence[..1], &mut faites)
            .await
            .unwrap();
        // The run stops here: the second operation is never attempted. A kill
        // INSIDE a write is the other test below, and P08's campaign; this one is
        // about the gap between two acknowledged operations.
        store.close().await.unwrap();
        drop(store);
        ops
    };
    assert_eq!(premiere.len(), 1);

    // Reopened from the same directory: the first operation is there, whole, and
    // the second never started.
    let store = base(dir.path(), "b");
    assert_eq!(
        description(&store, id).await.as_deref(),
        Some("v1"),
        "the first operation survives the stop"
    );

    // Resume: same sequence, in order, from the last applied id.
    let suite = rejouer(&store, id, &sequence, &mut faites).await.unwrap();
    assert_eq!(
        suite.len(),
        1,
        "the already applied operation is skipped, not replayed"
    );
    assert_eq!(suite[0].id, o2_id);
    assert_eq!(
        suite[0].preimage, premiere[0].postimage,
        "the preimage of the resume is the postimage the first one left — read back \
         from the base, not carried in memory"
    );
    assert_eq!(description(&store, id).await.as_deref(), Some("v2"));
}

// ---------------------------------------------------------------------------
// 4. A replay does not double the value, but it can consume the origin
// ---------------------------------------------------------------------------

#[tokio::test]
async fn le_rejeu_ne_double_pas_la_valeur_mais_seule_la_premiere_entree_porte_l_origine() {
    let dir = tempfile::tempdir().unwrap();
    let store = base(dir.path(), "b");
    let id = Uuid::new_v4();
    let (o1_id, o2_id) = (Uuid::new_v4(), Uuid::new_v4());
    store.create_project(&projet(id, Some("v0"))).await.unwrap();
    let sequence = [
        (o1_id, Mutation::Poser("v1".to_string())),
        (o2_id, Mutation::Poser("v2".to_string())),
    ];

    let mut faites = Vec::new();
    assert_eq!(
        rejouer(&store, id, &sequence, &mut faites)
            .await
            .unwrap()
            .len(),
        2
    );
    // Same sequence, same ids, second pass: nothing written.
    assert!(
        rejouer(&store, id, &sequence, &mut faites)
            .await
            .unwrap()
            .is_empty(),
        "replaying with the same idempotent ids writes nothing"
    );
    assert_eq!(
        description(&store, id).await.as_deref(),
        Some("v2"),
        "and the value does not move"
    );

    // Writing the same value twice is idempotent in VALUE...
    let encore = appliquer(&store, id, Uuid::new_v4(), Mutation::Poser("v1".into()))
        .await
        .unwrap();
    assert_eq!(description(&store, id).await.as_deref(), Some("v1"));

    // ...but not in PREIMAGE: this pass recorded "v2" as what it overwrote. The
    // origin, "v0", lives only in the FIRST entry. A driver that kept the last
    // entry of an id would lose the origin in silence.
    assert_eq!(
        encore.preimage.as_deref(),
        Some("v2"),
        "the preimage of this pass is the state it overwrote, not the origin"
    );
    defaire(&store, id, &encore).await.unwrap();
    assert_eq!(
        description(&store, id).await.as_deref(),
        Some("v2"),
        "its inverse renders the state before this pass — not the origin"
    );
}

// ---------------------------------------------------------------------------
// 5. Divergence and unknown operation: refused, without writing
// ---------------------------------------------------------------------------

#[tokio::test]
async fn une_divergence_ou_une_operation_inconnue_est_refusee_sans_ecrire() {
    let dir = tempfile::tempdir().unwrap();
    let store = base(dir.path(), "b");
    let id = Uuid::new_v4();
    store.create_project(&projet(id, Some("v0"))).await.unwrap();
    let o1 = appliquer(&store, id, Uuid::new_v4(), Mutation::Poser("v1".into()))
        .await
        .unwrap();

    // Another writer passes after us: the base no longer holds our postimage.
    store
        .update_project(id, None, Some(Some("autre".to_string())), None, None)
        .await
        .unwrap();
    let avant = etat(&store, id).await;
    let err = format!("{:#}", defaire(&store, id, &o1).await.unwrap_err());
    assert!(err.contains("divergence de préimage"), "{err}");
    assert_eq!(etat(&store, id).await, avant, "a refusal writes nothing");

    // Unknown operation, first shape: the named project does not exist.
    let (fantome_id, inconnu) = (Uuid::new_v4(), Uuid::new_v4());
    let fantome = Operation {
        id: fantome_id,
        mutation: Mutation::Poser("x".into()),
        preimage: Some("v0".into()),
        postimage: Some("v1".into()),
    };
    let err = format!(
        "{:#}",
        defaire(&store, inconnu, &fantome).await.unwrap_err()
    );
    assert!(err.contains("aucun projet"), "{err}");
    assert!(
        store.get_project(inconnu).await.unwrap().is_none(),
        "the refusal created nothing"
    );

    // And this is WHY the inverse checks existence itself: the domain answers
    // `Ok` to an update on an id it does not hold (`src/obrain/project.rs:598-600`).
    store
        .update_project(inconnu, None, Some(Some("x".into())), None, None)
        .await
        .unwrap();
    assert!(
        store.get_project(inconnu).await.unwrap().is_none(),
        "an update on an unknown id succeeds silently and writes nothing"
    );

    // Unknown operation, second shape: a preimage of `None`, which the domain
    // cannot render (it has no "unset": `Some(None)` writes `""`).
    let sans_preimage = Operation {
        preimage: None,
        postimage: Some("autre".to_string()),
        ..fantome
    };
    let err = format!(
        "{:#}",
        defaire(&store, id, &sans_preimage).await.unwrap_err()
    );
    assert!(err.contains("préimage absente"), "{err}");
    assert_eq!(
        etat(&store, id).await,
        avant,
        "the second refusal writes nothing either"
    );
}

// ---------------------------------------------------------------------------
// 6. A write reported as failed may have been written: the inverse must survive it
// ---------------------------------------------------------------------------

#[tokio::test]
async fn une_ecriture_interrompue_est_signalee_en_echec_et_peut_avoir_ete_ecrite() {
    let dir = tempfile::tempdir().unwrap();
    let id = Uuid::new_v4();

    {
        let store = base(dir.path(), "b");
        let mut p = projet(id, Some("v0"));
        p.root_path = "/nonexistent/p07/old".to_string();
        store.create_project(&p).await.unwrap();

        // One update carrying BOTH the description and the root: the description is
        // written before the paths, and `ApresLeChemin(2)` stops inside the paths
        // (maintained witness: tests/obrain_backend.rs:2152).
        store.interrompre_au_prochain(Interruption::ApresLeChemin(2));
        let err = store
            .update_project(
                id,
                None,
                Some(Some("v1".to_string())),
                Some("/nonexistent/p07/new".to_string()),
                None,
            )
            .await
            .unwrap_err();
        assert!(
            format!("{err:#}").contains("interruption injectée"),
            "{err:#}"
        );
        // Nothing is published: the index still serves the previous value.
        assert_eq!(
            store.get_project(id).await.unwrap().unwrap().description,
            Some("v0".to_string()),
            "an interrupted write is not published to the reader"
        );
        store.close().await.unwrap();
        drop(store);
    }

    // Reopened: what the caller was told had failed...
    let store = base(dir.path(), "b");
    let apres = store.get_project(id).await.unwrap().unwrap();
    assert_eq!(
        apres.description,
        Some("v1".to_string()),
        "the write announced as failed is on disk after the reopen: the inverse \
         cannot trust the return of the operation, only the base"
    );
}
