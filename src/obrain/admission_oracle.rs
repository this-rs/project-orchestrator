//! Oracle d'admission d'un tour (T4, fff1a925) : témoin de niveau PO sur un vrai
//! Obrain jetable. Module de test seul (`#[cfg(test)]`), enfant privé de `obrain`.
//!
//! Il n'y a ni route, ni API d'admission publique, ni réglage WAL nouveau.
//! [`reserver`] compose les crochets existants : `ecrire` (verrou `ecrivain`),
//! `poser`, `point` (interruptions) et `rendre_durable` (fsync à l'acquittement).
//!
//! Ordre d'un tour, avec les points où un crash peut tomber :
//!  1. validation du tuple, AVANT toute écriture. Ce n'est pas un rollback : une
//!     validation qui échoue n'a rien écrit, parce qu'elle précède la première écriture ;
//!  2. `ecrire` : lecture du tuple, création du nœud, puis chaque champ posé un à un
//!     (crash possible entre deux champs : `Interruption::AvantEtape`), puis
//!     `rendre_durable`. Sous le même verrou, juste après ce fsync, la taille du WAL est
//!     prise comme BORNE de CETTE frame : tout écrivain passe par le verrou, donc aucune
//!     autre frame ne s'intercale entre le fsync et la lecture de la borne ;
//!  3. contrôle : les octets WAL durables doivent couvrir la borne de cette réservation
//!     (jamais la fin globale du WAL, qui peut avoir grandi depuis) ; puis effet
//!     (dispatch), uniquement pour l'appelant qui vient d'acquérir la réservation fraîche ;
//!  4. `ecrire` terminal (`done` ou `ambiguous`), rendu durable.
//!
//! Un crash entre 2 et 4 laisse un `Pending` sans terminal (ou un nœud partiel) :
//! à la réouverture, le tuple est `Unknown` et n'est jamais rejoué.

use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, bail, Result};
use obrain_common::types::{NodeId, Value};

use super::{Creation, Durabilite, Ecriture, Interruption, ObrainGraphStore};

const LABEL: &str = "AdmissionTour";
const NOM_WAL: &str = "substrate.wal";

/// Clé logique d'un tour : tuple fermé (identité, session, clé client).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Cle {
    pub identite: String,
    pub session: String,
    pub cle: String,
}

/// Issue d'une admission. Le tour est toujours rendu avec son identifiant stable.
#[derive(Debug, PartialEq)]
pub(super) enum Issue {
    /// Réservation fraîche acquise par cet appel : l'effet a été exécuté une fois.
    Admitted { tour: i64 },
    /// Même tuple, même contenu, déjà `done` : rendu sans effet.
    Acquired { tour: i64 },
    /// Même tuple, autre contenu : refus sans effet.
    Conflict,
    /// `pending`, `ambiguous` ou nœud partiel : réconciliation, sans effet.
    Unknown { tour: Option<i64> },
}

/// Ce que lit la transaction de création sous verrou.
#[derive(Debug)]
pub(super) enum Lecture {
    /// Réservation déjà présente (quel que soit son état).
    Existante(Trouve),
    /// Réservation fraîche : `Pending` acquitté durablement. `borne` est la taille du
    /// WAL juste après le fsync de CETTE frame, prise sous le verrou d'écriture.
    Creee { tour: i64, borne: u64 },
}

#[derive(Debug, Clone)]
pub(super) struct Trouve {
    pub noeud: NodeId,
    pub tour: Option<i64>,
    pub empreinte: Option<i64>,
    pub etat: Option<String>,
}

/// FNV-1a 64, stable entre exécutions. Empreinte du contenu, pas un secret.
pub(super) fn empreinte(contenu: &str) -> i64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in contenu.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h as i64
}

/// Validation AVANT écriture : un tuple vide n'entre jamais dans le journal.
pub(super) fn valider(cle: &Cle) -> Result<()> {
    for (nom, valeur) in [
        ("identité", &cle.identite),
        ("session", &cle.session),
        ("clé", &cle.cle),
    ] {
        if valeur.trim().is_empty() {
            bail!("tuple d'admission non fermé : {nom} vide (rien n'a été écrit)");
        }
    }
    Ok(())
}

/// Lit, sous le verrou d'écriture, la réservation portant ce tuple exact.
/// Un nœud qui n'a pas les trois clés ne compte pas : il est lu comme partiel.
fn trouver(w: &Ecriture<'_>, cle: &Cle) -> Option<Trouve> {
    for noeud in w.db.store().nodes_by_label(LABEL) {
        let Some(n) = w.db.get_node(noeud) else {
            continue;
        };
        let texte = |nom: &str| {
            n.get_property(nom)
                .and_then(|v| v.as_str().map(str::to_owned))
        };
        let identite = texte("identite");
        let session = texte("session");
        let cle_lue = texte("cle");
        if identite.as_deref() == Some(cle.identite.as_str())
            && session.as_deref() == Some(cle.session.as_str())
            && cle_lue.as_deref() == Some(cle.cle.as_str())
        {
            return Some(Trouve {
                noeud,
                tour: n.get_property("tour").and_then(|v| v.as_int64()),
                empreinte: n.get_property("empreinte").and_then(|v| v.as_int64()),
                etat: texte("etat"),
            });
        }
    }
    None
}

/// Prochain identifiant de tour : strictement supérieur à tout tour déjà inscrit,
/// y compris après réouverture (il est relu dans la base, pas gardé en mémoire).
fn prochain_tour(w: &Ecriture<'_>) -> i64 {
    w.db.store()
        .nodes_by_label(LABEL)
        .into_iter()
        .filter_map(|noeud| {
            w.db.get_node(noeud)
                .and_then(|n| n.get_property("tour").and_then(|v| v.as_int64()))
        })
        .max()
        .unwrap_or(0)
        + 1
}

/// Taille courante du fichier WAL du store (octets écrits, fsync ou non).
fn taille_wal(chemin: &Path) -> Result<u64> {
    Ok(std::fs::metadata(chemin.join(NOM_WAL))?.len())
}

/// Octets du WAL couverts par un fsync terminé (le watermark durable).
fn durable_octets(store: &ObrainGraphStore) -> Result<u64> {
    store
        .interne
        .db
        .wal_octets_durables()
        .ok_or_else(|| anyhow!("base non persistante : pas de watermark WAL"))
}

/// Étape 2 : lecture puis création sous un seul `ecrire`, acquittée après fsync.
pub(super) async fn reserver_jusqu_au_pending(
    store: &ObrainGraphStore,
    cle: Cle,
    empreinte: i64,
) -> Result<Lecture> {
    valider(&cle)?;
    let preparer = {
        let cle = cle.clone();
        move || (cle, empreinte)
    };
    store
        .ecrire(preparer, |(cle, empreinte), w| {
            if let Some(existante) = trouver(w, &cle) {
                return Ok(Lecture::Existante(existante));
            }
            let tour = prochain_tour(w);
            let noeud = w.db.create_node(&[LABEL]);
            // Chaque champ est une écriture séparée. Un crash avant le n-ième laisse
            // un nœud partiel : `trouver` le lit comme `Unknown`, jamais comme admis.
            w.point(Interruption::AvantEtape(1))?;
            w.poser(noeud, "identite", Value::from(cle.identite.as_str()));
            w.point(Interruption::AvantEtape(2))?;
            w.poser(noeud, "session", Value::from(cle.session.as_str()));
            w.point(Interruption::AvantEtape(3))?;
            w.poser(noeud, "cle", Value::from(cle.cle.as_str()));
            w.point(Interruption::AvantEtape(4))?;
            w.poser(noeud, "empreinte", Value::from(empreinte));
            w.point(Interruption::AvantEtape(5))?;
            w.poser(noeud, "tour", Value::from(tour));
            w.point(Interruption::AvantEtape(6))?;
            w.poser(noeud, "etat", Value::from("pending"));
            // L'acquittement : le fsync doit réussir avant que le `Pending` soit visible.
            w.rendre_durable()?;
            // Borne de CETTE frame : lue après le fsync, sous le même verrou.
            let borne = taille_wal(&w.interne.chemin)?;
            Ok(Lecture::Creee { tour, borne })
        })
        .await
}

/// Étape 4 : état terminal sous verrou, durable avant de rendre la main.
pub(super) async fn terminer(store: &ObrainGraphStore, cle: Cle, ok: bool) -> Result<()> {
    let etat = if ok { "done" } else { "ambiguous" };
    store
        .ecrire(
            move || cle,
            move |cle, w| {
                let Some(existante) = trouver(w, &cle) else {
                    bail!("réservation absente au moment de l'état terminal : réconciliation");
                };
                w.poser(existante.noeud, "etat", Value::from(etat));
                w.rendre_durable()
            },
        )
        .await
}

/// Porte avant effet : les octets WAL durables doivent couvrir la BORNE de cette
/// réservation. Une frame ultérieure, écrite par une autre réservation et pas encore
/// fsyncée, ne doit pas faire refuser celle-ci : la comparaison ne porte que sur `borne`.
pub(super) fn verifier_frame(store: &ObrainGraphStore, borne: u64) -> Result<()> {
    let durable = durable_octets(store)?;
    if durable < borne {
        bail!(
            "Pending acquitté mais sa frame n'est pas durable ({durable} < borne {borne}) : \
             aucun effet, réconciliation"
        );
    }
    Ok(())
}

/// Admission complète, avec un point de rendez-vous optionnel entre le retour de
/// l'acquittement et le contrôle de durabilité (test seulement).
pub(super) async fn reserver_barreau(
    store: &ObrainGraphStore,
    cle: Cle,
    contenu: &str,
    effet: impl FnOnce() -> bool + Send,
    barreau: Option<Arc<tokio::sync::Barrier>>,
) -> Result<Issue> {
    let emp = empreinte(contenu);
    let lecture = reserver_jusqu_au_pending(store, cle.clone(), emp).await?;
    suite_apres_pending(store, cle, emp, lecture, effet, barreau).await
}

/// Suite d'une admission après l'acquittement du `Pending` : porte de durabilité,
/// effet unique, terminal. Séparée pour que le témoin puisse suspendre une autre
/// réservation entre l'acquittement et la porte.
pub(super) async fn suite_apres_pending(
    store: &ObrainGraphStore,
    cle: Cle,
    emp: i64,
    lecture: Lecture,
    effet: impl FnOnce() -> bool + Send,
    barreau: Option<Arc<tokio::sync::Barrier>>,
) -> Result<Issue> {
    match lecture {
        Lecture::Existante(t) => Ok(classer(&t, emp)),
        Lecture::Creee { tour, borne } => {
            if let Some(b) = barreau {
                b.wait().await;
            }
            verifier_frame(store, borne)?;
            let ok = effet();
            terminer(store, cle, ok).await.map_err(|e| {
                anyhow!("effet exécuté, état terminal non écrit ({e:#}) : réconciliation")
            })?;
            Ok(Issue::Admitted { tour })
        }
    }
}

/// Admission complète sans rendez-vous.
pub(super) async fn reserver(
    store: &ObrainGraphStore,
    cle: Cle,
    contenu: &str,
    effet: impl FnOnce() -> bool + Send,
) -> Result<Issue> {
    reserver_barreau(store, cle, contenu, effet, None).await
}

/// Classe une réservation existante. Un nœud partiel, ou tout état autre que
/// `done`, est `Unknown` : jamais rejoué, jamais admis.
pub(super) fn classer(t: &Trouve, emp: i64) -> Issue {
    match t.empreinte {
        Some(e) if e != emp => Issue::Conflict,
        Some(_) if t.etat.as_deref() == Some("done") => Issue::Acquired {
            tour: t.tour.unwrap_or_default(),
        },
        _ => Issue::Unknown { tour: t.tour },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn cle(identite: &str, session: &str, cle: &str) -> Cle {
        Cle {
            identite: identite.into(),
            session: session.into(),
            cle: cle.into(),
        }
    }

    /// Base persistante dans un répertoire qui survit aux réouvertures.
    fn base_persistante() -> (tempfile::TempDir, PathBuf, ObrainGraphStore) {
        let dir = tempfile::tempdir().expect("répertoire temporaire");
        let chemin = dir.path().to_path_buf();
        let store = ObrainGraphStore::open(&chemin, Creation::Permise).expect("création");
        (dir, chemin, store)
    }

    fn compte_tours(store: &ObrainGraphStore) -> usize {
        store.interne.db.store().nodes_by_label(LABEL).len()
    }

    /// Variable d'environnement qui fait de ce test un ENFANT. Le même test est le
    /// parent et l'enfant : il tourne toujours, jamais « enfant seul qui passe ».
    const ENV_ENFANT: &str = "OBRAIN_ADMISSION_ENFANT";
    const CAS_ENFANT: &str =
        "obrain::admission_oracle::tests::un_enfant_tue_apres_effet_avant_terminal_ne_redispatche_pas";

    /// Tue et récolte l'enfant à toute sortie, y compris sur une assertion échouée :
    /// un `std::process::Child` ne se tue pas tout seul, et un enfant suspendu boucle.
    struct GardeEnfant(std::process::Child);
    impl Drop for GardeEnfant {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    fn lancer_enfant(dir: &std::path::Path) -> std::process::Child {
        std::process::Command::new(std::env::current_exe().unwrap())
            .args([CAS_ENFANT, "--exact", "--nocapture", "--test-threads=1"])
            .env(ENV_ENFANT, dir)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("lancement de l'enfant")
    }

    /// Marqueur écrit en entier puis renommé : le parent ne lit jamais un fichier partiel.
    fn ecrire_marqueur(dir: &std::path::Path, nom: &str) {
        std::fs::write(dir.join(format!("{nom}.tmp")), "ok").unwrap();
        std::fs::rename(dir.join(format!("{nom}.tmp")), dir.join(nom)).unwrap();
    }

    /// Trace de dispatch, écrite puis synchronisée sur disque : survit au SIGKILL.
    fn tracer_dispatch_durable(dir: &std::path::Path) {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("dispatch.log"))
            .unwrap();
        writeln!(f, "dispatch").unwrap();
        f.sync_all().unwrap();
    }

    fn lire_dispatchs(dir: &std::path::Path) -> usize {
        std::fs::read_to_string(dir.join("dispatch.log"))
            .map(|s| s.lines().count())
            .unwrap_or(0)
    }

    /// Clé durable : principal authentifié, session PO stable entre processus, clé client.
    /// Elle ne dépend d'aucun identifiant de session This, qui change après restauration.
    fn cle_durable() -> Cle {
        cle("principal-1", "session-po-1", "client-1")
    }

    /// A acquitté ; B a écrit sa frame puis est suspendue AVANT son fsync. A doit rester
    /// admissible : sa borne est couverte, et la frame non fsyncée de B ne la refuse pas.
    /// L'ancienne comparaison à la fin globale du WAL aurait refusé A ici.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn une_frame_b_non_fsyncee_ne_fait_pas_refuser_a() {
        let (_dir, chemin, store) = base_persistante();
        let store = Arc::new(store);
        let Lecture::Creee { borne: borne_a, .. } =
            reserver_jusqu_au_pending(&store, cle("u1", "s1", "kA"), empreinte("a"))
                .await
                .unwrap()
        else {
            panic!("création fraîche attendue pour A");
        };
        let (arrivee_tx, arrivee_rx) = tokio::sync::oneshot::channel();
        let (reprise_tx, reprise_rx) = std::sync::mpsc::channel();
        *store.interne.pause_durabilite.lock().unwrap() = Some((arrivee_tx, reprise_rx));
        let s2 = store.clone();
        let b = tokio::spawn(async move {
            reserver_jusqu_au_pending(&s2, cle("u1", "s1", "kB"), empreinte("b")).await
        });
        tokio::time::timeout(std::time::Duration::from_secs(30), arrivee_rx)
            .await
            .expect("B atteint son fsync")
            .expect("signal d'arrivée");
        // B a écrit sa frame et s'est arrêtée avant son fsync.
        let durable = durable_octets(&store).unwrap();
        let fin = taille_wal(&chemin).unwrap();
        assert!(
            durable < fin,
            "la frame de B doit être écrite et non fsyncée ({durable} / {fin}), sinon ce \
             témoin ne mord pas la comparaison globale"
        );
        verifier_frame(&store, borne_a)
            .expect("A ne doit pas être refusée à cause de la frame non fsyncée de B");
        reprise_tx.send(()).unwrap();
        let lb = b.await.unwrap().unwrap();
        assert!(matches!(lb, Lecture::Creee { .. }));
        verifier_frame(&store, borne_a).unwrap();
    }

    /// Mutant A, de bout en bout : A est acquittée, puis B écrit sa frame et s'arrête
    /// avant son fsync. A doit passer la porte et dispatcher EXACTEMENT une fois. Un
    /// contrôle à la fin globale du WAL la refuserait : le compteur d'effets reste à 0.
    /// La libération de B est envoyée par l'effet de A, ou après son retour si A
    /// n'a pas dispatché : aucun blocage possible dans l'un ou l'autre cas.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn la_frame_b_non_fsyncee_laisse_a_dispatcher_exactement_une_fois() {
        let (_dir, chemin, store) = base_persistante();
        let store = Arc::new(store);
        let emp_a = empreinte("a");
        let lecture_a = reserver_jusqu_au_pending(&store, cle("u1", "s1", "kA"), emp_a)
            .await
            .unwrap();
        let (arrivee_tx, arrivee_rx) = tokio::sync::oneshot::channel();
        let (reprise_tx, reprise_rx) = std::sync::mpsc::channel::<()>();
        *store.interne.pause_durabilite.lock().unwrap() = Some((arrivee_tx, reprise_rx));
        let s2 = store.clone();
        let b = tokio::spawn(async move {
            reserver_jusqu_au_pending(&s2, cle("u1", "s1", "kB"), empreinte("b")).await
        });
        tokio::time::timeout(std::time::Duration::from_secs(30), arrivee_rx)
            .await
            .expect("B atteint son fsync")
            .expect("signal d'arrivée");
        let durable = durable_octets(&store).unwrap();
        let fin = taille_wal(&chemin).unwrap();
        assert!(
            durable < fin,
            "précondition : la frame de B est écrite, non fsyncée"
        );

        let effets = Arc::new(AtomicUsize::new(0));
        let libere = reprise_tx.clone();
        let compteur = effets.clone();
        let ra = suite_apres_pending(
            &store,
            cle("u1", "s1", "kA"),
            emp_a,
            lecture_a,
            move || {
                compteur.fetch_add(1, Ordering::SeqCst);
                let _ = libere.send(());
                true
            },
            None,
        )
        .await;
        // Libère B dans le cas où A n'a pas dispatché (mutant : refus avant l'effet).
        let _ = reprise_tx.send(());
        let lb = b.await.unwrap().unwrap();
        assert!(matches!(lb, Lecture::Creee { .. }));
        // Compteur exact d'abord : un refus à tort donne « dispatch attendu 1, obtenu 0 ».
        assert_eq!(
            effets.load(Ordering::SeqCst),
            1,
            "dispatch attendu 1 pour A, obtenu {} (résultat : {ra:?})",
            effets.load(Ordering::SeqCst)
        );
        assert!(ra.is_ok(), "A doit être admissible : {ra:?}");
    }

    /// Interruption réelle : l'enfant acquitte, dispatche (trace durable), atteint le
    /// rendez-vous AVANT le terminal, puis le parent le tue en SIGKILL, sans close ni
    /// flush. Le fsync du `Pending` est attesté par sa relecture après l'arrêt, séparément
    /// de l'arrêt lui-même. Une nouvelle admission du même tuple est `Unknown`, sans
    /// second dispatch.
    #[tokio::test]
    async fn un_enfant_tue_apres_effet_avant_terminal_ne_redispatche_pas() {
        if let Ok(dir) = std::env::var(ENV_ENFANT) {
            let dir = std::path::PathBuf::from(dir);
            let store = ObrainGraphStore::open(dir.join("base"), Creation::Interdite)
                .expect("ouverture enfant");
            let dossier = dir.clone();
            let _ = reserver(&store, cle_durable(), "bonjour", move || {
                tracer_dispatch_durable(&dossier);
                // Rendez-vous avant le terminal : l'effet ne rend jamais la main.
                ecrire_marqueur(&dossier, "rendezvous");
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(3600));
                }
            })
            .await;
            return;
        }

        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        // Création puis fermeture propre du parent : la base est libre pour l'enfant.
        drop(ObrainGraphStore::open(&base, Creation::Permise).expect("création"));
        let mut enfant = GardeEnfant(lancer_enfant(dir.path()));
        for _ in 0..1200 {
            if dir.path().join("rendezvous").exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        assert!(
            dir.path().join("rendezvous").exists(),
            "l'enfant n'a pas atteint le rendez-vous"
        );
        // Arrêt réel : SIGKILL, sans close ni flush.
        enfant.0.kill().unwrap();
        enfant.0.wait().unwrap();

        assert_eq!(
            lire_dispatchs(dir.path()),
            1,
            "un seul dispatch, tracé durablement"
        );
        let store = ObrainGraphStore::open(&base, Creation::Interdite).expect("réouverture");
        // Attestation du fsync, séparée de l'arrêt : le Pending survit au SIGKILL.
        let Lecture::Existante(t) =
            reserver_jusqu_au_pending(&store, cle_durable(), empreinte("bonjour"))
                .await
                .unwrap()
        else {
            panic!("le Pending de l'enfant doit être présent après SIGKILL");
        };
        assert_eq!(t.etat.as_deref(), Some("pending"));
        let tour = t.tour.expect("tour persisté");
        let mut effets = 0;
        let out = reserver(&store, cle_durable(), "bonjour", || {
            effets += 1;
            true
        })
        .await
        .unwrap();
        assert_eq!(out, Issue::Unknown { tour: Some(tour) });
        assert_eq!(effets, 0, "nouvel enfant : aucun second dispatch");
        assert_eq!(lire_dispatchs(dir.path()), 1, "la trace n'a pas doublé");
    }

    #[test]
    fn tuple_non_ferme_est_refuse_avant_toute_ecriture() {
        let (_dir, _chemin, store) = base_persistante();
        let err = valider(&cle("", "s1", "k1")).unwrap_err();
        assert!(format!("{err:#}").contains("rien n'a été écrit"));
        let rt = tokio::runtime::Runtime::new().unwrap();
        let res = rt.block_on(reserver(&store, cle("u1", " ", "k1"), "x", || {
            panic!("aucun effet pour un tuple non fermé")
        }));
        assert!(res.is_err());
        assert_eq!(compte_tours(&store), 0, "rien n'a été écrit");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn des_appels_concurrents_n_ont_qu_un_dispatch() {
        let (_dir, _chemin, store) = base_persistante();
        let store = Arc::new(store);
        let effets = Arc::new(AtomicUsize::new(0));
        let mut taches = Vec::new();
        for _ in 0..16 {
            let (store, effets) = (store.clone(), effets.clone());
            taches.push(tokio::spawn(async move {
                reserver(&store, cle("u1", "s1", "k1"), "bonjour", move || {
                    effets.fetch_add(1, Ordering::SeqCst);
                    true
                })
                .await
            }));
        }
        let mut issues = Vec::new();
        for t in taches {
            issues.push(t.await.unwrap().expect("admission"));
        }
        assert_eq!(effets.load(Ordering::SeqCst), 1, "un seul dispatch");
        let admis: Vec<_> = issues
            .iter()
            .filter(|i| matches!(i, Issue::Admitted { .. }))
            .collect();
        assert_eq!(admis.len(), 1, "un seul gagnant admis");
        let tour = match admis[0] {
            Issue::Admitted { tour } => *tour,
            _ => unreachable!(),
        };
        // Un perdant peut lire le `Pending` du gagnant (`Unknown`, même tour) : on n'attend
        // pas sa fin. Tous portent le même identifiant ; aucun n'admet.
        for i in &issues {
            match i {
                Issue::Admitted { tour: t } => assert_eq!(*t, tour),
                Issue::Unknown { tour: Some(t) } | Issue::Acquired { tour: t } => {
                    assert_eq!(*t, tour)
                }
                autre => panic!("issue inattendue pour un perdant : {autre:?}"),
            }
        }
        // Après le gagnant, un appel relit le terminal : `Acquired`, sans effet.
        let mut relecture = 0;
        let apres = reserver(&store, cle("u1", "s1", "k1"), "bonjour", || {
            relecture += 1;
            true
        })
        .await
        .unwrap();
        assert_eq!(apres, Issue::Acquired { tour });
        assert_eq!(relecture, 0);
        assert_eq!(
            compte_tours(&store),
            1,
            "une seule réservation dans la base"
        );
    }

    #[tokio::test]
    async fn un_fsync_en_echec_n_appelle_aucun_effet() {
        let store = ObrainGraphStore::open_temporary_avec(Durabilite::EchoueAPourTest)
            .expect("base temporaire à fsync défaillant");
        let mut effets = 0;
        let res = reserver(&store, cle("u1", "s1", "k1"), "bonjour", || {
            effets += 1;
            true
        })
        .await;
        assert!(res.is_err(), "le fsync échoué refuse l'admission");
        assert_eq!(effets, 0, "aucun effet quand l'acquittement échoue");
    }

    /// Mutant de barrière : sans fsync (`Durabilite::Aucune`, réservé aux tests), la
    /// frame n'est pas durable. La barrière doit refuser l'effet. Si le contrôle de
    /// borne est retiré du code, cet appel exécute l'effet et le témoin tombe rouge.
    #[tokio::test]
    async fn sans_fsync_la_barriere_refuse_l_effet() {
        let store = ObrainGraphStore::open_temporary_avec(Durabilite::Aucune)
            .expect("base temporaire sans fsync");
        let mut effets = 0;
        let res = reserver(&store, cle("u1", "s1", "k1"), "bonjour", || {
            effets += 1;
            true
        })
        .await;
        // Compteur d'abord : sans barrière, l'effet part (effets = 1) et le résultat est Ok.
        assert_eq!(
            effets, 0,
            "barrière de durabilité absente : effet exécuté {effets} fois (résultat : {res:?})"
        );
        assert!(res.is_err(), "frame non durable : refus attendu ({res:?})");
    }

    #[tokio::test]
    async fn la_borne_de_cette_frame_est_couverte_avant_l_effet() {
        let (_dir, _chemin, store) = base_persistante();
        let Lecture::Creee { borne, .. } =
            reserver_jusqu_au_pending(&store, cle("u1", "s1", "k1"), empreinte("bonjour"))
                .await
                .unwrap()
        else {
            panic!("création fraîche attendue");
        };
        let durable = durable_octets(&store).unwrap();
        assert!(
            durable >= borne,
            "frame non durable : {durable} < borne {borne}"
        );
    }

    /// Une frame écrite APRÈS la borne d'une réservation ne doit ni fausser cette borne
    /// ni la rendre refusée : la vérification porte sur la borne propre à la réservation.
    #[tokio::test]
    async fn une_frame_posterieure_ne_fausse_pas_la_borne() {
        let (_dir, chemin, store) = base_persistante();
        let Lecture::Creee { borne: borne_a, .. } =
            reserver_jusqu_au_pending(&store, cle("u1", "s1", "kA"), empreinte("a"))
                .await
                .unwrap()
        else {
            panic!("création fraîche attendue pour A");
        };
        let Lecture::Creee { borne: borne_b, .. } =
            reserver_jusqu_au_pending(&store, cle("u1", "s1", "kB"), empreinte("b"))
                .await
                .unwrap()
        else {
            panic!("création fraîche attendue pour B");
        };
        assert!(borne_b > borne_a, "B est écrite après A");
        assert!(
            taille_wal(&chemin).unwrap() > borne_a,
            "la frame de B est bien présente après la borne de A"
        );
        let durable = durable_octets(&store).unwrap();
        assert!(
            durable >= borne_a,
            "la borne de A reste couverte : {durable} < {borne_a}"
        );
    }

    /// Deux clés distinctes : chacune atteint son rendez-vous après son acquittement,
    /// et aucune n'exécute l'effet avant que l'autre ait acquitté.
    #[tokio::test]
    async fn deux_cles_distinctes_se_rejoignent_entre_retour_et_effet() {
        let (_dir, _chemin, store) = base_persistante();
        let barriere = Arc::new(tokio::sync::Barrier::new(2));
        let (ea, eb) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let (ra, rb) = tokio::join!(
            reserver_barreau(
                &store,
                cle("u1", "s1", "kA"),
                "a",
                || {
                    ea.fetch_add(1, Ordering::SeqCst);
                    true
                },
                Some(barriere.clone()),
            ),
            reserver_barreau(
                &store,
                cle("u1", "s1", "kB"),
                "b",
                || {
                    eb.fetch_add(1, Ordering::SeqCst);
                    true
                },
                Some(barriere.clone()),
            ),
        );
        assert!(matches!(ra.unwrap(), Issue::Admitted { .. }), "A admise");
        assert!(matches!(rb.unwrap(), Issue::Admitted { .. }), "B admise");
        assert_eq!(ea.load(Ordering::SeqCst), 1);
        assert_eq!(eb.load(Ordering::SeqCst), 1);
        assert_eq!(compte_tours(&store), 2);
    }

    /// Doublon de même clé pendant la fenêtre : le `Pending` de A existe, B n'exécute
    /// jamais l'effet et lit `Unknown`.
    #[tokio::test]
    async fn doublon_de_la_meme_cle_pendant_la_fenetre_est_unknown_sans_effet() {
        let (_dir, _chemin, store) = base_persistante();
        let lecture =
            reserver_jusqu_au_pending(&store, cle("u1", "s1", "k1"), empreinte("bonjour"))
                .await
                .unwrap();
        assert!(matches!(lecture, Lecture::Creee { .. }));
        let mut effets = 0;
        let out = reserver(&store, cle("u1", "s1", "k1"), "bonjour", || {
            effets += 1;
            true
        })
        .await
        .unwrap();
        assert!(matches!(out, Issue::Unknown { .. }), "{out:?}");
        assert_eq!(effets, 0, "doublon pendant la fenêtre : aucun effet");
    }

    #[tokio::test]
    async fn meme_identifiant_apres_reouverture() {
        let (_dir, chemin, store) = base_persistante();
        let premier = match reserver(&store, cle("u1", "s1", "k1"), "bonjour", || true)
            .await
            .unwrap()
        {
            Issue::Admitted { tour } => tour,
            autre => panic!("{autre:?}"),
        };
        drop(store);
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).expect("réouverture");
        let mut effets = 0;
        let apres = reserver(&store, cle("u1", "s1", "k1"), "bonjour", || {
            effets += 1;
            true
        })
        .await
        .unwrap();
        assert_eq!(apres, Issue::Acquired { tour: premier });
        assert_eq!(effets, 0, "après réouverture : aucun nouvel effet");
    }

    #[tokio::test]
    async fn pending_sans_terminal_apres_reouverture_est_unknown() {
        // Crash APRÈS le Pending durable, AVANT l'effet et le terminal.
        let (_dir, chemin, store) = base_persistante();
        let lecture =
            reserver_jusqu_au_pending(&store, cle("u1", "s1", "k1"), empreinte("bonjour"))
                .await
                .unwrap();
        assert!(matches!(lecture, Lecture::Creee { .. }));
        drop(store);
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).expect("réouverture");
        let mut effets = 0;
        let apres = reserver(&store, cle("u1", "s1", "k1"), "bonjour", || {
            effets += 1;
            true
        })
        .await
        .unwrap();
        assert!(matches!(apres, Issue::Unknown { .. }), "{apres:?}");
        assert_eq!(effets, 0, "Pending sans terminal : jamais rejoué");
    }

    #[tokio::test]
    async fn crash_apres_effet_avant_terminal_reste_unknown() {
        // L'effet a eu lieu, puis le processus meurt avant l'écriture terminale.
        let (_dir, chemin, store) = base_persistante();
        let mut effets_avant_crash = 0;
        let lecture =
            reserver_jusqu_au_pending(&store, cle("u1", "s1", "k1"), empreinte("bonjour"))
                .await
                .unwrap();
        assert!(matches!(lecture, Lecture::Creee { .. }));
        effets_avant_crash += 1; // l'appelant a dispatché une fois
        drop(store);
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).expect("réouverture");
        let mut effets_apres = 0;
        let apres = reserver(&store, cle("u1", "s1", "k1"), "bonjour", || {
            effets_apres += 1;
            true
        })
        .await
        .unwrap();
        assert!(matches!(apres, Issue::Unknown { .. }), "{apres:?}");
        assert_eq!(
            effets_avant_crash + effets_apres,
            1,
            "un seul effet au total"
        );
    }

    #[tokio::test]
    async fn crash_entre_champs_avant_fsync_n_admet_rien_de_partiel() {
        // Interruption AVANT le 3ᵉ champ : le nœud est partiel, rien n'est acquitté.
        let (_dir, chemin, store) = base_persistante();
        store.interrompre_au_prochain(Interruption::AvantEtape(3));
        let err =
            reserver_jusqu_au_pending(&store, cle("u1", "s1", "k1"), empreinte("bonjour")).await;
        assert!(err.is_err(), "l'interruption refuse l'acquittement");
        drop(store);
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).expect("réouverture");
        let mut effets = 0;
        let apres = reserver(&store, cle("u1", "s1", "k1"), "bonjour", || {
            effets += 1;
            true
        })
        .await
        .unwrap();
        // Un nœud partiel est Unknown (jamais admis) ; sans nœud, l'admission est fraîche.
        match apres {
            Issue::Unknown { .. } => assert_eq!(effets, 0),
            Issue::Admitted { .. } => assert_eq!(effets, 1),
            autre => panic!("{autre:?}"),
        }
    }

    #[tokio::test]
    async fn meme_tuple_autre_contenu_est_un_conflit_sans_effet() {
        let (_dir, _chemin, store) = base_persistante();
        reserver(&store, cle("u1", "s1", "k1"), "bonjour", || true)
            .await
            .unwrap();
        let mut effets = 0;
        let out = reserver(&store, cle("u1", "s1", "k1"), "autre", || {
            effets += 1;
            true
        })
        .await
        .unwrap();
        assert_eq!(out, Issue::Conflict);
        assert_eq!(effets, 0);
    }

    #[tokio::test]
    async fn tuple_partiel_n_est_pas_un_doublon() {
        let (_dir, _chemin, store) = base_persistante();
        reserver(&store, cle("u1", "s1", "k1"), "bonjour", || true)
            .await
            .unwrap();
        let out = reserver(&store, cle("u1", "s2", "k1"), "bonjour", || true)
            .await
            .unwrap();
        assert!(matches!(out, Issue::Admitted { .. }), "{out:?}");
    }
}
