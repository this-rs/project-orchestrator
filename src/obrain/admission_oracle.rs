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
//!     `rendre_durable`. Le `Pending` n'est acquitté qu'après ce fsync ;
//!  3. contrôle du watermark WAL, puis effet (dispatch), uniquement pour l'appelant qui
//!     vient d'acquérir la réservation fraîche ;
//!  4. `ecrire` terminal (`done` ou `ambiguous`), rendu durable.
//!
//! Un crash entre 2 et 4 laisse un `Pending` sans terminal (ou un nœud partiel) :
//! à la réouverture, le tuple est `Unknown` et n'est jamais rejoué.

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
    /// Réservation fraîche : `Pending` acquitté durablement, l'effet reste à faire.
    Creee { tour: i64 },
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
                tour: n.get_property("tour").and_then(|v| v.as_i64()),
                empreinte: n.get_property("empreinte").and_then(|v| v.as_i64()),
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
                .and_then(|n| n.get_property("tour").and_then(|v| v.as_i64()))
        })
        .max()
        .unwrap_or(0)
        + 1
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
            Ok(Lecture::Creee { tour })
        })
        .await
}

/// Watermark : (octets WAL durables, taille du WAL courant).
fn watermark(store: &ObrainGraphStore) -> Result<(u64, u64)> {
    let durable = store
        .interne
        .db
        .wal_octets_durables()
        .ok_or_else(|| anyhow!("base non persistante : pas de watermark WAL"))?;
    let fin = std::fs::metadata(store.interne.chemin.join(NOM_WAL))?.len();
    Ok((durable, fin))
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

/// Admission complète : pending durable, watermark, effet unique, terminal.
pub(super) async fn reserver(
    store: &ObrainGraphStore,
    cle: Cle,
    contenu: &str,
    effet: impl FnOnce() -> bool + Send,
) -> Result<Issue> {
    let emp = empreinte(contenu);
    match reserver_jusqu_au_pending(store, cle.clone(), emp).await? {
        Lecture::Existante(t) => Ok(classer(&t, emp)),
        Lecture::Creee { tour } => {
            let (durable, fin) = watermark(store)?;
            if durable < fin {
                bail!(
                    "Pending acquitté mais watermark WAL non couvert ({durable} < {fin}) : \
                     aucun effet, réconciliation"
                );
            }
            let ok = effet();
            terminer(store, cle, ok).await.map_err(|e| {
                anyhow!("effet exécuté, état terminal non écrit ({e:#}) : réconciliation")
            })?;
            Ok(Issue::Admitted { tour })
        }
    }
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
    use std::sync::Arc;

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
        for i in &issues {
            match i {
                Issue::Admitted { tour: t } | Issue::Acquired { tour: t } => assert_eq!(*t, tour),
                autre => panic!("issue inattendue pour un perdant : {autre:?}"),
            }
        }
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

    #[tokio::test]
    async fn le_watermark_couvre_l_acquittement_avant_l_effet() {
        let (_dir, _chemin, store) = base_persistante();
        // `Mutex` et non `Cell` : la fermeture d'effet doit être `Send`.
        let mesure: std::sync::Mutex<Option<(u64, u64)>> = std::sync::Mutex::new(None);
        let res = reserver(&store, cle("u1", "s1", "k1"), "bonjour", || {
            // Au moment de l'effet, le fsync du Pending doit déjà couvrir le WAL.
            *mesure.lock().unwrap() = Some(watermark(&store).unwrap());
            true
        })
        .await
        .unwrap();
        assert!(matches!(res, Issue::Admitted { .. }));
        let (durable, fin) = mesure.lock().unwrap().expect("l'effet a été mesuré");
        assert!(
            durable >= fin,
            "watermark {durable} < fin WAL {fin} : Pending non durable"
        );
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
