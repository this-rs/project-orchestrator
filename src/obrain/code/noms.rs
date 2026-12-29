//! The functions, structs, traits and enums of the code by their name, on obrain: where a call leads, what
//! implements a trait, who refers to a symbol.
//!
//! # Not the engine's index
//!
//! The engine finds the nodes that hold a value, and declares an index on the property for that. Until
//! obrain#661, it then kept in memory a copy of every property that was written, whatever the node, and wrote
//! that copy again, whole, at each full flush: a write cost what the process had written since it started. Its
//! index is open to use since, and on disk; it holds the names of all nodes, not only those of symbols.
//!
//! # Rules
//!
//! - **Eight bytes a name**: a hash of it, and the node. The name itself is read again from the base each time:
//!   a symbol that is gone, or that has another name since, is left out there.
//! - **A name is noted before the engine has it**: by `Ecriture::poser`, which every name goes through. That of
//!   what is no symbol is not.
//! - **What is kept follows what the base holds**, not all that was written: a name goes with its symbol
//!   ([`Noms::oublier`]). None takes another: a function of another name is another symbol.
//! - The names that the base had when it opened are read when someone first looks for one, without waiting for
//!   the writer: what is written meanwhile is noted all the same. It takes seconds on a million symbols:
//!   who holds the indexes or the writer asks for them before (`connaitre_les_noms`).

use std::collections::BTreeSet;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{OnceLock, PoisonError, RwLock};

use obrain_common::types::{NodeId, PropertyKey};
use obrain_engine::ObrainDB;

use super::symboles::Genre;
use crate::obrain::etiquettes;
use crate::obrain::vues::texte;

/// The property that holds the name of a node.
pub(in crate::obrain) const NOM: &str = "name";

/// The kinds of symbol that have one.
const NOMMES: [Genre; 4] = [
    Genre::Fonction,
    Genre::Structure,
    Genre::Trait,
    Genre::Enumeration,
];

/// How many names are read at a time.
const LOT: usize = 4096;

/// The hash of a name, and a node: the engine numbers them on 32 bits.
pub(in crate::obrain) type Place = (u32, u32);

fn empreinte(nom: &str) -> u32 {
    let mut melange = DefaultHasher::new();
    nom.hash(&mut melange);
    melange.finish() as u32
}

#[derive(Default)]
pub(in crate::obrain) struct Noms {
    /// Those that the base had, in order.
    anciens: OnceLock<Vec<Place>>,
    /// Those that came since, and are still there.
    nouveaux: RwLock<BTreeSet<Place>>,
}

/// A symbol found by its name.
#[derive(Clone)]
pub(super) struct Homonyme {
    pub(super) noeud: NodeId,
    pub(super) genre: Genre,
    pub(super) fichier: String,
    pub(super) projet: String,
}

impl Noms {
    /// The name that a node is about to have.
    pub(in crate::obrain) fn noter(&self, db: &ObrainDB, noeud: NodeId, nom: &str) {
        if Genre::du_noeud(db, noeud).is_some_and(|genre| NOMMES.contains(&genre)) {
            let nouveaux = self.nouveaux.write();
            let mut nouveaux = nouveaux.unwrap_or_else(PoisonError::into_inner);
            nouveaux.insert((empreinte(nom), noeud.0 as u32));
        }
    }

    /// Where the name that a node has is kept, if it has one.
    pub(in crate::obrain) fn place(db: &ObrainDB, noeud: NodeId) -> Option<Place> {
        let nom = db
            .store()
            .get_node_property(noeud, &PropertyKey::new(NOM))?;
        Some((empreinte(nom.as_str()?), noeud.0 as u32))
    }

    /// The node that was there is gone.
    pub(in crate::obrain) fn oublier(&self, place: Place) {
        let nouveaux = self.nouveaux.write();
        nouveaux
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&place);
    }

    /// Reads the names that the base had, unless it is done.
    pub(super) fn connaitre(&self, db: &ObrainDB) {
        self.anciens.get_or_init(|| lire(db));
    }

    pub(super) fn sont_connus(&self) -> bool {
        self.anciens.get().is_some()
    }

    /// The functions, structs, traits and enums of this name in the whole base, the oldest first.
    pub(super) fn homonymes(&self, db: &ObrainDB, nom: &str) -> Vec<Homonyme> {
        self.homonymes_apres(db, nom, lire)
    }

    /// The same, `lire` giving the names that the base has when nobody read them yet.
    fn homonymes_apres(
        &self,
        db: &ObrainDB,
        nom: &str,
        lire: impl FnOnce(&ObrainDB) -> Vec<Place>,
    ) -> Vec<Homonyme> {
        let empreinte = empreinte(nom);
        let anciens = self.anciens.get_or_init(|| lire(db));
        let premier = anciens.partition_point(|(autre, _)| *autre < empreinte);
        let anciens = anciens[premier..].iter();
        let anciens = anciens.take_while(|(autre, _)| *autre == empreinte);
        let mut places: BTreeSet<Place> = anciens.copied().collect();
        let nouveaux = self.nouveaux.read();
        let nouveaux = nouveaux.unwrap_or_else(PoisonError::into_inner);
        places.extend(nouveaux.range((empreinte, 0)..=(empreinte, u32::MAX)));
        drop(nouveaux);
        let decrire = |(_, noeud): Place| {
            let noeud = NodeId(noeud.into());
            let genre = Genre::du_noeud(db, noeud)?;
            (texte(db, noeud, NOM)? == nom).then(|| Homonyme {
                noeud,
                genre,
                fichier: texte(db, noeud, "file_path").unwrap_or_default(),
                projet: texte(db, noeud, "project_id").unwrap_or_default(),
            })
        };
        places.into_iter().filter_map(decrire).collect()
    }
}

fn lire(db: &ObrainDB) -> Vec<Place> {
    let mut places: Vec<Place> = Vec::new();
    for genre in NOMMES {
        for lot in etiquettes::noeuds(db, genre.etiquette()).chunks(LOT) {
            let noms = db
                .store()
                .get_node_property_batch(lot, &PropertyKey::new(NOM));
            let nommes = lot.iter().zip(&noms);
            let siennes = nommes.filter_map(|(n, nom)| {
                let nom = nom.as_ref()?.as_str()?;
                Some((empreinte(nom), n.0 as u32))
            });
            places.extend(siennes);
        }
    }
    places.sort_unstable();
    places
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use serde_json::{from_value, json};
    use uuid::Uuid;

    use super::*;
    use crate::neo4j::models::{FileNode, FunctionNode};
    use crate::neo4j::traits::{CodeStore, ProjectStore};
    use crate::obrain::{Creation, ObrainGraphStore};
    use crate::test_helpers::test_project;

    const FICHIER: &str = "/essai/un.rs";

    fn une_fonction(nom: &str, ligne: u32) -> FunctionNode {
        let dite = json!({"name": nom, "visibility": "private", "params": [], "generics": [], "complexity": 1,
            "is_async": false, "is_unsafe": false, "file_path": FICHIER, "line_start": ligne, "line_end": ligne});
        from_value(dite).unwrap()
    }

    /// A project and a file, in a new base.
    async fn une_base(dossier: &std::path::Path) -> (ObrainGraphStore, Uuid) {
        let store = ObrainGraphStore::open(dossier.join("base"), Creation::Permise).unwrap();
        let projet = test_project();
        store.create_project(&projet).await.unwrap();
        let fichier = FileNode {
            path: FICHIER.to_string(),
            language: "rust".to_string(),
            hash: "un".to_string(),
            last_parsed: chrono::Utc::now(),
            project_id: Some(projet.id),
        };
        store.upsert_file(&fichier).await.unwrap();
        (store, projet.id)
    }

    /// What is kept is the names of the symbols that are there: not those of the rest, nor one more each time a
    /// file is read again.
    #[tokio::test]
    async fn what_is_kept_of_the_names_follows_the_symbols() {
        let dossier = tempfile::tempdir().unwrap();
        let (store, projet) = une_base(dossier.path()).await;
        let gardes = || store.interne.noms.nouveaux.read().unwrap().len();
        for n in 0..50 {
            let nom = Some(format!("renamed {n}"));
            let renomme = store.update_project(projet, nom, None, None, None).await;
            renomme.unwrap();
        }
        assert_eq!(gardes(), 0);
        let fonctions: Vec<_> = (1..=40)
            .map(|n| une_fonction(&format!("f{n}"), n))
            .collect();
        for _ in 0..3 {
            store.batch_upsert_functions(&fonctions).await.unwrap();
            assert_eq!(gardes(), 40);
        }
        store.delete_file(FICHIER).await.unwrap();
        assert_eq!(gardes(), 0);
        assert!(store
            .interne
            .noms
            .homonymes(&store.interne.db, "f1")
            .is_empty());
    }

    /// The names of the base are read, then a function is written, then the reading ends: both are found.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_name_written_during_the_first_reading_is_found() {
        let dossier = tempfile::tempdir().unwrap();
        let (store, _) = une_base(dossier.path()).await;
        store
            .upsert_function(&une_fonction("before", 1))
            .await
            .unwrap();
        store.close().await.unwrap();
        drop(store);
        let store =
            ObrainGraphStore::open(dossier.path().join("base"), Creation::Interdite).unwrap();

        let pendant = une_fonction("during", 2);
        let lire_et_laisser_ecrire = |db: &ObrainDB| {
            let places = lire(db);
            let ecriture =
                tokio::time::timeout(Duration::from_secs(20), store.upsert_function(&pendant));
            let ecrite = tokio::task::block_in_place(|| {
                tokio::runtime::Handle::current().block_on(ecriture)
            });
            ecrite
                .expect("a write does not wait for the reading")
                .unwrap();
            places
        };
        let (noms, db) = (&store.interne.noms, &store.interne.db);
        let trouvees = noms.homonymes_apres(db, "during", lire_et_laisser_ecrire);
        assert_eq!(trouvees.len(), 1);
        assert_eq!(noms.homonymes(db, "before").len(), 1);
    }
}
