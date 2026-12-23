//! The functions, structs, traits and enums of the code by their name, on obrain: where a call leads, what
//! implements a trait, who refers to a symbol.
//!
//! # Not the engine's index
//!
//! The engine finds the nodes that hold a value, and declares an index on the property for that. From then on
//! it keeps in memory a copy of every property that is written, whatever the node, and writes that copy again,
//! whole, at each full flush (obrain rev 7bf000f, `poser_propriete_noeud`, `persist_properties`): a write costs
//! what the process has written since it started.
//!
//! # Rules
//!
//! - **Eight bytes a name**: a hash of it, and the node. The name itself is read again from the base each time:
//!   a symbol that is gone, or that has another name since, is left out there.
//! - **A name is noted before the engine has it**: by `Ecriture::poser`, which every name goes through,
//!   whatever it names.
//! - The names that the base had when it opened are read when someone first looks for one, without waiting for
//!   the writer: what is written meanwhile is noted all the same.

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

/// The hash of a name, and a node: the engine numbers them on 32 bits.
type Place = (u32, u32);

fn empreinte(nom: &str) -> u32 {
    let mut melange = DefaultHasher::new();
    nom.hash(&mut melange);
    melange.finish() as u32
}

#[derive(Default)]
pub(in crate::obrain) struct Noms {
    /// Those that the base had, in order.
    anciens: OnceLock<Vec<Place>>,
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
    pub(in crate::obrain) fn noter(&self, noeud: NodeId, nom: &str) {
        let nouveaux = self.nouveaux.write();
        let mut nouveaux = nouveaux.unwrap_or_else(PoisonError::into_inner);
        nouveaux.insert((empreinte(nom), noeud.0 as u32));
    }

    /// The functions, structs, traits and enums of this name in the whole base, the oldest first.
    pub(super) fn homonymes(&self, db: &ObrainDB, nom: &str) -> Vec<Homonyme> {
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
    let (store, cle) = (db.store(), PropertyKey::new(NOM));
    let noeuds = NOMMES.map(|genre| etiquettes::noeuds(db, genre.etiquette()));
    let place = |noeud: NodeId| {
        let nom = store.get_node_property(noeud, &cle)?;
        Some((empreinte(nom.as_str()?), noeud.0 as u32))
    };
    let mut places: Vec<Place> = noeuds.into_iter().flatten().filter_map(place).collect();
    places.sort_unstable();
    places
}
