//! What the engine refuses without a word to its caller.
//!
//! Its setters answer nothing. A value that its files refuse stays in memory, is read back as if it had
//! been written, and is gone at the next start; its log alone says so (obrain rev 7bf000f,
//! `poser_propriete_noeud`). `Ecriture::poser` asks here whether a value is where a start will look for
//! it, and a write that misses one is not acknowledged.
//!
//! One stop makes the engine refuse every text from then on: [`ecrire_les_pages_prises`] undoes it.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use obrain_common::types::{EdgeId, NodeId, PropertyKey, Value};
use obrain_engine::ObrainDB;
use obrain_substrate::blob_column_registry::BLOB_COLUMN_THRESHOLD_BYTES;
use obrain_substrate::borne_allocation::BorneAllocation;
use obrain_substrate::heap::{HeapPage, HEAP_PAGE_MAGIC, HEAP_PAGE_SIZE};
use obrain_substrate::props_zone::PROPS_HEAP_V2_FILENAME;
use obrain_substrate::store::EtatPropriete;
use obrain_substrate::view::{StrView, StrViewSource};

use super::borne_encodee;

/// The texts are in a file of pages, and a new one goes in the last page. A process that stops between
/// taking the number of a new page and writing it leaves a number that the next process takes for its
/// last page (`PropsZone::brancher_borne`): one that is not in the file refuses every text for as long as
/// the base lives. Such pages are written here, empty.
///
/// True when the file grew: the engine, which maps it when it opens, has to open again.
pub(super) fn ecrire_les_pages_prises(chemin: &Path) -> std::io::Result<bool> {
    let taille = HEAP_PAGE_SIZE as u64;
    let prises = BorneAllocation::ouvrir(chemin)
        .map_err(std::io::Error::other)?
        .pages_tas();
    let textes = chemin.join(PROPS_HEAP_V2_FILENAME);
    let mut fichier = File::options().read(true).write(true).open(textes)?;
    let presentes = fichier.metadata()?.len() / taille;

    let mut premiere = prises;
    while premiere > 0 {
        let numero = premiere - 1;
        let mut octets = [0; HEAP_PAGE_SIZE];
        fichier.seek(SeekFrom::Start(numero * taille))?;
        if numero < presentes {
            fichier.read_exact(&mut octets)?;
            fichier.seek(SeekFrom::Start(numero * taille))?;
        }
        if octets[..4] == HEAP_PAGE_MAGIC.to_le_bytes() {
            break;
        }
        // Not written, or filled by a process that took it for its last page: it is what it holds, under
        // the head that it misses.
        fichier.write_all(&coiffee(numero as u32, &octets))?;
        premiere = numero;
    }
    if premiere < prises {
        fichier.sync_all()?;
    }
    Ok(prises > presentes)
}

/// The bytes of a page of texts, under a head that says what it is.
fn coiffee(numero: u32, octets: &[u8; HEAP_PAGE_SIZE]) -> [u8; HEAP_PAGE_SIZE] {
    let mut page = HeapPage::new(numero);
    page.header.entry_count = u16::from_le_bytes([octets[12], octets[13]]);
    page.header.free_offset = u16::from_le_bytes([octets[14], octets[15]]);
    page.payload.copy_from_slice(&octets[16..]);
    page.seal_crc32();
    let mut coiffee = *octets;
    coiffee[..4].copy_from_slice(&page.header.magic.to_le_bytes());
    coiffee[4..8].copy_from_slice(&page.header.page_id.to_le_bytes());
    coiffee[8..12].copy_from_slice(&page.header.crc32.to_le_bytes());
    coiffee
}

/// Whether the files of the base hold this value of a node.
pub(super) fn noeud_tient(db: &ObrainDB, noeud: NodeId, cle: &str, valeur: &Value) -> bool {
    let Some(base) = db.substrate_handle() else {
        return true;
    };
    match valeur {
        Value::String(texte) => dans_les_fichiers(base.node_prop_str_view(noeud, cle), texte),
        _ => match base.lire_etat_propriete(noeud, cle) {
            Ok(EtatPropriete::Presente { valeur: lue, .. }) if meme(&lue, valeur) => true,
            // A vector and a long value have files of their own, that nothing reads without the memory.
            // It has no vector; a long list that was refused goes with texts that were.
            _ => {
                let ailleurs = matches!(valeur, Value::Vector(_))
                    || borne_encodee(valeur) > BLOB_COLUMN_THRESHOLD_BYTES;
                let lue = || db.store().get_node_property(noeud, &PropertyKey::new(cle));
                ailleurs && lue().is_some_and(|lue| meme(&lue, valeur))
            }
        },
    }
}

/// [`noeud_tient`] for an edge.
pub(super) fn arete_tient(db: &ObrainDB, arete: EdgeId, cle: &str, valeur: &Value) -> bool {
    let Some(base) = db.substrate_handle() else {
        return true;
    };
    match valeur {
        Value::String(texte) => dans_les_fichiers(base.edge_prop_str_view(arete, cle), texte),
        _ => {
            // What the files refuse of the edges is all that the memory holds of them.
            let lue = db.store().get_edge_property(arete, &PropertyKey::new(cle));
            base.edge_properties_count() == Some(0) && lue.is_some_and(|lue| meme(&lue, valeur))
        }
    }
}

fn dans_les_fichiers(vue: Option<StrView<'_>>, texte: &str) -> bool {
    vue.is_some_and(|vue| vue.source() != StrViewSource::Shared && vue.as_str() == texte)
}

/// The equality of what was written and read back: a number that is not one is itself.
fn meme(lue: &Value, voulue: &Value) -> bool {
    match (lue, voulue) {
        (Value::Float64(a), Value::Float64(b)) => a.to_bits() == b.to_bits(),
        (Value::Vector(a), Value::Vector(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
        }
        (Value::List(a), Value::List(b)) => {
            a.len() == b.len() && a.iter().zip(b.iter()).all(|(a, b)| meme(a, b))
        }
        _ => lue == voulue,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A base closed after these texts, whose last page of texts is full to the end of its file.
    fn une_base(chemin: &Path, textes: usize) -> Vec<NodeId> {
        let db = ObrainDB::open(chemin).unwrap();
        let noeuds: Vec<_> = (0..textes)
            .map(|n| {
                let nom = Value::from(format!("{n} {}", "x".repeat(200)));
                super::super::etiquettes::creer_avec(&db, "Note", vec![("nom", nom)])
            })
            .collect();
        db.close().unwrap();
        noeuds
    }

    fn les_textes(chemin: &Path) -> File {
        let textes = chemin.join(PROPS_HEAP_V2_FILENAME);
        File::options().read(true).write(true).open(textes).unwrap()
    }

    /// What a process leaves that stopped between taking these pages and writing them, `presentes` of them
    /// being in the file.
    fn prendre_des_pages(chemin: &Path, combien: u64, presentes: u64) {
        let borne = BorneAllocation::ouvrir(chemin).unwrap();
        let ecrites = borne.reserver_pages_tas(combien);
        let taille = (ecrites + presentes) * HEAP_PAGE_SIZE as u64;
        les_textes(chemin).set_len(taille).unwrap();
    }

    fn valeurs() -> [Value; 8] {
        [
            Value::from("un texte"),
            Value::from("y".repeat(3000)),
            Value::List(vec![Value::from("a"), Value::from("b")].into()),
            Value::List(vec![Value::from("z".repeat(200)); 4].into()),
            Value::from(7_i64),
            Value::from(f64::NAN),
            Value::from(true),
            Value::Vector(vec![0.5_f32, f32::NAN, -1.0].into()),
        ]
    }

    #[test]
    fn a_page_taken_and_never_written_refuses_the_texts_until_it_is_written() {
        for (pages, presentes) in [(1, 0), (3, 0), (3, 1)] {
            let dir = tempfile::tempdir().unwrap();
            let chemin = dir.path();
            let anciens = une_base(chemin, 40);
            prendre_des_pages(chemin, pages, presentes);

            // The defect of the engine, so that a rev that no longer has it is seen here.
            let db = ObrainDB::open(chemin).unwrap();
            let perdu = super::super::etiquettes::creer(&db, "Note");
            let nom = Value::from("perdu");
            // hors-poser: what a test writes behind the backend
            db.set_node_property(perdu, "nom", nom.clone());
            let lu = db
                .store()
                .get_node_property(perdu, &PropertyKey::new("nom"));
            assert_eq!(lu, Some(nom.clone()), "the engine says that it has it");
            assert!(!noeud_tient(&db, perdu, "nom", &nom));
            db.close().unwrap();
            drop(db);

            assert!(ecrire_les_pages_prises(chemin).unwrap());
            assert!(!ecrire_les_pages_prises(chemin).unwrap(), "once");
            let db = ObrainDB::open(chemin).unwrap();
            assert_eq!(
                db.store()
                    .get_node_property(perdu, &PropertyKey::new("nom")),
                None
            );
            for (n, valeur) in valeurs().iter().enumerate() {
                let cle = format!("valeur{n}");
                assert!(!noeud_tient(&db, perdu, &cle, valeur), "{valeur:?}");
                // hors-poser: what a test writes behind the backend
                db.set_node_property(perdu, &cle, valeur.clone());
                assert!(noeud_tient(&db, perdu, &cle, valeur), "{valeur:?}");
            }
            // hors-poser: what a test writes behind the backend
            db.set_node_property(perdu, "nom", nom.clone());
            db.close().unwrap();
            drop(db);

            let db = ObrainDB::open(chemin).unwrap();
            assert!(noeud_tient(&db, perdu, "nom", &nom), "{pages} {presentes}");
            for (n, noeud) in anciens.iter().enumerate() {
                let nom = Value::from(format!("{n} {}", "x".repeat(200)));
                assert!(noeud_tient(&db, *noeud, "nom", &nom), "{n}");
            }
        }
    }

    /// The page was in the file: the engine filled it, and its head does not say that it is one.
    #[test]
    fn a_page_that_was_filled_without_its_head_keeps_its_texts() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path();
        une_base(chemin, 40);
        prendre_des_pages(chemin, 1, 1);
        let db = ObrainDB::open(chemin).unwrap();
        let nom = Value::from("dans la page sans tête");
        let noeud = super::super::etiquettes::creer_avec(&db, "Note", vec![("nom", nom.clone())]);
        db.close().unwrap();
        drop(db);

        let derniere = BorneAllocation::ouvrir(chemin).unwrap().pages_tas() - 1;
        let tete = || {
            let mut tete = [0; 4];
            let mut fichier = les_textes(chemin);
            let debut = SeekFrom::Start(derniere * HEAP_PAGE_SIZE as u64);
            fichier.seek(debut).unwrap();
            fichier.read_exact(&mut tete).unwrap();
            tete
        };
        assert_eq!(tete(), [0; 4]);
        assert!(!ecrire_les_pages_prises(chemin).unwrap());
        assert_eq!(tete(), HEAP_PAGE_MAGIC.to_le_bytes());
        let db = ObrainDB::open(chemin).unwrap();
        assert!(noeud_tient(&db, noeud, "nom", &nom));
    }

    #[test]
    fn an_edge_tells_what_its_files_refused() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path();
        let noeuds = une_base(chemin, 40);
        prendre_des_pages(chemin, 1, 0);
        let db = ObrainDB::open(chemin).unwrap();
        let arete = db.create_edge(noeuds[0], noeuds[1], "RELATES_TO");
        let texte = Value::from("un texte");
        // hors-poser: what a test writes behind the backend
        db.set_edge_property(arete, "poids", Value::from(0.5));
        assert!(arete_tient(&db, arete, "poids", &Value::from(0.5)));
        // hors-poser: what a test writes behind the backend
        db.set_edge_property(arete, "texte", texte.clone());
        assert!(!arete_tient(&db, arete, "texte", &texte));
        assert!(!arete_tient(&db, arete, "poids", &Value::from(0.5)));
        db.close().unwrap();
        drop(db);

        ecrire_les_pages_prises(chemin).unwrap();
        let db = ObrainDB::open(chemin).unwrap();
        for (n, valeur) in valeurs().iter().enumerate() {
            let cle = format!("valeur{n}");
            // hors-poser: what a test writes behind the backend
            db.set_edge_property(arete, &cle, valeur.clone());
            assert!(arete_tient(&db, arete, &cle, valeur), "{valeur:?}");
        }
    }
}
