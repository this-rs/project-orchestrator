//! What is searched is read when someone first needs it, one kind at a time.
//!
//! Reading a kind takes long: every document of it, then the text index that the engine builds from them. The base opens
//! without that. PO asks for each kind as soon as it has started (`lib.rs`); who needs one before that waits for this one
//! alone, and the rest of PO for none.
//!
//! # Rules
//!
//! - **Nothing writes a document of a kind that was not read.** Every write asks for its kind first
//!   ([`ObrainSearchStore::lu`]), before it takes the writer lock. So no document of a kind changes while it is read, and
//!   nobody waits for a reading with that lock in hand.
//! - **What a stop left half done.** The documents of a batch that never reached its commit point go when the base opens
//!   ([`achever`]), and are looked for only when there is such a batch. A text that does not say what its document says is
//!   written again by the reading, under the writer lock.
//! - **A reading that fails is tried again** by the next one who needs the kind.
//! - **A base that closes stops the readings under way**, waits for them, and none starts after. Only the engine making
//!   one text index is waited for to its end.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Instant;

use obrain_core::graph::lpg::Node;

use super::*;
use crate::obrain::ferme_ou_indetermine;

/// The four kinds, each once it is read.
#[derive(Default)]
pub(in crate::obrain) struct Recherche {
    genres: [Mutex<Option<Arc<Lu>>>; 4],
    /// The engine keeps one list of its indexes, and writes it whole: they are made one after the other.
    indexation: Mutex<()>,
    /// The base closes: what is being read is of no use any more.
    arret: AtomicBool,
}

/// A kind that was read.
pub(in crate::obrain) struct Lu {
    pub(super) genre: Genre,
    corpus: RwLock<Corpus>,
    /// What the reading found and repaired.
    pub(in crate::obrain) rapport: RapportOuverture,
}

fn verrou<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Lu {
    pub(super) fn corpus(&self) -> Result<RwLockReadGuard<'_, Corpus>> {
        let corpus = self.corpus.read();
        corpus.map_err(|_| anyhow!("verrou de la recherche obrain empoisonné"))
    }

    /// Hold the guard for in-memory work only, once the write is durable.
    pub(super) fn corpus_mut(&self) -> Result<RwLockWriteGuard<'_, Corpus>> {
        let corpus = self.corpus.write();
        corpus.map_err(|_| anyhow!("verrou de la recherche obrain empoisonné"))
    }
}

impl Recherche {
    /// A kind that was read already, when that can be said without waiting.
    pub(super) fn deja_lue(&self, genre: Genre) -> Option<Arc<Lu>> {
        self.genres[genre as usize].try_lock().ok()?.clone()
    }

    /// Stops the readings under way, and waits for them. None starts after.
    pub(in crate::obrain) fn arreter(&self) -> [MutexGuard<'_, Option<Arc<Lu>>>; 4] {
        self.arret.store(true, Ordering::Release);
        self.genres.each_ref().map(verrou)
    }

    fn continuer(&self) -> Result<()> {
        if self.arret.load(Ordering::Acquire) {
            bail!("la base obrain se ferme : ce que l'on cherche n'est plus lu");
        }
        Ok(())
    }
}

impl Interne {
    /// The documents of a kind, read now if nobody did. Never with the writer lock in hand.
    pub(super) fn genre_lu(&self, genre: Genre) -> Result<Arc<Lu>> {
        let mut lu = verrou(&self.recherche.genres[genre as usize]);
        if let Some(lu) = &*lu {
            return Ok(lu.clone());
        }
        ferme_ou_indetermine(self)?;
        let nouveau = Arc::new(match genre {
            Genre::Code => lire::<CodeDocument>(self),
            Genre::Decision => lire::<DecisionDocument>(self),
            Genre::Note => lire::<NoteDocument>(self),
            Genre::Message => lire::<MessageDocument>(self),
        }?);
        *lu = Some(nouveau.clone());
        Ok(nouveau)
    }

    /// The four kinds, read now if nobody did.
    pub(in crate::obrain) fn toute_la_recherche(&self) -> Result<Vec<Arc<Lu>>> {
        GENRES
            .map(|genre| self.genre_lu(genre))
            .into_iter()
            .collect()
    }
}

/// What a node of a kind holds.
enum Tenu {
    /// Its creation never reached its end.
    Brouillon,
    Document {
        id: String,
        cles: Cles,
        /// What it should be found by, when the base says something else.
        texte: Option<String>,
    },
    Illisible {
        id: Option<String>,
        cles: Option<Cles>,
        raison: String,
    },
}

impl Tenu {
    fn de<D: Document>(db: &ObrainDB, noeud: NodeId, n: &Node) -> Self {
        let get = |cle: &str| n.get_property(cle).filter(|v| !matches!(v, Value::Null));
        let chaine = |cle: &str| get(cle).and_then(Value::as_str);
        let vide = n.properties.is_empty() && db.store().out_degree(noeud) == 0;
        if vide || get(BROUILLON).is_some() {
            return Self::Brouillon;
        }
        let (id, json) = (chaine(ID), chaine(DOC));
        let raison = match json.map(serde_json::from_str::<D>) {
            Some(Ok(d)) if id == Some(d.id()) => {
                let texte = Some(d.texte()).filter(|t| chaine(TEXTE) != Some(t.as_str()));
                return Self::Document {
                    id: d.id().to_string(),
                    cles: d.cles(),
                    texte,
                };
            }
            Some(Ok(_)) => "`id` différent de celui du document".to_string(),
            Some(Err(e)) => format!("`doc` illisible : {e}"),
            None => "propriété `doc` absente".to_string(),
        };
        let valeur = json.and_then(|j| serde_json::from_str::<serde_json::Value>(j).ok());
        Self::Illisible {
            id: id.map(str::to_string),
            cles: valeur.map(|v| D::GENRE.cles_tolerantes(&v)),
            raison,
        }
    }
}

fn lire<D: Document>(interne: &Interne) -> Result<Lu> {
    let (db, label, debut) = (&interne.db, D::GENRE.label(), Instant::now());
    let mut corpus = Corpus::default();
    let mut rapport = RapportOuverture::default();
    let (mut brouillons, mut textes) = (Vec::new(), Vec::new());
    for noeud in etiquettes::noeuds(db, label) {
        interne.recherche.continuer()?;
        let tenu = db.get_node(noeud).map(|n| Tenu::de::<D>(db, noeud, &n));
        let mut ecarter = |raison: String| {
            let quarantaine = &mut rapport.en_quarantaine;
            quarantaine.push(format!("nœud {label} {noeud:?} : {raison}"));
        };
        match tenu {
            None => ecarter("illisible".to_string()),
            Some(Tenu::Brouillon) => brouillons.push(noeud),
            Some(Tenu::Illisible { id, cles, raison }) => {
                ecarter(raison);
                corpus.quarantaine.push(Quarantaine { noeud, id, cles });
            }
            Some(Tenu::Document { id, cles, .. }) if corpus.docs.contains_key(&id) => {
                ecarter(format!("id {id} déjà pris"));
                let (id, cles) = (Some(id), Some(cles));
                corpus.quarantaine.push(Quarantaine { noeud, id, cles });
            }
            Some(Tenu::Document { id, cles, texte }) => {
                textes.extend(texte.map(|texte| (noeud, texte)));
                corpus.inscrire(id, Entree { noeud, cles });
            }
        }
    }
    if !(brouillons.is_empty() && textes.is_empty()) {
        let _ecrivain = interne
            .ecrivain
            .lock()
            .map_err(|_| anyhow!("verrou d'écriture obrain empoisonné"))?;
        ferme_ou_indetermine(interne)?;
        interne.disque.de_la_place(&interne.chemin)?;
        for noeud in brouillons {
            db.delete_node(noeud);
            rapport.brouillons_supprimes += 1;
        }
        for (noeud, texte) in textes {
            // hors-poser: a text that its document gives again, should the next stop lose it.
            db.set_node_property(noeud, TEXTE, Value::from(texte));
            rapport.recherches_reparees += 1;
        }
        db.flush_wal()
            .map_err(|e| anyhow!("documents de {label} réparés, non rendus durables : {e}"))?;
    }
    let indexation = verrou(&interne.recherche.indexation);
    interne.recherche.continuer()?;
    // Whatever the engine loaded from disk is not trusted (`search.rs`, "The text index").
    db.drop_text_index(label, TEXTE);
    db.create_text_index(label, TEXTE)
        .map_err(|e| anyhow!("index texte de {label} : {e}"))?;
    drop(indexation);
    let (documents, duree) = (corpus.docs.len(), debut.elapsed());
    tracing::info!(
        label,
        documents,
        ?duree,
        "obrain: what is searched was read"
    );
    if rapport != RapportOuverture::default() {
        tracing::warn!(
            label,
            ?rapport,
            "obrain: search documents repaired or left out"
        );
    }
    Ok(Lu {
        genre: D::GENRE,
        corpus: RwLock::new(corpus),
        rapport,
    })
}

/// At close: the engine would keep the text indexes on disk, and load them again at the next open, for nothing.
pub(in crate::obrain) fn oublier_les_index(db: &ObrainDB) {
    for genre in GENRES {
        db.drop_text_index(genre.label(), TEXTE);
    }
}

/// At open: a batch whose node is still there never reached its commit point. Its documents go with it.
pub(in crate::obrain) fn achever(db: &ObrainDB, rapport: &mut RapportOuverture) {
    let lots = etiquettes::noeuds(db, LABEL_LOT);
    if lots.is_empty() {
        return;
    }
    let ouverts: HashSet<String> = lots.iter().filter_map(|n| texte(db, *n, ID)).collect();
    for genre in GENRES {
        for noeud in etiquettes::noeuds(db, genre.label()) {
            if texte(db, noeud, LOT).is_some_and(|lot| ouverts.contains(&lot)) {
                db.delete_node(noeud);
                rapport.brouillons_supprimes += 1;
            }
        }
    }
    for lot in lots {
        db.delete_node(lot);
    }
}
