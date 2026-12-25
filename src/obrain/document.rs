//! The documents on obrain: a file that was read, the pieces of its text, what they are linked to. The
//! methods belong to `NoteStore` (`note.rs`), which delegates here. Reference: `src/neo4j/document.rs`.
//!
//! # Layout (the Neo4j one)
//!
//! - `(:Project)-[:HAS_DOCUMENT]->(:Document)`, `(:ChatSession)-[:HAS_DOCUMENT]->(:Document)`;
//! - `(:Document)-[:HAS_CHUNK]->(:DocumentChunk {id, text, start_byte, end_byte, page, ordinal})`;
//! - `LINKED_TO {last_verified}` between a document and an entity (`entites.rs`), drawn from either.
//!
//! The vector of a piece, its model and its date are one property ([`BLOC`]): see `vecteur.rs`.
//!
//! # Rules
//!
//! - **A document is whole or absent**: a draft until its last piece. Opening deletes a draft with its
//!   pieces, and finishes a deletion.
//! - **A piece is whole or absent**: its identifier is written last, and opening deletes one without it.
//!   A piece written again is a new node, that takes the place of the old one once it is whole.
//! - **The pieces stay in the engine**: the index knows which node each one is. The vectors of a document
//!   are read by the first search that looks at it, then kept.
//! - **A search compares every vector of its scope.**
//! - An entity that is not there is linked to nothing, without a word, as Neo4j's `MATCH`.
//!
//! # Differences with the Neo4j adapter
//!
//! - There, a search takes the nearest pieces of the whole base, then drops those of the other projects:
//!   it may find fewer than the project has.
//! - A document of a project or of a conversation that is not there is refused; Neo4j writes it where
//!   nothing lists it. So is a piece for a document that is not there, which Neo4j counts and does not
//!   write, and a piece of another document, to which Neo4j gives both.
//! - A document given again to another project leaves the first one; Neo4j lists it in both.
//! - `set_document_chunk_embeddings` counts the pieces that it found, not those that it was given.

use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;

use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use obrain_common::types::{NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::analytics::{achever_les_mises_a_jour, poser_par_marqueur, sans_marqueur};
use super::entites::{admettre, noeuds_de};
use super::note::ancres::LIEN;
use super::note::supprimer_arete;
use super::task::{detacher, ecritures, supprimer_a_l_ouverture};
use super::vecteur::{Embedding, VecteurStocke};
use super::vues::{aretes_de_type, texte, voisins};
use super::{etiquettes, trace, Ecriture, Etat, ObrainGraphStore, RapportOuverture};
use crate::neo4j::document::{format_from_str, Document, DocumentChunk, DocumentChunkHit};
use crate::neo4j::unsigned::unsigned;
use crate::notes::EntityType;

const LABEL: &str = "Document";
const MORCEAU: &str = "DocumentChunk";
const PORTE: &str = "HAS_DOCUMENT";
const CONTIENT: &str = "HAS_CHUNK";
const BROUILLON: &str = "_brouillon";
const SUPPRESSION: &str = "_suppression";
/// What makes a node a piece: written last, see the module header.
const ID: &str = "id";
const BLOC: &str = "_po_chunk_embedding_v1";

fn textes(liste: &[String]) -> Value {
    let liste: Vec<Value> = liste.iter().cloned().map(Value::from).collect();
    Value::List(liste.into())
}

/// All the properties of a document: `Null` for what it does not say.
fn proprietes(d: &Document) -> Vec<(&'static str, Value)> {
    let nombre = |n: u64| Value::from(i64::try_from(n).unwrap_or(i64::MAX));
    let facultatif = |texte: Option<String>| texte.map_or(Value::Null, Value::from);
    let id = |id: Option<Uuid>| facultatif(id.map(|id| id.to_string()));
    vec![
        (ID, Value::from(d.id.to_string())),
        ("filename", Value::from(d.filename.clone())),
        ("format", Value::from(d.format.as_str().to_string())),
        ("sha256", Value::from(d.sha256.clone())),
        ("size_bytes", nombre(d.size_bytes)),
        ("page_count", nombre(d.page_count as u64)),
        ("chunk_count", nombre(d.chunk_count as u64)),
        ("warnings", textes(&d.warnings)),
        ("created_at", Value::from(d.created_at.to_rfc3339())),
        ("extracted", Value::from(d.extracted)),
        ("project_id", id(d.project_id)),
        ("session_id", id(d.session_id)),
        ("mime_type", facultatif(d.mime_type.clone())),
    ]
}

fn decoder(db: &ObrainDB, noeud: NodeId) -> Result<Document> {
    let n = db
        .get_node(noeud)
        .ok_or_else(|| anyhow!("absent de la base"))?;
    let get = |cle: &str| {
        let valeur = n.get_property(cle);
        valeur.filter(|v| !matches!(v, Value::Null)).cloned()
    };
    sans_marqueur(&get, "document", |get| {
        let texte = |cle: &str| get(cle).and_then(|v| v.as_str().map(str::to_string));
        let nombre = |cle: &str| get(cle).and_then(|v| v.as_int64()).unwrap_or(0);
        let id = |cle: &str| texte(cle).map(|id| id.parse::<Uuid>()).transpose();
        let avertissements = get("warnings").and_then(|v| {
            let liste = v.as_list()?.iter();
            Some(
                liste
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect(),
            )
        });
        Ok(Document {
            id: id(ID)?.ok_or_else(|| anyhow!("sans `id`"))?,
            filename: texte("filename").unwrap_or_default(),
            format: format_from_str(&texte("format").unwrap_or_default()),
            sha256: texte("sha256").unwrap_or_default(),
            size_bytes: unsigned(nombre("size_bytes"), u64::MAX),
            page_count: unsigned(nombre("page_count"), usize::MAX),
            chunk_count: unsigned(nombre("chunk_count"), usize::MAX),
            warnings: avertissements.unwrap_or_default(),
            created_at: super::date_propriete(get, "created_at")?
                .ok_or_else(|| anyhow!("sans `created_at`"))?,
            project_id: id("project_id").context("`project_id` illisible")?,
            session_id: id("session_id").context("`session_id` illisible")?,
            // Those that were written before the others could be attached were all read.
            extracted: get("extracted").and_then(|v| v.as_bool()).unwrap_or(true),
            mime_type: texte("mime_type"),
        })
    })
}

fn lire_le_morceau(db: &ObrainDB, id: Uuid, noeud: NodeId) -> Result<DocumentChunk> {
    let n = db.get_node(noeud);
    let n = n.ok_or_else(|| anyhow!("morceau {id} indexé mais absent de la base"))?;
    let nombre = |cle: &str| n.get_property(cle).and_then(Value::as_int64);
    let position = |cle: &str| unsigned(nombre(cle).unwrap_or(0), usize::MAX);
    let lire = |cle: &str| n.get_property(cle).cloned();
    Ok(DocumentChunk {
        id,
        text: lire("text")
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_default(),
        start_byte: position("start_byte"),
        end_byte: position("end_byte"),
        page: nombre("page").filter(|p| *p > 0).map(|p| p as usize),
        ordinal: position("ordinal"),
        embedding: match VecteurStocke::lire(BLOC, lire).0 {
            VecteurStocke::Present(vecteur) => Some(vecteur.valeurs.to_vec()),
            VecteurStocke::Absent | VecteurStocke::Illisible(_) => None,
        },
    })
}

/// A document, its node, and which node each of its pieces is.
struct Fiche {
    document: Document,
    noeud: NodeId,
    morceaux: HashMap<Uuid, NodeId>,
    vecteurs: OnceLock<Vec<(Uuid, NodeId, Embedding)>>,
}

impl Fiche {
    /// The vectors of its pieces, read once.
    fn vecteurs(&self, db: &ObrainDB) -> Result<&[(Uuid, NodeId, Embedding)]> {
        if let Some(lus) = self.vecteurs.get() {
            return Ok(lus);
        }
        let mut lus = Vec::new();
        for (id, noeud) in &self.morceaux {
            let vecteur = VecteurStocke::du_noeud(db, *noeud, BLOC).0;
            let porteur = || format!("le morceau {id} de {}", self.document.filename);
            let vecteur = vecteur.lu(porteur)?.cloned();
            lus.extend(vecteur.map(|v| (*id, *noeud, v)));
        }
        Ok(self.vecteurs.get_or_init(|| lus))
    }
}

/// The documents of the base, rebuilt at open.
#[derive(Default)]
pub(super) struct IndexDocuments {
    par_id: HashMap<Uuid, Fiche>,
    par_projet: HashMap<Uuid, BTreeSet<Uuid>>,
    par_empreinte: HashMap<String, BTreeSet<Uuid>>,
    /// `piece → document`
    par_morceau: HashMap<Uuid, Uuid>,
    /// Those that opening could not read: what is known of each, its identifier and its project.
    ecartes: Vec<(Option<String>, Option<String>)>,
}

impl IndexDocuments {
    pub(super) fn noeud_de(&self, id: Uuid) -> Option<NodeId> {
        Some(self.par_id.get(&id)?.noeud)
    }

    /// The document that a node is.
    fn du_noeud(&self, db: &ObrainDB, noeud: NodeId) -> Option<&Fiche> {
        let id = texte(db, noeud, ID)?.parse().ok()?;
        self.par_id.get(&id).filter(|f| f.noeud == noeud)
    }

    fn inscrire(&mut self, fiche: Fiche) {
        let (id, document) = (fiche.document.id, &fiche.document);
        self.oublier(id);
        if let Some(projet) = document.project_id {
            self.par_projet.entry(projet).or_default().insert(id);
        }
        let memes = self.par_empreinte.entry(document.sha256.clone());
        memes.or_default().insert(id);
        self.par_morceau
            .extend(fiche.morceaux.keys().map(|morceau| (*morceau, id)));
        self.par_id.insert(id, fiche);
    }

    fn oublier(&mut self, id: Uuid) {
        let Some(fiche) = self.par_id.remove(&id) else {
            return;
        };
        let projet = fiche.document.project_id;
        let siens = projet.and_then(|projet| self.par_projet.get_mut(&projet));
        let memes = self.par_empreinte.get_mut(&fiche.document.sha256);
        for ids in siens.into_iter().chain(memes) {
            ids.remove(&id);
        }
        for morceau in fiche.morceaux.keys() {
            self.par_morceau.remove(morceau);
        }
    }

    /// The documents of a project, or all of them. Refuses, by name, when one that opening could not read
    /// may be among them.
    fn portee(&self, projet: Option<Uuid>) -> Result<Vec<&Fiche>> {
        let voulu = projet.map(|p| p.to_string());
        let manque = self
            .ecartes
            .iter()
            .find(|(_, le_sien)| voulu.is_none() || le_sien.is_none() || *le_sien == voulu);
        if let Some((id, _)) = manque {
            bail!(
                "le document {} est en quarantaine (nœud illisible à l'ouverture) : la réponse serait \
                 partielle, elle est refusée",
                id.as_deref().unwrap_or("sans identifiant")
            );
        }
        Ok(match projet {
            Some(projet) => {
                let siens = self.par_projet.get(&projet).into_iter().flatten();
                siens.filter_map(|id| self.par_id.get(id)).collect()
            }
            None => self.par_id.values().collect(),
        })
    }

    fn est_ecarte(&self, id: Uuid) -> bool {
        let id = id.to_string();
        self.ecartes
            .iter()
            .any(|(lui, _)| lui.as_ref() == Some(&id))
    }

    /// Rebuilds the index: see the module header for what a stop left.
    pub(super) fn reconstruire(db: &ObrainDB, rapport: &mut RapportOuverture) -> Self {
        rapport.mises_a_jour_achevees += achever_les_mises_a_jour(db, LABEL);
        let store = db.store();
        let (mut fiches, mut index) = (HashMap::new(), Self::default());
        let mut connus = HashSet::new();
        for noeud in etiquettes::noeuds(db, LABEL) {
            let n = db.get_node(noeud);
            let porte = |cle| n.as_ref().is_some_and(|n| n.get_property(cle).is_some());
            let vide = n.as_ref().is_some_and(|n| n.properties.is_empty());
            if porte(SUPPRESSION) || porte(BROUILLON) || (vide && store.out_degree(noeud) == 0) {
                for (morceau, _) in voisins(db, noeud, Direction::Outgoing, CONTIENT) {
                    supprimer_a_l_ouverture(db, morceau);
                }
                supprimer_a_l_ouverture(db, noeud);
                match porte(SUPPRESSION) {
                    true => rapport.suppressions_achevees += 1,
                    false => rapport.brouillons_supprimes += 1,
                }
                continue;
            }
            trace::achever(db, noeud, rapport);
            let lu = decoder(db, noeud).and_then(|d| match connus.insert(d.id) {
                true => Ok(d),
                false => bail!("id {} déjà pris", d.id),
            });
            match lu {
                Ok(document) => {
                    let fiche = Fiche {
                        document,
                        noeud,
                        morceaux: HashMap::new(),
                        vecteurs: OnceLock::new(),
                    };
                    fiches.insert(noeud, fiche);
                }
                Err(e) => {
                    let dit = |cle| texte(db, noeud, cle);
                    index.ecartes.push((dit(ID), dit("project_id")));
                    let ecarte = format!("nœud Document {noeud:?} : {e}");
                    rapport.en_quarantaine.push(ecarte);
                }
            }
        }
        for noeud in etiquettes::noeuds(db, MORCEAU) {
            let Some(id) = texte(db, noeud, ID) else {
                supprimer_a_l_ouverture(db, noeud);
                rapport.brouillons_supprimes += 1;
                continue;
            };
            let portes = aretes_de_type(db, noeud, Direction::Incoming, CONTIENT);
            let mut documents = portes.iter().map(|(document, _)| document);
            let document = documents.find(|document| fiches.contains_key(document));
            let fiche = document.and_then(|document| fiches.get_mut(document));
            // One of no document that opening could read has nobody to be read by.
            let (Some(fiche), Ok(id)) = (fiche, id.parse()) else {
                continue;
            };
            if let Some(autre) = fiche.morceaux.insert(id, noeud) {
                // It was being written again: the last of the two is whole.
                let (ancien, nouveau) = (autre.min(noeud), autre.max(noeud));
                fiche.morceaux.insert(id, nouveau);
                supprimer_a_l_ouverture(db, ancien);
                rapport.mises_a_jour_achevees += 1;
            }
        }
        for fiche in fiches.into_values() {
            index.inscrire(fiche);
        }
        index
    }
}

/// A piece to write, and its vector when it has one.
type AEcrire = (DocumentChunk, Option<Embedding>);

fn preparer(morceaux: &[DocumentChunk]) -> Result<Vec<AEcrire>> {
    let preparer = |m: &DocumentChunk| {
        let vecteur = m.embedding.as_deref().map(|v| Embedding::nouveau(v.into()));
        let vecteur = vecteur.transpose();
        Ok((
            m.clone(),
            vecteur.with_context(|| format!("morceau {}", m.id))?,
        ))
    };
    morceaux.iter().map(preparer).collect()
}

/// Its identifier goes first: opening finishes what a stop would leave of it.
fn supprimer_le_morceau(w: &mut Ecriture<'_>, morceau: NodeId) -> Result<()> {
    w.etape()?;
    w.db.remove_node_property(morceau, ID);
    detacher(w, morceau)
}

/// Writes these pieces of a document, each in the place of the one of its identifier.
fn ecrire_les_morceaux(
    w: &mut Ecriture<'_>,
    document: NodeId,
    morceaux: Vec<AEcrire>,
    tenus: &mut HashMap<Uuid, NodeId>,
) -> Result<()> {
    for (m, vecteur) in morceaux {
        let ancien = tenus.get(&m.id).copied();
        let le_sien = ancien.map(|n| VecteurStocke::du_noeud(w.db, n, BLOC));
        let bloc = match (vecteur, le_sien) {
            (Some(vecteur), _) => Some(vecteur.bloc(String::new())),
            // It keeps the one that it had, as Neo4j's `SET` leaves it.
            (None, Some((VecteurStocke::Present(vecteur), modele))) => {
                Some(vecteur.bloc(modele.map(|m| m.to_string()).unwrap_or_default()))
            }
            _ => None,
        };
        w.etape()?;
        let noeud = etiquettes::nouveau(w, MORCEAU);
        w.etape()?;
        w.db.create_edge(document, noeud, CONTIENT);
        let nombre = |n: usize| Value::from(n as i64);
        let siennes = [
            ("text", Some(Value::from(m.text))),
            ("start_byte", Some(nombre(m.start_byte))),
            ("end_byte", Some(nombre(m.end_byte))),
            ("page", m.page.map(nombre)),
            ("ordinal", Some(nombre(m.ordinal))),
            (BLOC, bloc),
            (ID, Some(Value::from(m.id.to_string()))),
        ];
        for (cle, valeur) in siennes {
            if let Some(valeur) = valeur {
                w.etape()?;
                w.poser(noeud, cle, valeur);
            }
        }
        if let Some(ancien) = ancien {
            supprimer_le_morceau(w, ancien)?;
        }
        tenus.insert(m.id, noeud);
    }
    Ok(())
}

impl ObrainGraphStore {
    pub(super) async fn creer_le_document(
        &self,
        document: &Document,
        morceaux: &[DocumentChunk],
    ) -> Result<()> {
        let (d, morceaux) = (document.clone(), preparer(morceaux)?);
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let (tenu, mut siens, porteurs) = {
                let etat = w.index()?;
                if etat.documents.est_ecarte(d.id) {
                    bail!("le document {} est en quarantaine : rien n'est écrit", d.id);
                }
                refuser_ceux_d_un_autre(&etat.documents, d.id, &morceaux)?;
                let projet = d.project_id.map(|id| (id, etat.projets.noeud_de(id)));
                let session = d.session_id.map(|id| (id, etat.chat.noeud_de_session(id)));
                let mut porteurs = Vec::new();
                for (genre, porteur) in [("le projet", projet), ("la conversation", session)] {
                    let Some((id, noeud)) = porteur else {
                        continue;
                    };
                    porteurs.push(noeud.ok_or_else(|| {
                        anyhow!(
                            "{genre} {id} n'existe pas : le document {} n'y serait jamais listé, il \
                             n'est pas écrit",
                            d.filename
                        )
                    })?);
                }
                let fiche = etat.documents.par_id.get(&d.id);
                let morceaux = fiche.map(|f| f.morceaux.clone()).unwrap_or_default();
                (fiche.map(|f| f.noeud), morceaux, porteurs)
            };
            w.verifier_vivants(&porteurs, "document")?;
            let noeud = ecritures(w, |w| {
                let noeud = match tenu {
                    // Asked again: it converges.
                    Some(noeud) => {
                        poser_par_marqueur(w, noeud, proprietes(&d))?;
                        noeud
                    }
                    None => {
                        w.etape()?;
                        let noeud = etiquettes::nouveau(w, LABEL);
                        w.etape()?;
                        w.poser(noeud, BROUILLON, Value::from(true));
                        let dites = proprietes(&d).into_iter();
                        for (cle, valeur) in dites.filter(|(_, v)| *v != Value::Null) {
                            w.etape()?;
                            w.poser(noeud, cle, valeur);
                        }
                        noeud
                    }
                };
                let tenus = aretes_de_type(w.db, noeud, Direction::Incoming, PORTE);
                for (tenu, arete) in &tenus {
                    if !porteurs.contains(tenu) {
                        w.etape()?;
                        supprimer_arete(w, *arete, "create_document")?;
                    }
                }
                for porteur in porteurs {
                    if tenus.iter().all(|(tenu, _)| *tenu != porteur) {
                        w.etape()?;
                        w.db.create_edge(porteur, noeud, PORTE);
                    }
                }
                ecrire_les_morceaux(w, noeud, morceaux, &mut siens)?;
                if tenu.is_none() {
                    w.etape()?;
                    w.db.remove_node_property(noeud, BROUILLON);
                }
                Ok(noeud)
            })?;
            w.rendre_durable()?;
            let fiche = Fiche {
                document: d,
                noeud,
                morceaux: siens,
                vecteurs: OnceLock::new(),
            };
            w.index_mut()?.documents.inscrire(fiche);
            Ok(())
        })
        .await
    }

    pub(super) async fn ecrire_les_morceaux_du_document(
        &self,
        document: Uuid,
        morceaux: &[DocumentChunk],
    ) -> Result<usize> {
        let morceaux = preparer(morceaux)?;
        if morceaux.is_empty() {
            return Ok(0);
        }
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let (noeud, mut siens) = {
                let etat = w.index()?;
                refuser_ceux_d_un_autre(&etat.documents, document, &morceaux)?;
                let fiche = etat.documents.par_id.get(&document);
                let fiche = fiche.ok_or_else(|| anyhow!("document {document} introuvable"))?;
                (fiche.noeud, fiche.morceaux.clone())
            };
            w.verifier_vivants(&[noeud], "morceaux d'un document")?;
            let ecrits = morceaux.len();
            ecritures(w, |w| ecrire_les_morceaux(w, noeud, morceaux, &mut siens))?;
            w.rendre_durable()?;
            let mut etat = w.index_mut()?;
            if let Some(fiche) = etat.documents.par_id.get(&document) {
                let document = fiche.document.clone();
                etat.documents.inscrire(Fiche {
                    document,
                    noeud,
                    morceaux: siens,
                    vecteurs: OnceLock::new(),
                });
            }
            Ok(ecrits)
        })
        .await
    }

    /// Gives their vectors to these pieces. One that is not there is passed over.
    pub(super) async fn ecrire_les_vecteurs_des_morceaux(
        &self,
        vecteurs: &[(Uuid, Vec<f32>)],
        modele: &str,
    ) -> Result<usize> {
        let preparer = |(id, v): &(Uuid, Vec<f32>)| {
            let vecteur = Embedding::nouveau(v.as_slice().into());
            Ok((*id, vecteur.with_context(|| format!("morceau {id}"))?))
        };
        let vecteurs = vecteurs.iter().map(preparer).collect::<Result<Vec<_>>>()?;
        let modele = modele.to_string();
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let a_poser: Vec<(Uuid, NodeId, Value)> = {
                let etat = w.index()?;
                let trouver = |(id, vecteur): &(Uuid, Embedding)| {
                    let document = etat.documents.par_morceau.get(id)?;
                    let noeud = etat.documents.par_id.get(document)?.morceaux.get(id)?;
                    Some((*document, *noeud, vecteur.bloc(modele.clone())))
                };
                vecteurs.iter().filter_map(trouver).collect()
            };
            let noeuds: Vec<NodeId> = a_poser.iter().map(|(_, noeud, _)| *noeud).collect();
            w.verifier_vivants(&noeuds, "vecteurs d'un document")?;
            let documents: HashSet<Uuid> = a_poser.iter().map(|(d, ..)| *d).collect();
            ecritures(w, |w| {
                for (_, noeud, bloc) in a_poser {
                    w.etape()?;
                    w.poser(noeud, BLOC, bloc);
                }
                Ok(())
            })?;
            w.rendre_durable()?;
            let mut etat = w.index_mut()?;
            for document in documents {
                if let Some(fiche) = etat.documents.par_id.get_mut(&document) {
                    fiche.vecteurs = OnceLock::new();
                }
            }
            Ok(noeuds.len())
        })
        .await
    }

    pub(super) fn document(&self, id: Uuid) -> Result<Option<Document>> {
        self.lire(|_, etat| {
            if etat.documents.est_ecarte(id) {
                bail!("le document {id} est en quarantaine (nœud illisible à l'ouverture)");
            }
            let fiche = etat.documents.par_id.get(&id);
            Ok(fiche.map(|fiche| fiche.document.clone()))
        })
    }

    /// The first document of these bytes, in a project when one is given.
    pub(super) fn document_de_l_empreinte(
        &self,
        sha256: &str,
        projet: Option<Uuid>,
    ) -> Result<Option<Document>> {
        self.lire(|_, etat| {
            etat.documents.portee(projet)?;
            let memes = etat.documents.par_empreinte.get(sha256);
            let memes = memes.into_iter().flatten();
            let memes = memes.filter_map(|id| Some(&etat.documents.par_id.get(id)?.document));
            let memes = memes.filter(|d| projet.is_none() || d.project_id == projet);
            Ok(memes.min_by_key(|d| (d.created_at, d.id)).cloned())
        })
    }

    pub(super) fn documents_du_projet(&self, projet: Uuid) -> Result<Vec<Document>> {
        self.lire(|_, etat| Ok(derniers_d_abord(etat.documents.portee(Some(projet))?)))
    }

    /// The pieces of a document, in their order.
    pub(super) async fn morceaux_du_document(&self, id: Uuid) -> Result<Vec<DocumentChunk>> {
        self.lire_le_graphe_indexe(move |db, etat| {
            let fiche = etat.documents.par_id.get(&id);
            let morceaux = fiche.into_iter().flat_map(|f| &f.morceaux);
            let lus = morceaux.map(|(id, noeud)| lire_le_morceau(db, *id, *noeud));
            let mut lus = lus.collect::<Result<Vec<_>>>()?;
            lus.sort_by_key(|m| (m.ordinal, m.id));
            Ok(lus)
        })
        .await
    }

    /// The pieces nearest to this vector, the nearest first, then the greatest identifier.
    pub(super) async fn morceaux_proches(
        &self,
        vecteur: &[f32],
        limite: usize,
        projet: Option<Uuid>,
        au_moins: Option<f64>,
    ) -> Result<Vec<DocumentChunkHit>> {
        let requete = Embedding::nouveau(vecteur.into())?;
        self.lire_le_graphe_indexe(move |db, etat| {
            let mut proches: Vec<(f64, Uuid, NodeId, &Document)> = Vec::new();
            for fiche in etat.documents.portee(projet)? {
                for (id, noeud, vecteur) in fiche.vecteurs(db)? {
                    let score = vecteur.score(&requete);
                    let assez = score.filter(|s| au_moins.is_none_or(|m| *s >= m));
                    proches.extend(assez.map(|s| (s, *id, *noeud, &fiche.document)));
                }
            }
            proches.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
            proches.truncate(limite);
            let montrer = |(score, id, noeud, document): (f64, Uuid, NodeId, &Document)| {
                Ok(DocumentChunkHit {
                    document_id: document.id,
                    filename: document.filename.clone(),
                    chunk: lire_le_morceau(db, id, noeud)?,
                    score,
                })
            };
            proches.into_iter().map(montrer).collect()
        })
        .await
    }

    /// Deletes a document with its pieces. Whether there was one.
    pub(super) async fn supprimer_le_document(&self, id: Uuid) -> Result<bool> {
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let (noeud, morceaux) = {
                let etat = w.index()?;
                if etat.documents.est_ecarte(id) {
                    bail!("le document {id} est en quarantaine : rien n'est supprimé");
                }
                let Some(fiche) = etat.documents.par_id.get(&id) else {
                    return Ok(false);
                };
                let morceaux: Vec<NodeId> = fiche.morceaux.values().copied().collect();
                (fiche.noeud, morceaux)
            };
            let tous = [&[noeud], &*morceaux].concat();
            w.verifier_vivants(&tous, "suppression d'un document")?;
            ecritures(w, |w| {
                w.etape()?;
                w.poser(noeud, SUPPRESSION, Value::from(true));
                for morceau in morceaux {
                    supprimer_le_morceau(w, morceau)?;
                }
                detacher(w, noeud)
            })?;
            w.rendre_durable()?;
            w.index_mut()?.documents.oublier(id);
            Ok(true)
        })
        .await
    }

    // ------------------------------------------------------------------------
    // What a document is linked to
    // ------------------------------------------------------------------------

    pub(super) async fn lier_le_document(
        &self,
        document: Uuid,
        genre: &EntityType,
        id: &str,
    ) -> Result<bool> {
        admettre("NoteStore::link_document_to_entity", genre, id)?;
        let (genre, id) = (genre.clone(), id.to_string());
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let Some((noeud, cibles)) = document_et_cibles(w, document, &genre, &id)? else {
                return Ok(false);
            };
            let maintenant = Utc::now().to_rfc3339();
            let trouve = !cibles.is_empty();
            for cible in cibles {
                let tenus = aretes_de_type(w.db, noeud, Direction::Outgoing, LIEN);
                let tenu = tenus.into_iter().find(|(n, _)| *n == cible);
                let date = vec![("last_verified", Value::from(maintenant.clone()))];
                trace::tracer(w, noeud, cible, LIEN, tenu.map(|(_, arete)| arete), date)?;
            }
            Ok(trouve)
        })
        .await
    }

    /// Takes out the link between a document and an entity, whichever of them it was drawn from.
    pub(super) async fn delier_le_document(
        &self,
        document: Uuid,
        genre: &EntityType,
        id: &str,
    ) -> Result<()> {
        const M: &str = "NoteStore::unlink_document_from_entity";
        admettre(M, genre, id)?;
        // The links of a note are in the index of the notes.
        if let (EntityType::Note, Ok(note)) = (genre, id.parse()) {
            let document = document.to_string();
            self.delier_la_note(note, &EntityType::Document, &document)
                .await?;
        }
        let (genre, id) = (genre.clone(), id.to_string());
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let Some((noeud, cibles)) = document_et_cibles(w, document, &genre, &id)? else {
                return Ok(());
            };
            let liens = aretes_de_type(w.db, noeud, Direction::Both, LIEN).into_iter();
            for (_, arete) in liens.filter(|(n, _)| cibles.contains(n)) {
                w.etape()?;
                supprimer_arete(w, arete, M)?;
            }
            Ok(())
        })
        .await
    }

    /// The documents linked to an entity, whichever of them the link was drawn from.
    pub(super) async fn documents_de_l_entite(
        &self,
        genre: &EntityType,
        id: &str,
    ) -> Result<Vec<Document>> {
        admettre("NoteStore::get_documents_for_entity", genre, id)?;
        let (genre, id) = (genre.clone(), id.to_string());
        self.lire_le_graphe_indexe(move |db, etat| {
            let mut documents: HashMap<Uuid, &Fiche> = HashMap::new();
            for (entite, _) in noeuds_de(db, etat, &genre, &id, &[])? {
                for (autre, _) in voisins(db, entite, Direction::Both, LIEN) {
                    match etat.documents.du_noeud(db, autre) {
                        Some(fiche) => {
                            documents.insert(fiche.document.id, fiche);
                        }
                        None if super::entites::etiquette(db, autre).as_deref() == Some(LABEL) => {
                            bail!(
                                "un document lié à {genre} {id} n'a pas pu être lu à l'ouverture \
                                 (quarantaine) : la liste serait partielle, elle est refusée"
                            )
                        }
                        None => {}
                    }
                }
            }
            Ok(derniers_d_abord(documents.into_values().collect()))
        })
        .await
    }
}

fn derniers_d_abord(fiches: Vec<&Fiche>) -> Vec<Document> {
    let mut documents: Vec<Document> = fiches.into_iter().map(|f| f.document.clone()).collect();
    documents.sort_by_key(|d| Reverse((d.created_at, d.id)));
    documents
}

/// A document, and the nodes that an identifier names for its project; `None` when it is not there.
fn document_et_cibles(
    w: &Ecriture<'_>,
    document: Uuid,
    genre: &EntityType,
    id: &str,
) -> Result<Option<(NodeId, Vec<NodeId>)>> {
    let etat: &Etat = &*w.index()?;
    if etat.documents.est_ecarte(document) {
        bail!("le document {document} est en quarantaine : ses liens ne sont pas écrits");
    }
    let Some(fiche) = etat.documents.par_id.get(&document) else {
        return Ok(None);
    };
    let projet = fiche.document.project_id;
    let cibles = noeuds_de(w.db, etat, genre, id, projet.as_slice())?;
    let cibles = cibles.into_iter().map(|(noeud, _)| noeud).collect();
    Ok(Some((fiche.noeud, cibles)))
}

/// Refuses a piece that another document has.
fn refuser_ceux_d_un_autre(
    documents: &IndexDocuments,
    document: Uuid,
    morceaux: &[AEcrire],
) -> Result<()> {
    for (morceau, _) in morceaux {
        let autre = documents.par_morceau.get(&morceau.id);
        if let Some(autre) = autre.filter(|autre| **autre != document) {
            bail!(
                "le morceau {} est du document {autre} : il n'est pas écrit dans {document}",
                morceau.id
            );
        }
    }
    Ok(())
}
