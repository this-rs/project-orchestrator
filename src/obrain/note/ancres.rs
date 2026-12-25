//! What links a note to the rest, on obrain, read from the note and from what it is linked to.
//!
//! The methods belong to `NoteStore` (`note.rs`), which delegates here. Reference:
//! `src/neo4j/note.rs`. What a note can be linked to, and how it is named: `entites.rs`. The notes that
//! reach an entity through the graph: `parcours.rs`. The links that a propagation draws:
//! `propagation.rs`.
//!
//! # Layout (the Neo4j one)
//!
//! `(:Note)-[:LINKED_TO {signature_hash, body_hash, last_verified}]->(entity)`.
//!
//! # Rules
//!
//! - **One link per pair.** Linking again keeps the edge, and gives it the hashes and the date of
//!   the last call (Neo4j's `MERGE`, then `SET`). A link is written whole ([`trace::tracer`]).
//! - **An absent end links nothing**, without a word, as Neo4j's `MATCH`. One that opening could
//!   not read refuses, by name.
//! - **Nothing partial.** A note linked to what this backend does not serve refuses to list its
//!   links; an entity linked by a note that could not be read refuses to list its notes (Neo4j
//!   fails that read as well).
//! - **A link goes with either of its ends.** The domain that deletes an entity takes its edges
//!   along and tells nothing to this index: a link is served as long as the entity it names is the
//!   very node it reaches ([`Lien::nom`]). The same id created again is another node.
//!
//! # Differences with the Neo4j adapter
//!
//! - A base written elsewhere may hold two edges from a note to one entity: Neo4j's `MERGE` never
//!   writes it, and its reads answer twice. Refused by name wherever it would show.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use anyhow::{bail, Result};
use chrono::{DateTime, Utc};
use obrain_common::types::{EdgeId, NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::parcours::merite;
use super::{poser_proprietes_de_note, refus, supprimer_arete, EntreeNote, IndexNotes};
use crate::meilisearch::indexes::NoteDocument;
use crate::notes::{EntityType, Note, NoteAnchor, NoteStatus, PropagatedNote, RelationHop};
use crate::obrain::entites::{
    admettre, entite_du_noeud, est_du_code, etiquette, identifiant_lu, noeud_de, noeud_servi,
    noeuds_de, portee,
};
use crate::obrain::vues::{aretes_de_type, texte};
use crate::obrain::{
    synapse, trace, workspace, Ecriture, Etat, ObrainGraphStore, RapportOuverture,
};

pub(in crate::obrain) const LIEN: &str = "LINKED_TO";
/// What a [`LIEN`] starts from: a note, or a document (`document.rs`).
pub(in crate::obrain) const ETIQUETTES: &[&str] = &["Note", "Document"];

// ============================================================================
// The links
// ============================================================================

/// An edge `LINKED_TO`, as the index holds it.
#[derive(Clone)]
pub(super) struct Lien {
    entite: EntityType,
    /// None for what the code graph holds: its node says it.
    identifiant: Option<String>,
    pub(super) cible: NodeId,
    arete: EdgeId,
    signature_hash: Option<String>,
    body_hash: Option<String>,
    last_verified: DateTime<Utc>,
    /// Drawn by a propagation, not by someone.
    propage: bool,
}

impl Lien {
    /// A link that a propagation drew.
    pub(super) fn propage(
        entite: EntityType,
        identifiant: Option<String>,
        cible: NodeId,
        arete: EdgeId,
        last_verified: DateTime<Utc>,
    ) -> Self {
        Self {
            entite,
            identifiant,
            cible,
            arete,
            signature_hash: None,
            body_hash: None,
            last_verified,
            propage: true,
        }
    }

    /// The identifier that the entity has now; `None` when it is gone.
    fn nom(&self, db: &ObrainDB, etat: &Etat) -> Option<String> {
        let Some(id) = &self.identifiant else {
            return identifiant_lu(db, self.cible, &self.entite);
        };
        (noeud_servi(etat, &self.entite, id) == Some(self.cible)).then(|| id.clone())
    }

    fn ancre(&self, db: &ObrainDB, etat: &Etat) -> Option<NoteAnchor> {
        Some(NoteAnchor {
            entity_type: self.entite.clone(),
            entity_id: self.nom(db, etat)?,
            signature_hash: self.signature_hash.clone(),
            body_hash: self.body_hash.clone(),
            last_verified: self.last_verified,
            is_valid: true,
        })
    }
}

/// What an identifier names: each node with its whole name.
type Cibles = Vec<(NodeId, String)>;

/// The place of a note among those linked to an entity: the one that is worth the most first, then the
/// greatest identifier.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Rang(Reverse<u64>, Reverse<Uuid>);

impl Rang {
    pub(super) fn de(e: &EntreeNote) -> Self {
        // The bits of two positive numbers are in their order.
        Self(Reverse(merite(e).max(0.0).to_bits()), Reverse(e.note.id))
    }

    pub(super) fn note(self) -> Uuid {
        self.1 .0
    }
}

impl EntreeNote {
    /// Whether someone linked it to this node.
    pub(super) fn est_liee_par_quelqu_un(&self, noeud: NodeId) -> bool {
        self.liens.iter().any(|l| l.cible == noeud && !l.propage)
    }

    /// The entities of this kind that it is linked to.
    pub(super) fn liees_a(&self, db: &ObrainDB, etat: &Etat, genre: &EntityType) -> Vec<String> {
        let liens = self.liens.iter().filter(|l| l.entite == *genre);
        liens.filter_map(|l| l.nom(db, etat)).collect()
    }

    /// The files it is linked to.
    pub(super) fn fichiers<'a>(&'a self, db: &'a ObrainDB) -> impl Iterator<Item = NodeId> + 'a {
        let liens = self.liens.iter().filter(|l| l.entite == EntityType::File);
        let tenu = |n: &NodeId| identifiant_lu(db, *n, &EntityType::File).is_some();
        liens.map(|l| l.cible).filter(tenu)
    }
}

/// An edge met while the notes were read, to be resolved once every domain is.
pub(super) struct Arete {
    pub(super) note: Uuid,
    pub(super) cible: NodeId,
    pub(super) arete: EdgeId,
}

/// The links of a note, read at open.
#[derive(Default)]
struct LiensLus {
    liens: Vec<Lien>,
    non_resolus: usize,
    doublons: BTreeMap<NodeId, usize>,
}

/// At open, after every domain a note can be linked to: resolves the edges met in
/// [`IndexNotes::reconstruire`].
pub(in crate::obrain) fn resoudre(db: &ObrainDB, etat: &mut Etat, rapport: &mut RapportOuverture) {
    let aretes = std::mem::take(&mut etat.notes.aretes);
    let mut lus: HashMap<Uuid, LiensLus> = HashMap::new();
    for Arete { note, cible, arete } in aretes {
        let Some(e) = db.get_edge(arete) else {
            continue;
        };
        let siens = lus.entry(note).or_default();
        let Some((entite, identifiant)) = entite_du_noeud(db, etat, cible) else {
            let etiquette = etiquette(db, cible).unwrap_or_default();
            let genre = etiquette.parse::<EntityType>();
            if !genre.is_ok_and(|genre| portee(&genre)) {
                rapport.en_quarantaine.push(format!(
                    "lien de la note {note} vers un nœud `{etiquette}` : domaine non porté, ignoré"
                ));
            }
            siens.non_resolus += 1;
            etat.notes.cibles_non_servies.insert(cible);
            continue;
        };
        if siens.liens.iter().any(|l| l.cible == cible) {
            siens.non_resolus += 1;
            *siens.doublons.entry(cible).or_insert(0) += 1;
            continue;
        }
        let texte = |cle: &str| {
            let v = e.get_property(cle).and_then(Value::as_str);
            v.filter(|s| !s.is_empty()).map(str::to_string)
        };
        siens.liens.push(Lien {
            identifiant: (!est_du_code(&entite)).then_some(identifiant),
            entite,
            cible,
            arete,
            signature_hash: texte("signature_hash"),
            body_hash: texte("body_hash"),
            last_verified: texte("last_verified")
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(Utc::now),
            propage: e.get_property("propagated").and_then(Value::as_bool) == Some(true),
        });
    }
    for (note, siens) in lus {
        if let Some(mut e) = etat.notes.desinscrire(note) {
            e.liens = siens.liens;
            e.non_resolus = siens.non_resolus;
            e.doublons = siens.doublons;
            etat.notes.inscrire(e);
        }
    }
}

impl IndexNotes {
    /// The notes linked to a node, in their [`Rang`]. `Err` when one of them, or what the node is, could
    /// not be read at open.
    pub(super) fn liees(&self, noeud: NodeId) -> Result<impl Iterator<Item = &EntreeNote>> {
        if self.cibles_non_servies.contains(&noeud) {
            bail!(
                "des notes sont liées à {noeud:?}, qu'aucun domaine ne sert (quarantaine, ou domaine \
                 non porté) : la liste des notes serait partielle, elle est refusée"
            );
        }
        if self.cibles_illisibles.contains(&noeud) {
            bail!(
                "une note liée à {noeud:?} n'a pas pu être lue à l'ouverture (quarantaine) : la \
                 liste des notes serait partielle, elle est refusée"
            );
        }
        let rangs = self.par_cible.get(&noeud).into_iter().flatten();
        Ok(rangs.filter_map(move |rang| self.par_id.get(&rang.note())))
    }

    /// The notes linked to a node, among those that opening could read: for what is counted, not listed.
    pub(in crate::obrain) fn lisibles(&self, noeud: NodeId) -> impl Iterator<Item = &Note> {
        let rangs = self.par_cible.get(&noeud).into_iter().flatten();
        rangs.filter_map(|rang| Some(&self.par_id.get(&rang.note())?.note))
    }

    /// The note that a node is, when opening could read it.
    pub(in crate::obrain) fn du_noeud(&self, db: &ObrainDB, noeud: NodeId) -> Option<Uuid> {
        let id = texte(db, noeud, "id")?.parse().ok()?;
        (self.noeud_de(id) == Some(noeud)).then_some(id)
    }

    /// The files that a note is linked to.
    pub(in crate::obrain) fn fichiers_de(&self, db: &ObrainDB, note: Uuid) -> Vec<String> {
        let fichiers = self
            .par_id
            .get(&note)
            .into_iter()
            .flat_map(|e| e.fichiers(db));
        fichiers.filter_map(|n| texte(db, n, "path")).collect()
    }

    /// Each note linked to the code, with the files that it is linked to, itself or by what they hold.
    pub(in crate::obrain) fn du_code<'a>(
        &'a self,
        db: &'a ObrainDB,
    ) -> impl Iterator<Item = (Uuid, Vec<String>)> + 'a {
        let fichier = |l: &Lien| match l.entite {
            EntityType::File => texte(db, l.cible, "path"),
            _ => texte(db, l.cible, "file_path"),
        };
        let du_code = move |e: &EntreeNote| {
            let liens = e.liens.iter().filter(|l| est_du_code(&l.entite));
            (
                e.note.id,
                liens.filter_map(fichier).collect::<Vec<String>>(),
            )
        };
        let notes = self.par_id.values().map(du_code);
        notes.filter(|(_, fichiers)| !fichiers.is_empty())
    }

    /// [`Self::liees`], each of them by one edge: a note that the base links twice is a row that
    /// Neo4j answers twice.
    pub(in crate::obrain) fn liees_une_fois(
        &self,
        noeud: NodeId,
        methode: &'static str,
    ) -> Result<Vec<&Note>> {
        let liees: Vec<&EntreeNote> = self.liees(noeud)?.collect();
        if liees.iter().any(|e| e.doublons.contains_key(&noeud)) {
            return refus_doublon(methode);
        }
        Ok(liees.into_iter().map(|e| &e.note).collect())
    }

    /// The RFCs linked to this node.
    pub(in crate::obrain) fn rfcs_de(&self, noeud: NodeId) -> Result<Vec<&Note>> {
        let notes = self.liees(noeud)?.map(|e| &e.note);
        Ok(notes
            .filter(|n| n.note_type == crate::notes::NoteType::Rfc)
            .collect())
    }

    /// The links of the notes of a project, as `(note, kind, node, identifier)`, for
    /// `get_project_note_entity_links`. A note with a link this backend does not serve makes the
    /// answer incomplete: refused, never shortened.
    pub(in crate::obrain) fn liens_du_projet(
        &self,
        db: &ObrainDB,
        etat: &Etat,
        projet: Uuid,
    ) -> Result<Vec<(Uuid, EntityType, NodeId, String)>> {
        let mut v = Vec::new();
        for id in self.par_projet.get(&projet).into_iter().flatten() {
            let Some(e) = self.par_id.get(id) else {
                continue;
            };
            if e.non_resolus > 0 {
                bail!(
                    "la note {id} a {} lien(s) LINKED_TO que ce backend ne résout pas (domaine non \
                     porté, cible absente ou arête en double) : la liste des liens du projet \
                     serait incomplète",
                    e.non_resolus
                );
            }
            let nomme = |l: &Lien| Some((*id, l.entite.clone(), l.cible, l.nom(db, etat)?));
            v.extend(e.liens.iter().filter_map(nomme));
        }
        Ok(v)
    }
}

/// `link` / `unlink` to a target the base links with several edges (see
/// `EntreeNote::doublons`), and the reads that Neo4j would answer twice.
fn refus_doublon<T>(methode: &'static str) -> Result<T> {
    refus(
        methode,
        "la base a plusieurs arêtes LINKED_TO de cette note vers cette entité : l'index n'en \
         garde qu'une, les autres resteraient sur disque",
    )
}

/// `ORDER BY importance DESC, created_at DESC, id DESC`: the importance is compared as its stored
/// string, as Neo4j does.
fn par_importance(a: &Note, b: &Note) -> std::cmp::Ordering {
    let cle = |n: &Note| (n.importance.to_string(), n.created_at, n.id);
    cle(b).cmp(&cle(a))
}

fn a_consulter(note: &Note) -> bool {
    matches!(note.status, NoteStatus::Active | NoteStatus::NeedsReview)
}

// ============================================================================
// The methods
// ============================================================================

/// What a note is anchored to; refused when a part of it is not served.
fn ancres(db: &ObrainDB, etat: &Etat, note: Uuid) -> Result<Vec<NoteAnchor>> {
    let Some(e) = etat.notes.entree(note)? else {
        return Ok(vec![]);
    };
    if e.non_resolus > 0 {
        return refus(
            "NoteStore::get_note_anchors",
            "la note a des liens sur disque vers des domaines non portés ou des cibles absentes : \
             la liste serait partielle",
        );
    }
    let ancres = e.liens.iter().filter_map(|l| l.ancre(db, etat));
    let mut ancres: Vec<NoteAnchor> = ancres.collect();
    ancres.sort_by_cached_key(|a| (a.entity_type.to_string(), a.entity_id.clone()));
    Ok(ancres)
}

/// The files and the symbols that a note is anchored to: what a skill tells of its notes. The blocks are
/// left out, as by Neo4j.
pub(in crate::obrain) fn ancres_dans_le_code(
    db: &ObrainDB,
    etat: &Etat,
    note: Uuid,
) -> Result<Vec<NoteAnchor>> {
    let mut ancres = ancres(db, etat, note)?;
    ancres.retain(|a| est_du_code(&a.entity_type) && a.entity_type != EntityType::Impl);
    Ok(ancres)
}

/// What is searched of a note. As when it is written: without its anchors when a part of them is not
/// served, and without a project when it has none.
pub(in crate::obrain) fn document_de_la_note(
    db: &ObrainDB,
    etat: &Etat,
    note: Uuid,
) -> Option<NoteDocument> {
    let (note, ..) = etat.notes.consulter(note)?;
    let projet = note.project_id.and_then(|id| etat.projets.projet(id));
    let slug = projet.map(|p| p.slug.clone()).unwrap_or_default();
    let ancres = ancres(db, etat, note.id).unwrap_or_default();
    Some(NoteDocument::of(note, slug, &ancres))
}

impl ObrainGraphStore {
    pub(super) async fn lier_la_note(
        &self,
        note: Uuid,
        genre: &EntityType,
        id: &str,
        signature_hash: Option<&str>,
        body_hash: Option<&str>,
    ) -> Result<bool> {
        const M: &str = "NoteStore::link_note_to_entity";
        admettre(M, genre, id)?;
        let (genre, id) = (genre.clone(), id.to_string());
        let signature_hash = signature_hash.unwrap_or("").to_string();
        let body_hash = body_hash.unwrap_or("").to_string();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let des_siens = |e: &EntreeNote| e.note.project_id;
                let bouts = Self::note_et_cibles(w, note, &genre, &id, des_siens, M)?;
                let Some((mut e, cibles)) = bouts else {
                    return Ok(false);
                };
                let last_verified = Utc::now();
                for (cible, identifiant) in cibles {
                    let deja = e.liens.iter().find(|l| l.cible == cible);
                    let (arete, propage) = (deja.map(|l| l.arete), deja.is_some_and(|l| l.propage));
                    let proprietes = vec![
                        ("signature_hash", Value::from(signature_hash.clone())),
                        ("body_hash", Value::from(body_hash.clone())),
                        ("last_verified", Value::from(last_verified.to_rfc3339())),
                    ];
                    let arete = trace::tracer(w, e.noeud, cible, LIEN, arete, proprietes)?;
                    e.liens.retain(|l| l.cible != cible);
                    e.liens.push(Lien {
                        entite: genre.clone(),
                        identifiant: (!est_du_code(&genre)).then_some(identifiant),
                        cible,
                        arete,
                        signature_hash: Some(signature_hash.clone()).filter(|s| !s.is_empty()),
                        body_hash: Some(body_hash.clone()).filter(|s| !s.is_empty()),
                        last_verified,
                        propage,
                    });
                }
                w.rendre_durable()?;
                w.index_mut()?.notes.publier(e);
                Ok(true)
            },
        )
        .await
    }

    /// A note, and the nodes that this identifier names (for a project, if any), each with its whole
    /// name. `None` when either end is absent. Refuses a node that the base links to the note twice.
    fn note_et_cibles(
        w: &Ecriture<'_>,
        note: Uuid,
        genre: &EntityType,
        id: &str,
        projet: fn(&EntreeNote) -> Option<Uuid>,
        methode: &'static str,
    ) -> Result<Option<(EntreeNote, Cibles)>> {
        let etat = w.index()?;
        let Some(e) = etat.notes.entree(note)?.cloned() else {
            return Ok(None);
        };
        let cibles = noeuds_de(w.db, &etat, genre, id, projet(&e).as_slice())?;
        if cibles
            .iter()
            .any(|(cible, _)| e.doublons.contains_key(cible))
        {
            return refus_doublon(methode);
        }
        Ok((!cibles.is_empty()).then_some((e, cibles)))
    }

    pub(in crate::obrain) async fn delier_la_note(
        &self,
        note: Uuid,
        genre: &EntityType,
        id: &str,
    ) -> Result<()> {
        const M: &str = "NoteStore::unlink_note_from_entity";
        admettre(M, genre, id)?;
        let (genre, id) = (genre.clone(), id.to_string());
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some((mut e, cibles)) =
                    Self::note_et_cibles(w, note, &genre, &id, |_| None, M)?
                else {
                    return Ok(());
                };
                let vises: HashSet<NodeId> = cibles.into_iter().map(|(cible, _)| cible).collect();
                let est_vise = |l: &Lien| vises.contains(&l.cible);
                let (partants, restants) = e.liens.into_iter().partition(est_vise);
                e.liens = restants;
                let partants: Vec<Lien> = partants;
                if partants.is_empty() {
                    return Ok(());
                }
                for lien in partants {
                    w.etape()?;
                    supprimer_arete(w, lien.arete, "unlink_note_from_entity")?;
                }
                w.rendre_durable()?;
                w.index_mut()?.notes.publier(e);
                Ok(())
            },
        )
        .await
    }

    /// Says of the notes linked to these files that something changed there now. How many.
    pub(in crate::obrain) async fn dater_les_notes_des_fichiers(
        &self,
        chemins: &[String],
    ) -> Result<usize> {
        let chemins = chemins.to_vec();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let mut liees: BTreeSet<Uuid> = BTreeSet::new();
                {
                    let etat = w.index()?;
                    for fichier in chemins.iter().filter_map(|c| etat.code.noeud_de(c)) {
                        liees.extend(etat.notes.liees(fichier)?.map(|e| e.note.id));
                    }
                }
                let maintenant = Utc::now().to_rfc3339();
                let mut datees = Vec::with_capacity(liees.len());
                for note in liees {
                    let date = ("freshness_pinged_at", Value::from(maintenant.clone()));
                    datees.extend(poser_proprietes_de_note(w, note, vec![date])?);
                }
                let total = datees.len();
                if total > 0 {
                    w.rendre_durable()?;
                    let mut etat = w.index_mut()?;
                    for e in datees {
                        etat.notes.publier(e);
                    }
                }
                Ok(total)
            },
        )
        .await
    }

    /// The links of a note, by type then identifier (Neo4j states no order).
    pub(super) async fn ancres_de_la_note(&self, note: Uuid) -> Result<Vec<NoteAnchor>> {
        self.lire_le_graphe_indexe(move |db, etat| ancres(db, etat, note))
            .await
    }

    /// The notes linked to an entity; for the end of a path, those of every file that it names, each
    /// once.
    pub(super) async fn notes_de_l_entite(
        &self,
        genre: &EntityType,
        id: &str,
    ) -> Result<Vec<Note>> {
        const M: &str = "NoteStore::get_notes_for_entity";
        admettre(M, genre, id)?;
        let (genre, id) = (genre.clone(), id.to_string());
        self.lire_le_graphe_indexe(move |db, etat| {
            let mut notes: Vec<&Note> = Vec::new();
            for (noeud, _) in noeuds_de(db, etat, &genre, &id, &[])? {
                notes.extend(etat.notes.liees_une_fois(noeud, M)?);
            }
            notes.retain(|n| a_consulter(n));
            notes.sort_by(|a, b| par_importance(a, b));
            notes.dedup_by_key(|n| n.id);
            Ok(notes.into_iter().cloned().collect())
        })
        .await
    }

    /// The notes linked to the workspaces of a project.
    pub(super) fn notes_des_espaces_du_projet(
        &self,
        projet: Uuid,
        facteur: f64,
    ) -> Result<Vec<PropagatedNote>> {
        const M: &str = "NoteStore::get_workspace_notes_for_project";
        self.lire(|db, etat| {
            let Some(noeud) = noeud_de(db, etat, &EntityType::Project, &projet.to_string())? else {
                return Ok(vec![]);
            };
            for (espace, _) in aretes_de_type(db, noeud, Direction::Outgoing, workspace::APPARTIENT)
            {
                if !etat.espaces.sert(espace) {
                    bail!(
                        "{M} : le projet {projet} est dans un workspace illisible à l'ouverture \
                         ({espace:?}) : ses notes manqueraient"
                    );
                }
            }
            let mut lignes: Vec<(&Note, &str)> = Vec::new();
            for (espace, nom) in etat.espaces.espaces_du_projet(projet) {
                let notes = etat.notes.liees_une_fois(espace, M)?;
                lignes.extend(
                    notes
                        .into_iter()
                        .filter(|n| a_consulter(n))
                        .map(|n| (n, nom)),
                );
            }
            lignes.sort_by(|a, b| par_importance(a.0, b.0).then_with(|| a.1.cmp(b.1)));
            let propagees = lignes.into_iter().map(|(note, nom)| PropagatedNote {
                note: note.clone(),
                relevance_score: facteur,
                source_entity: format!("workspace:{nom}"),
                propagation_path: vec![format!("workspace:{nom}")],
                distance: 1,
                path_pagerank: None,
                relation_path: vec![RelationHop::structural("BELONGS_TO")],
                path_rel_weight: Some(1.0),
                scar_intensity: note.scar_intensity,
            });
            Ok(propagees.collect())
        })
    }

    /// Links to the project those of its notes that are linked to nothing. How many.
    pub(super) async fn rattacher_les_orphelines(&self, projet: Uuid) -> Result<usize> {
        const M: &str = "NoteStore::anchor_orphan_notes_to_project";
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let id = projet.to_string();
                let (cible, orphelines) = {
                    let etat = w.index()?;
                    synapse::refus_si_notes_en_quarantaine(&etat, M)?;
                    let Some(cible) = noeud_de(w.db, &etat, &EntityType::Project, &id)? else {
                        return Ok(0);
                    };
                    let siennes = etat.notes.par_projet.get(&projet).into_iter().flatten();
                    let siennes = siennes.filter_map(|note| etat.notes.par_id.get(note));
                    let liee = |e: &EntreeNote| {
                        e.non_resolus > 0 || e.liens.iter().any(|l| l.nom(w.db, &etat).is_some())
                    };
                    let orphelines: Vec<EntreeNote> =
                        siennes.filter(|e| !liee(e)).cloned().collect();
                    (cible, orphelines)
                };
                let total = orphelines.len();
                let mut liees = Vec::with_capacity(total);
                for mut e in orphelines {
                    let last_verified = Utc::now();
                    let proprietes = vec![
                        ("propagated", Value::from(true)),
                        ("propagation_source", Value::from("project_fallback")),
                        ("last_verified", Value::from(last_verified.to_rfc3339())),
                    ];
                    let arete = trace::tracer(w, e.noeud, cible, LIEN, None, proprietes)?;
                    let id = Some(id.clone());
                    e.liens.push(Lien::propage(
                        EntityType::Project,
                        id,
                        cible,
                        arete,
                        last_verified,
                    ));
                    liees.push(e);
                }
                if total > 0 {
                    w.rendre_durable()?;
                    let mut etat = w.index_mut()?;
                    for e in liees {
                        etat.notes.publier(e);
                    }
                }
                Ok(total)
            },
        )
        .await
    }
}
