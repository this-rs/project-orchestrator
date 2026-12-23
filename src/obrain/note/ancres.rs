//! What links a note to the rest, on obrain, read from the note and from what it is linked to; and
//! the notes that reach an entity through the graph.
//!
//! The methods belong to `NoteStore` (`note.rs`), which delegates here. Reference:
//! `src/neo4j/note.rs`.
//!
//! # Layout (the Neo4j one)
//!
//! `(:Note)-[:LINKED_TO {signature_hash, body_hash, last_verified}]->(entity)`.
//!
//! # What a note can be linked to
//!
//! Any entity of a ported domain but the code graph: a commit by its hash, the others by their UUID,
//! spelled as they are written (lowercase, hyphenated). A code entity (not linked yet), a process, a
//! document is refused, by name: it may exist, and answering `Ok` would lose the link without a word.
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
//!   very node it reaches ([`Lien::vivant`]). The same id created again is another node.
//!
//! # What reaches an entity through the graph
//!
//! `get_propagated_notes` follows relations of the code graph up to the entity. None of them leads
//! to an entity that is not code, except `AFFECTS` (from a decision) and `SYNAPSE` (between notes
//! and decisions). So the notes of such an entity are those linked to it, at distance 0, and the
//! answer is whole; a code entity, or one of these two relations asked for, refuses by name.
//!
//! # Differences with the Neo4j adapter
//!
//! - A base written elsewhere may hold two edges from a note to one entity: Neo4j's `MERGE` never
//!   writes it, and its reads answer twice. Refused by name wherever it would show.
//! - A `PlanRun` is found by its `run_id`. The Neo4j queries look for an `id` that it does not
//!   carry, and link nothing.
//! - A note propagated to a commit names it by its hash; the Neo4j query finds no name for it and
//!   fails.

use std::collections::{BTreeMap, HashMap};

use anyhow::{bail, Result};
use chrono::{DateTime, Utc};
use obrain_common::types::{EdgeId, NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::{refus, supprimer_arete, EntreeNote, IndexNotes};
use crate::neo4j::client::Neo4jClient;
use crate::notes::{
    EntityType, Note, NoteAnchor, NoteImportance, NoteStatus, PropagatedNote, PropagationScope,
    RelationHop,
};
use crate::obrain::vues::{aretes_de_type, noeud_de_cet_id};
use crate::obrain::{
    synapse, trace, workspace, Ecriture, Etat, NonPorte, ObrainGraphStore, RapportOuverture,
};

pub(in crate::obrain) const LIEN: &str = "LINKED_TO";

// ============================================================================
// The entities
// ============================================================================

/// Whether the domain of this entity is ported.
fn portee(genre: &EntityType) -> bool {
    !matches!(
        genre,
        EntityType::File
            | EntityType::Module
            | EntityType::Function
            | EntityType::Struct
            | EntityType::Trait
            | EntityType::Enum
            | EntityType::Impl
            | EntityType::Process
            | EntityType::Document
    )
}

/// The property that holds the identifier of an entity.
fn identifiant(genre: &EntityType) -> &'static str {
    match genre {
        EntityType::PlanRun => "run_id",
        _ => genre.match_property(),
    }
}

/// The node of an entity that this backend serves.
fn noeud_servi(etat: &Etat, genre: &EntityType, id: &str) -> Option<NodeId> {
    if *genre == EntityType::Commit {
        return etat.commits.noeud_de(id).ok().flatten();
    }
    let id: Uuid = id.parse().ok()?;
    match genre {
        EntityType::Project => etat.projets.noeud_de(id),
        EntityType::Note => etat.notes.noeud_de(id),
        EntityType::Plan => etat.plans.noeud_de(id),
        EntityType::Task => etat.taches.taches.get(&id).map(|e| e.noeud),
        EntityType::Step => etat.taches.etapes.get(&id).map(|e| e.noeud),
        EntityType::Constraint => etat.contraintes.noeud_de(id),
        EntityType::Decision => etat.decisions.noeud_de(id),
        EntityType::Milestone => etat.releases.noeud_de_jalon(id),
        EntityType::Release => etat.releases.noeud_de_release(id),
        EntityType::Workspace => etat.espaces.noeud_d_espace(id),
        EntityType::WorkspaceMilestone => etat.espaces.noeud_de_jalon(id),
        EntityType::Resource => etat.espaces.noeud_de_ressource(id),
        EntityType::Component => etat.espaces.noeud_de_composant(id),
        EntityType::FeatureGraph => etat.graphes.noeud_de(id),
        EntityType::Protocol => etat.protocoles.protocoles.get(&id).map(|f| f.noeud),
        EntityType::ProtocolState => etat.protocoles.etats.get(&id).map(|f| f.noeud),
        EntityType::ProtocolRun => etat.runs.noeud_de(id),
        EntityType::PlanRun => etat.executions.run(id).ok().flatten().map(|(_, n)| n),
        EntityType::Skill => etat.skills.noeud_de(id),
        EntityType::ChatSession => etat.chat.noeud_de_session(id),
        _ => None,
    }
}

/// Whether the base holds an entity of this identifier that opening could not read.
fn illisible(db: &ObrainDB, etat: &Etat, genre: &EntityType, id: &str) -> bool {
    match (genre, id.parse::<Uuid>()) {
        (EntityType::Commit, _) => etat.commits.noeud_de(id).is_err(),
        (EntityType::PlanRun, Ok(id)) => etat.executions.run(id).is_err(),
        (_, Ok(id)) => noeud_de_cet_id(db, genre.neo4j_label(), id),
        (_, Err(_)) => false,
    }
}

/// The node of an entity: `None` when the base holds none of this identifier, `Err` when it holds
/// one that opening could not read.
fn noeud_de(db: &ObrainDB, etat: &Etat, genre: &EntityType, id: &str) -> Result<Option<NodeId>> {
    let noeud = noeud_servi(etat, genre, id);
    if noeud.is_none() && illisible(db, etat, genre, id) {
        bail!(
            "{genre} {id} est en quarantaine (nœud illisible à l'ouverture) : le backend obrain ne \
             répond pas pour lui et n'y attache rien"
        );
    }
    Ok(noeud)
}

/// The entity that a node is; `None` when no ported domain serves it.
fn entite_du_noeud(db: &ObrainDB, etat: &Etat, noeud: NodeId) -> Option<(EntityType, String)> {
    let etiquette = etiquette(db, noeud)?;
    let genre = etiquette.parse::<EntityType>().ok().filter(portee)?;
    let brut = db.get_node(noeud)?;
    let brut = brut.get_property(identifiant(&genre))?.as_str()?;
    // The spelling this index keys on: a migrated `ABC…` is the entity `abc…`.
    let id = match brut.parse::<Uuid>() {
        Ok(id) if genre != EntityType::Commit => id.to_string(),
        _ => brut.to_string(),
    };
    (noeud_servi(etat, &genre, &id) == Some(noeud)).then_some((genre, id))
}

fn etiquette(db: &ObrainDB, noeud: NodeId) -> Option<String> {
    db.get_node_labels(noeud)?.into_iter().next()
}

/// Refuses what is not an identifier this backend can serve: a domain that is not ported, and
/// another spelling of a UUID (Neo4j matches nothing for it; here two spellings of one entity would
/// be two links).
fn admettre(methode: &'static str, genre: &EntityType, id: &str) -> Result<()> {
    if !portee(genre) {
        return Err(anyhow::Error::new(NonPorte(methode)).context(format!(
            "entité `{genre}` : son domaine n'est pas porté ; l'arête ne peut pas être écrite ici \
             sans être perdue en silence"
        )));
    }
    let canonique = || id.parse::<Uuid>().is_ok_and(|u| u.to_string() == id);
    if *genre != EntityType::Commit && !canonique() {
        bail!(
            "identifiant d'entité non canonique « {id} » pour `{genre}` (attendu : UUID en \
             minuscules, avec tirets) : refusé pour qu'un même nœud ne reçoive pas deux liens"
        );
    }
    Ok(())
}

// ============================================================================
// The links
// ============================================================================

/// An edge `LINKED_TO`, as the index holds it.
#[derive(Clone)]
pub(super) struct Lien {
    entite: EntityType,
    id_entite: String,
    pub(super) cible: NodeId,
    arete: EdgeId,
    signature_hash: Option<String>,
    body_hash: Option<String>,
    last_verified: DateTime<Utc>,
}

impl Lien {
    /// Whether the entity it names is still the node it reaches.
    fn vivant(&self, etat: &Etat) -> bool {
        noeud_servi(etat, &self.entite, &self.id_entite) == Some(self.cible)
    }

    fn ancre(&self) -> NoteAnchor {
        NoteAnchor {
            entity_type: self.entite.clone(),
            entity_id: self.id_entite.clone(),
            signature_hash: self.signature_hash.clone(),
            body_hash: self.body_hash.clone(),
            last_verified: self.last_verified,
            is_valid: true,
        }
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
        let Some((entite, id_entite)) = entite_du_noeud(db, etat, cible) else {
            let etiquette = etiquette(db, cible).unwrap_or_default();
            let genre = etiquette.parse::<EntityType>();
            if !genre.is_ok_and(|genre| portee(&genre)) {
                rapport.en_quarantaine.push(format!(
                    "lien de la note {note} vers un nœud `{etiquette}` : domaine non porté, ignoré"
                ));
            }
            siens.non_resolus += 1;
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
            entite,
            id_entite,
            cible,
            arete,
            signature_hash: texte("signature_hash"),
            body_hash: texte("body_hash"),
            last_verified: texte("last_verified")
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(Utc::now),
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
    /// The notes linked to a node. `Err` when one of them could not be read at open.
    fn liees(&self, noeud: NodeId) -> Result<impl Iterator<Item = &EntreeNote>> {
        if self.cibles_illisibles.contains(&noeud) {
            bail!(
                "une note liée à {noeud:?} n'a pas pu être lue à l'ouverture (quarantaine) : la \
                 liste des notes serait partielle, elle est refusée"
            );
        }
        let ids = self.par_cible.get(&noeud).into_iter().flatten();
        Ok(ids.filter_map(move |id| self.par_id.get(id)))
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

    /// The links of the notes of a project, as `(note, node, identifier)`, for
    /// `get_project_note_entity_links`. A note with a link this backend does not serve makes the
    /// answer incomplete: refused, never shortened.
    pub(in crate::obrain) fn liens_du_projet(
        &self,
        etat: &Etat,
        projet: Uuid,
    ) -> Result<Vec<(Uuid, NodeId, String)>> {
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
            let siens = e.liens.iter().filter(|l| l.vivant(etat));
            v.extend(siens.map(|l| (*id, l.cible, l.id_entite.clone())));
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

impl ObrainGraphStore {
    pub(super) async fn lier_la_note(
        &self,
        note: Uuid,
        genre: &EntityType,
        id: &str,
        signature_hash: Option<&str>,
        body_hash: Option<&str>,
    ) -> Result<()> {
        const M: &str = "NoteStore::link_note_to_entity";
        admettre(M, genre, id)?;
        let (genre, id) = (genre.clone(), id.to_string());
        let signature_hash = signature_hash.unwrap_or("").to_string();
        let body_hash = body_hash.unwrap_or("").to_string();
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let bouts = {
                    let etat = w.index()?;
                    let e = etat.notes.entree(note)?.cloned();
                    (e, noeud_de(w.db, &etat, &genre, &id)?)
                };
                let (Some(mut e), Some(cible)) = bouts else {
                    return Ok(());
                };
                if e.doublons.contains_key(&cible) {
                    return refus_doublon(M);
                }
                let deja = e.liens.iter().find(|l| l.cible == cible).map(|l| l.arete);
                let last_verified = Utc::now();
                let proprietes = vec![
                    ("signature_hash", Value::from(signature_hash.clone())),
                    ("body_hash", Value::from(body_hash.clone())),
                    ("last_verified", Value::from(last_verified.to_rfc3339())),
                ];
                let arete = trace::tracer(w, e.noeud, cible, LIEN, deja, proprietes)?;
                e.liens.retain(|l| l.cible != cible);
                e.liens.push(Lien {
                    entite: genre,
                    id_entite: id,
                    cible,
                    arete,
                    signature_hash: Some(signature_hash).filter(|s| !s.is_empty()),
                    body_hash: Some(body_hash).filter(|s| !s.is_empty()),
                    last_verified,
                });
                w.rendre_durable()?;
                w.index_mut()?.notes.publier(e);
                Ok(())
            },
        )
        .await
    }

    pub(super) async fn delier_la_note(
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
                let bouts = {
                    let etat = w.index()?;
                    let e = etat.notes.entree(note)?.cloned();
                    (e, noeud_de(w.db, &etat, &genre, &id)?)
                };
                let (Some(mut e), Some(cible)) = bouts else {
                    return Ok(());
                };
                if e.doublons.contains_key(&cible) {
                    return refus_doublon(M);
                }
                let Some(k) = e.liens.iter().position(|l| l.cible == cible) else {
                    return Ok(());
                };
                let arete = e.liens.remove(k).arete;
                w.etape()?;
                supprimer_arete(w, arete, "unlink_note_from_entity")?;
                w.rendre_durable()?;
                w.index_mut()?.notes.publier(e);
                Ok(())
            },
        )
        .await
    }

    /// The links of a note, by type then identifier (Neo4j states no order).
    pub(super) fn ancres_de_la_note(&self, note: Uuid) -> Result<Vec<NoteAnchor>> {
        self.lire(|_, etat| {
            let Some(e) = etat.notes.entree(note)? else {
                return Ok(vec![]);
            };
            if e.non_resolus > 0 {
                return refus(
                    "NoteStore::get_note_anchors",
                    "la note a des liens sur disque vers des domaines non portés ou des cibles \
                     absentes : la liste serait partielle",
                );
            }
            let vivants = e.liens.iter().filter(|l| l.vivant(etat));
            let mut ancres: Vec<NoteAnchor> = vivants.map(Lien::ancre).collect();
            ancres.sort_by_cached_key(|a| (a.entity_type.to_string(), a.entity_id.clone()));
            Ok(ancres)
        })
    }

    pub(super) fn notes_de_l_entite(&self, genre: &EntityType, id: &str) -> Result<Vec<Note>> {
        const M: &str = "NoteStore::get_notes_for_entity";
        admettre(M, genre, id)?;
        self.lire(|db, etat| {
            let Some(noeud) = noeud_de(db, etat, genre, id)? else {
                return Ok(vec![]);
            };
            let mut notes = etat.notes.liees_une_fois(noeud, M)?;
            notes.retain(|n| a_consulter(n));
            notes.sort_by(|a, b| par_importance(a, b));
            Ok(notes.into_iter().cloned().collect())
        })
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
                        e.non_resolus > 0 || e.liens.iter().any(|l| l.vivant(&etat))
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
                    e.liens.push(Lien {
                        entite: EntityType::Project,
                        id_entite: id.clone(),
                        cible,
                        arete,
                        signature_hash: None,
                        body_hash: None,
                        last_verified,
                    });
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

    /// The notes that reach an entity through the graph (module doc), the best scored first.
    pub(super) fn notes_propagees(
        &self,
        genre: &EntityType,
        id: &str,
        score_minimal: f64,
        relations: Option<&[String]>,
        perimetre: PropagationScope,
    ) -> Result<Vec<PropagatedNote>> {
        const M: &str = "NoteStore::get_propagated_notes";
        admettre(M, genre, id)?;
        if matches!(perimetre, PropagationScope::CrossProject(_)) {
            return refus(M, "couplage entre projets : hors de ce lot");
        }
        let suivies = Neo4jClient::propagation_relations(relations);
        let synapses = matches!(genre, EntityType::Note | EntityType::Decision);
        if suivies.contains(&"AFFECTS") || (synapses && suivies.contains(&"SYNAPSE")) {
            return refus(
                M,
                "AFFECTS et SYNAPSE mènent à cette entité : leur parcours n'est pas porté",
            );
        }
        self.lire(|db, etat| {
            let Some(noeud) = noeud_de(db, etat, genre, id)? else {
                return Ok(vec![]);
            };
            let nom = nom_du_noeud(db, noeud).unwrap_or_else(|| id.to_string());
            let mut propagees = Vec::new();
            for note in etat.notes.liees_une_fois(noeud, M)? {
                if note.status != NoteStatus::Active || !perimetre.admits(note.project_id) {
                    continue;
                }
                let Some(e) = etat.notes.par_id.get(&note.id) else {
                    continue;
                };
                let relevance_score = pertinence(e);
                if relevance_score >= score_minimal {
                    propagees.push(PropagatedNote {
                        note: note.clone(),
                        relevance_score,
                        source_entity: nom.clone(),
                        propagation_path: vec![note.id.to_string(), nom.clone()],
                        distance: 0,
                        path_pagerank: Some(PAGERANK_PAR_DEFAUT),
                        relation_path: vec![],
                        path_rel_weight: Some(1.0),
                        scar_intensity: note.scar_intensity,
                    });
                }
            }
            propagees.sort_by(|a, b| {
                let score = b.relevance_score.total_cmp(&a.relevance_score);
                score.then_with(|| b.note.id.cmp(&a.note.id))
            });
            propagees.truncate(20);
            Ok(propagees)
        })
    }
}

/// What a node without a `pagerank` counts for on a path: the code analytics write one on files and
/// functions only.
const PAGERANK_PAR_DEFAUT: f64 = 0.05;

/// The score of a note at distance 0: the formula of `get_propagated_notes`, where the distance and
/// the weight of the relations are 1.
fn pertinence(e: &EntreeNote) -> f64 {
    let importance = match e.note.importance {
        NoteImportance::Critical => 1.0,
        NoteImportance::High => 0.8,
        NoteImportance::Medium => 0.5,
        NoteImportance::Low => 0.3,
    };
    importance
        * (1.0 + PAGERANK_PAR_DEFAUT * 5.0)
        * (1.0 - e.note.scar_intensity * 0.5)
        * (0.4 + e.energie_projection * 0.6)
}

/// `coalesce(name, path, id)`.
fn nom_du_noeud(db: &ObrainDB, noeud: NodeId) -> Option<String> {
    let n = db.get_node(noeud)?;
    let texte = |cle: &str| n.get_property(cle)?.as_str().map(str::to_string);
    texte("name")
        .or_else(|| texte("path"))
        .or_else(|| texte("id"))
}
