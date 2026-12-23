//! What a note, a decision or a conversation can be linked to on obrain: the node of an entity, and the
//! entity that a node is.
//!
//! # How an entity is named
//!
//! - A file by its path, a commit by its hash, a symbol of the code (`path:name:line`) and a process by
//!   their identifiers, the others by their UUID, spelled as they are written (lowercase, hyphenated).
//! - **A path that does not start with `/` names the files that it is the end of**, from a whole
//!   component on: `a.rs` is not the end of `data.rs`. Of several, those of the project that asks,
//!   when it has some; else all of them.
//! - **What the code graph holds is its node.** The identifier of a symbol holds its line, and changes
//!   when it moves: what is linked to it stays linked, and says the identifier it has now.
//!
//! A module is refused, by name: nothing writes one, it may exist on a base written elsewhere, and
//! answering `Ok` would lose the link without a word.
//!
//! # Differences with the Neo4j adapter
//!
//! - A relative path that a note or a decision gives reaches, on Neo4j, the files of every project.
//! - A `PlanRun` is found by its `run_id`. The Neo4j queries look for an `id` that it does not carry,
//!   and link nothing.

use anyhow::{bail, Result};
use obrain_common::types::NodeId;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::vues::{noeud_de_cet_id, texte};
use super::{Etat, NonPorte};
use crate::notes::EntityType;

/// Whether the domain of this entity is ported.
pub(super) fn portee(genre: &EntityType) -> bool {
    *genre != EntityType::Module
}

/// Whether it is a symbol of the code: what the engine holds alone.
pub(super) fn est_un_symbole(genre: &EntityType) -> bool {
    matches!(
        genre,
        EntityType::Function
            | EntityType::Struct
            | EntityType::Trait
            | EntityType::Enum
            | EntityType::Impl
    )
}

/// Whether the code graph holds it: a file or a symbol.
pub(super) fn est_du_code(genre: &EntityType) -> bool {
    *genre == EntityType::File || est_un_symbole(genre)
}

/// The property that holds the identifier of an entity.
fn identifiant(genre: &EntityType) -> &'static str {
    match genre {
        EntityType::PlanRun => "run_id",
        _ => genre.match_property(),
    }
}

/// Whether the identifier of an entity is a UUID.
fn a_un_uuid(genre: &EntityType) -> bool {
    let nomme = matches!(
        genre,
        EntityType::Commit | EntityType::File | EntityType::Process
    );
    !nomme && !est_un_symbole(genre)
}

/// The node of an entity that the indexes of this backend serve: any but a symbol.
pub(super) fn noeud_servi(etat: &Etat, genre: &EntityType, id: &str) -> Option<NodeId> {
    match genre {
        EntityType::Commit => return etat.commits.noeud_de(id).ok().flatten(),
        EntityType::File => return etat.code.noeud_de(id),
        EntityType::Process => return etat.code.processus_de(id),
        _ => {}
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
        EntityType::Document => etat.documents.noeud_de(id),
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
        (EntityType::File, _) => etat.code.est_ecarte(id),
        (EntityType::PlanRun, Ok(id)) => etat.executions.run(id).is_err(),
        (_, Ok(id)) => noeud_de_cet_id(db, genre.neo4j_label(), id),
        (_, Err(_)) => est_un_symbole(genre) && etat.code.est_dans_un_ecarte(id),
    }
}

/// The nodes that this identifier names, for one of these projects, each with its name in full: none
/// when the base holds none, `Err` when it holds one that opening could not read. Several for the end of
/// a path only.
pub(super) fn noeuds_de(
    db: &ObrainDB,
    etat: &Etat,
    genre: &EntityType,
    id: &str,
    projets: &[Uuid],
) -> Result<Vec<(NodeId, String)>> {
    let mut noms = vec![id.to_string()];
    if *genre == EntityType::File && !id.starts_with('/') {
        let fin = format!("/{id}");
        if let Some(ecarte) = etat.code.ecarte_finissant_par(&fin) {
            bail!("le fichier {ecarte} est en quarantaine : le chemin {id} peut le désigner");
        }
        noms = etat.code.finissant_par(&fin);
        let des_projets = noms.iter().filter(|c| etat.code.est_d_un_de(projets, c));
        let des_projets: Vec<String> = des_projets.cloned().collect();
        if !des_projets.is_empty() {
            noms = des_projets;
        }
    }
    let mut noeuds = Vec::with_capacity(noms.len());
    for nom in noms {
        noeuds.extend(noeud_de(db, etat, genre, &nom)?.map(|noeud| (noeud, nom)));
    }
    Ok(noeuds)
}

/// The node of an entity named in full: `None` when the base holds none of this identifier, `Err` when
/// it holds one that opening could not read.
pub(super) fn noeud_de(
    db: &ObrainDB,
    etat: &Etat,
    genre: &EntityType,
    id: &str,
) -> Result<Option<NodeId>> {
    let noeud = match est_un_symbole(genre) {
        true => etat.code.symbole_de(db, genre.neo4j_label(), id),
        false => noeud_servi(etat, genre, id),
    };
    if noeud.is_none() && illisible(db, etat, genre, id) {
        bail!(
            "{genre} {id} est en quarantaine (nœud illisible à l'ouverture) : le backend obrain ne \
             répond pas pour lui et n'y attache rien"
        );
    }
    Ok(noeud)
}

/// The entity that a node is; `None` when no ported domain serves it.
pub(super) fn entite_du_noeud(
    db: &ObrainDB,
    etat: &Etat,
    noeud: NodeId,
) -> Option<(EntityType, String)> {
    let etiquette = etiquette(db, noeud)?;
    let genre = etiquette.parse::<EntityType>().ok().filter(portee)?;
    let brut = identifiant_lu(db, noeud, &genre)?;
    if est_un_symbole(&genre) {
        return Some((genre, brut));
    }
    // The spelling this index keys on: a migrated `ABC…` is the entity `abc…`.
    let id = match brut.parse::<Uuid>() {
        Ok(id) if a_un_uuid(&genre) => id.to_string(),
        _ => brut,
    };
    (noeud_servi(etat, &genre, &id) == Some(noeud)).then_some((genre, id))
}

/// The identifier that a node carries: none for a node that is gone.
pub(super) fn identifiant_lu(db: &ObrainDB, noeud: NodeId, genre: &EntityType) -> Option<String> {
    texte(db, noeud, identifiant(genre))
}

/// What a node is called: its name, else its path, else its identifier.
pub(super) fn nom_du_noeud(db: &ObrainDB, noeud: NodeId) -> Option<String> {
    let cles = ["name", "path", "id", "hash", "run_id"];
    cles.into_iter().find_map(|cle| texte(db, noeud, cle))
}

pub(super) fn etiquette(db: &ObrainDB, noeud: NodeId) -> Option<String> {
    db.get_node_labels(noeud)?.into_iter().next()
}

/// Refuses what is not an identifier this backend can serve: a domain that is not ported, and
/// another spelling of a UUID (Neo4j matches nothing for it; here two spellings of one entity would
/// be two links).
pub(super) fn admettre(methode: &'static str, genre: &EntityType, id: &str) -> Result<()> {
    if !portee(genre) {
        return Err(anyhow::Error::new(NonPorte(methode)).context(format!(
            "entité `{genre}` : son domaine n'est pas porté ; l'arête ne peut pas être écrite ici \
             sans être perdue en silence"
        )));
    }
    let canonique = || id.parse::<Uuid>().is_ok_and(|u| u.to_string() == id);
    if a_un_uuid(genre) && !canonique() {
        bail!(
            "identifiant d'entité non canonique « {id} » pour `{genre}` (attendu : UUID en \
             minuscules, avec tirets) : refusé pour qu'un même nœud ne reçoive pas deux liens"
        );
    }
    Ok(())
}
