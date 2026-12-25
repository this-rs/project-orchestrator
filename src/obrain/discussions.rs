//! What the conversations are about, on obrain: the `DISCUSSED` edges. The methods belong to `ChatStore`
//! (`chat.rs`), to `PlanStore` (`enrichissement.rs`) and to `AnalyticsStore` (`analytics.rs`), which
//! delegate here. Reference: `src/neo4j/chat.rs`.
//!
//! # Layout (the Neo4j one)
//!
//! `(:ChatSession)-[:DISCUSSED {mention_count, first_mentioned_at, last_mentioned_at}]->(entity)`, to a
//! file, a function, a struct, a trait, an enum, a plan, a task, a note or a decision. The edges are read
//! from the engine, nothing of them is kept in memory.
//!
//! # From what is said to a node
//!
//! - A file by its path, or by the end of its path when it says one file alone.
//! - A symbol by its name: of several, the last one written.
//! - The others by their identifier.
//!
//! Those of the projects of the conversation first: its own, and those of its workspace. What is not found
//! links nothing, without a word.
//!
//! # Rules
//!
//! - **One edge per pair**, written whole ([`trace::tracer`]), which counts how many times it was said.
//! - A conversation that opening could not read is not in the lists, as in those of `chat.rs`; asked for
//!   by itself, it refuses. So does one that discussed what opening could not read.
//!
//! # Differences with the Neo4j adapter
//!
//! - The other projects of the workspace come last on Neo4j, as any project. The symbol of a name is
//!   there the one of the least identifier, and the end of a path says nothing.
//! - The conversations of a project are those that carry its slug. Neo4j follows `HAS_CHAT_SESSION`, that
//!   it draws from it.

use std::collections::{BTreeSet, HashMap, HashSet};

use anyhow::{bail, Result};
use chrono::Utc;
use obrain_common::types::{EdgeId, NodeId, PropertyKey, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::code::changements::changent_avec;
use super::entites::{entite_du_noeud, est_un_symbole, etiquette, noeud_de, noeuds_de};
use super::vues::{aretes_de_type, texte, voisins};
use super::{dire, trace, Ecriture, Etat, ObrainGraphStore};
use crate::chat::entity_extractor::entities_of_messages;
use crate::neo4j::models::{
    ChatGraphDiscussed, ChatGraphSession, ChatSessionNode, CoChanger, DiscussedEntity,
};
use crate::neo4j::plan::TaskDiscussedFile;
use crate::notes::EntityType;

pub(super) const DISCUTE: &str = "DISCUSSED";
const FOIS: &str = "mention_count";
const VUE_LE: &str = "last_mentioned_at";

/// A pair of files counts for what a conversation may turn to when it changed this many times.
const CO_CHANGEMENTS_MIN: i64 = 2;
/// How many entities the graph shows of a conversation.
const DITES_PAR_CONVERSATION: usize = 10;
/// How far the graph looks for the family of a conversation.
const GENERATIONS: usize = 8;

/// The kind of what is discussed, by its label. Any other is left out, as on Neo4j.
fn genre_discute(dit: &str) -> Option<EntityType> {
    let genre = dit.parse::<EntityType>().ok()?;
    let discute = matches!(
        genre,
        EntityType::File
            | EntityType::Function
            | EntityType::Struct
            | EntityType::Trait
            | EntityType::Enum
            | EntityType::Plan
            | EntityType::Task
            | EntityType::Note
            | EntityType::Decision
    );
    (discute && genre.neo4j_label() == dit).then_some(genre)
}

/// The projects a conversation is about.
fn projets_de(etat: &Etat, session: &ChatSessionNode) -> Vec<Uuid> {
    let sien = session.project_slug.as_deref();
    let sien = sien.and_then(|slug| etat.projets.id_du_slug(slug));
    let espace = session.workspace_slug.as_deref();
    let voisins = espace.map(|slug| etat.espaces.projets_du_slug(slug));
    sien.into_iter()
        .chain(voisins.into_iter().flatten())
        .collect()
}

/// The node that this says (module doc).
fn noeud_dit(
    db: &ObrainDB,
    etat: &Etat,
    genre: &EntityType,
    dit: &str,
    projets: &[Uuid],
) -> Result<Option<NodeId>> {
    if est_un_symbole(genre) {
        let etiquette = genre.neo4j_label();
        return Ok(etat.code.symbole_nomme(db, etiquette, dit, projets));
    }
    if *genre != EntityType::File {
        return noeud_de(db, etat, genre, dit);
    }
    let fichiers = noeuds_de(db, etat, genre, dit, projets)?;
    Ok(match fichiers.as_slice() {
        [(fichier, _)] => Some(*fichier),
        _ => None,
    })
}

/// How many times an edge says that its entity was mentioned.
fn fois(db: &ObrainDB, arete: EdgeId) -> i64 {
    let lu = db.store().get_edge_property(arete, &PropertyKey::new(FOIS));
    lu.and_then(|v| v.as_int64()).unwrap_or(1)
}

/// What a conversation discussed, as an edge says it.
struct Dite {
    noeud: NodeId,
    genre: EntityType,
    /// What designates it: a path for a file, an identifier for the others.
    id: String,
    fois: i64,
    vue_le: Option<String>,
}

impl Dite {
    /// What it is called: a symbol by its name.
    fn nom(&self, db: &ObrainDB) -> String {
        let nom = est_un_symbole(&self.genre).then(|| texte(db, self.noeud, "name"));
        nom.flatten().unwrap_or_else(|| self.id.clone())
    }

    /// Whether it is a file or a symbol of this project.
    fn est_du_code_de(&self, db: &ObrainDB, etat: &Etat, projet: Uuid) -> bool {
        match est_un_symbole(&self.genre) {
            true => texte(db, self.noeud, "project_id") == Some(projet.to_string()),
            false => self.genre == EntityType::File && etat.code.est_d_un_de(&[projet], &self.id),
        }
    }
}

/// What a conversation discussed, the most mentioned first, then the greatest identifier.
fn dites_par(db: &ObrainDB, etat: &Etat, session: NodeId) -> Result<Vec<Dite>> {
    let mut dites = Vec::new();
    for (noeud, arete) in voisins(db, session, Direction::Outgoing, DISCUTE) {
        let Some((genre, id)) = entite_du_noeud(db, etat, noeud) else {
            bail!(
                "la conversation {session:?} a discuté de {noeud:?}, qu'aucun domaine ne sert \
                 (quarantaine) : la liste serait partielle, elle est refusée"
            );
        };
        let vue_le = db
            .store()
            .get_edge_property(arete, &PropertyKey::new(VUE_LE));
        dites.push(Dite {
            noeud,
            genre,
            id,
            fois: fois(db, arete),
            vue_le: vue_le.and_then(|v| v.as_str().map(str::to_string)),
        });
    }
    dites.sort_by(|a, b| (b.fois, &b.id).cmp(&(a.fois, &a.id)));
    Ok(dites)
}

/// The files that a conversation discussed.
pub(super) fn fichiers_dits(db: &ObrainDB, session: NodeId) -> BTreeSet<NodeId> {
    let dites = voisins(db, session, Direction::Outgoing, DISCUTE).into_iter();
    let est_un_fichier = |n: &NodeId| etiquette(db, *n).as_deref() == Some("File");
    dites.map(|(n, _)| n).filter(est_un_fichier).collect()
}

/// The files that these conversations discussed: the most mentioned first, then the greatest path.
pub(super) fn fichiers_discutes(
    db: &ObrainDB,
    etat: &Etat,
    sessions: &[NodeId],
) -> Result<Vec<TaskDiscussedFile>> {
    let mut comptes: HashMap<String, i64> = HashMap::new();
    for session in sessions {
        let dites = dites_par(db, etat, *session)?.into_iter();
        for dite in dites.filter(|d| d.genre == EntityType::File) {
            *comptes.entry(dite.id).or_default() += dite.fois;
        }
    }
    let mut fichiers: Vec<(i64, String)> = comptes.into_iter().map(|(f, n)| (n, f)).collect();
    fichiers.sort_unstable_by(|a, b| b.cmp(a));
    let dire = |(mention_count, file_path)| TaskDiscussedFile {
        file_path,
        mention_count,
    };
    Ok(fichiers.into_iter().map(dire).collect())
}

fn montrer(etat: &Etat, s: &ChatSessionNode) -> ChatGraphSession {
    let titre = s.title.clone().unwrap_or_else(|| "Untitled".to_string());
    let parent = etat.chat.origine(s.id).map(|(parent, _, _)| parent);
    ChatGraphSession {
        id: s.id.to_string(),
        title: titre,
        model: Some(s.model.clone()),
        message_count: s.message_count,
        total_cost_usd: s.total_cost_usd.unwrap_or(0.0),
        created_at: s.created_at.to_rfc3339(),
        parent_session_id: parent.map(|p| p.to_string()),
    }
}

/// The conversations that these come from, and those that were started from them.
fn famille(etat: &Etat, graines: &[Uuid]) -> HashSet<Uuid> {
    let mut famille = HashSet::new();
    let parent = |id: &Uuid| etat.chat.origine(*id).map(|(parent, _, _)| parent);
    let mut plus_haut: Vec<Uuid> = graines.to_vec();
    let mut plus_bas = plus_haut.clone();
    for _ in 0..GENERATIONS {
        plus_haut = plus_haut.iter().filter_map(parent).collect();
        let enfants = plus_bas.iter().flat_map(|id| etat.chat.lancees_par(*id));
        plus_bas = enfants.collect();
        famille.extend(plus_haut.iter().chain(&plus_bas));
    }
    famille
}

impl ObrainGraphStore {
    /// Links a conversation to what it says. How many it found.
    pub(super) async fn discuter(
        &self,
        session: Uuid,
        dites: &[(String, String)],
    ) -> Result<usize> {
        let genre = |(genre, dit): &(String, String)| Some((genre_discute(genre)?, dit.clone()));
        let dites: Vec<(EntityType, String)> = dites.iter().filter_map(genre).collect();
        if dites.is_empty() {
            return Ok(0);
        }
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let (noeud, cibles) = {
                let etat = w.index()?;
                let Some((s, noeud)) = etat.chat.session(session)? else {
                    return Ok(0);
                };
                let projets = projets_de(&etat, s);
                let trouver = |(genre, dit): &(EntityType, String)| {
                    noeud_dit(w.db, &etat, genre, dit, &projets).transpose()
                };
                let cibles = dites.iter().filter_map(trouver);
                (noeud, cibles.collect::<Result<Vec<NodeId>>>()?)
            };
            let tenues = voisins(w.db, noeud, Direction::Outgoing, DISCUTE);
            let mut tenues: HashMap<NodeId, EdgeId> = tenues.into_iter().collect();
            for cible in &cibles {
                let tenue = tenues.get(cible).copied();
                let deja = tenue.map_or(0, |arete| fois(w.db, arete));
                let maintenant = dire(Utc::now());
                let mut proprietes = vec![
                    (FOIS, Value::from(deja + 1)),
                    (VUE_LE, Value::from(maintenant.clone())),
                ];
                if tenue.is_none() {
                    proprietes.push(("first_mentioned_at", Value::from(maintenant)));
                }
                let arete = trace::tracer(w, noeud, *cible, DISCUTE, tenue, proprietes)?;
                tenues.insert(*cible, arete);
            }
            Ok(cibles.len())
        })
        .await
    }

    /// What a conversation discussed; for a project, the files and the symbols of this project alone.
    pub(super) async fn entites_discutees(
        &self,
        session: Uuid,
        projet: Option<Uuid>,
    ) -> Result<Vec<DiscussedEntity>> {
        self.lire_le_graphe_indexe(move |db, etat| {
            let Some((_, noeud)) = etat.chat.session(session)? else {
                return Ok(vec![]);
            };
            let mut dites = dites_par(db, etat, noeud)?;
            dites.retain(|d| projet.is_none_or(|p| d.est_du_code_de(db, etat, p)));
            let dire = |d: Dite| DiscussedEntity {
                entity_type: d.genre.neo4j_label().to_string(),
                entity_id: d.nom(db),
                mention_count: d.fois,
                file_path: est_un_symbole(&d.genre)
                    .then(|| texte(db, d.noeud, "file_path"))
                    .flatten(),
                last_mentioned_at: d.vue_le,
            };
            Ok(dites.into_iter().map(dire).collect())
        })
        .await
    }

    /// The files that change with those that the last conversations of a project discussed.
    pub(super) async fn changent_avec_les_discussions(
        &self,
        projet: Uuid,
        conversations: i64,
        limite: i64,
    ) -> Result<Vec<CoChanger>> {
        let conversations = usize::try_from(conversations).unwrap_or(0);
        self.lire_le_graphe_indexe(move |db, etat| {
            let dernieres = etat.projets.projet(projet).into_iter();
            let dernieres = dernieres.flat_map(|p| etat.chat.du_projet(&p.slug));
            let dernieres = dernieres.take(conversations);
            let fichiers = dernieres.flat_map(|(_, noeud)| fichiers_dits(db, noeud));
            let fichiers: BTreeSet<NodeId> = fichiers.collect();
            changent_avec(db, &fichiers, CO_CHANGEMENTS_MIN, limite)
        })
        .await
    }

    /// Reads all the messages again, for the bases older than these edges: how many conversations, how
    /// many entities they say, how many of them were found. Each run counts the mentions again.
    pub(super) async fn relire_les_discussions(&self) -> Result<(usize, usize, usize)> {
        let (mut relues, mut dites, mut trouvees) = (0, 0, 0);
        for session in self.sessions_dans_l_ordre()? {
            let messages = self.messages_de(session).await?;
            if messages.is_empty() {
                continue;
            }
            relues += 1;
            let siennes = entities_of_messages(&messages);
            dites += siennes.len();
            trouvees += self.discuter(session, &siennes).await?;
        }
        Ok((relues, dites, trouvees))
    }

    /// The last conversations of a project that discussed something, with their family, and what each
    /// discussed the most.
    pub(super) async fn vue_des_conversations(
        &self,
        projet: Uuid,
        limite: usize,
    ) -> Result<(Vec<ChatGraphSession>, Vec<ChatGraphDiscussed>)> {
        self.lire_le_graphe_indexe(move |db, etat| {
            let plus_recentes = |v: &mut Vec<(&ChatSessionNode, NodeId)>| {
                v.sort_by_key(|(s, _)| std::cmp::Reverse((s.updated_at, s.id)));
            };
            let discute = |(_, noeud): &(&ChatSessionNode, NodeId)| {
                !aretes_de_type(db, *noeud, Direction::Outgoing, DISCUTE).is_empty()
            };
            let siennes = etat.projets.projet(projet).into_iter();
            let siennes = siennes.flat_map(|p| etat.chat.du_projet(&p.slug));
            let mut montrees: Vec<_> = siennes.filter(discute).collect();
            plus_recentes(&mut montrees);
            montrees.truncate(limite);
            let graines: Vec<Uuid> = montrees.iter().map(|(s, _)| s.id).collect();
            let mut famille = famille(etat, &graines);
            famille.retain(|id| !graines.contains(id));
            let autres = famille.into_iter().map(|id| etat.chat.session(id));
            let autres = autres.filter_map(Result::transpose);
            let mut autres = autres.collect::<Result<Vec<_>>>()?;
            plus_recentes(&mut autres);
            montrees.extend(autres);
            // The family of a conversation is small: this only guards against a pathological chain.
            montrees.truncate(limite.saturating_mul(3));
            let mut discutees = Vec::new();
            for (s, noeud) in &montrees {
                let dites = dites_par(db, etat, *noeud)?.into_iter();
                discutees.extend(
                    dites
                        .take(DITES_PAR_CONVERSATION)
                        .map(|d| ChatGraphDiscussed {
                            session_id: s.id.to_string(),
                            entity_type: d.genre.neo4j_label().to_string(),
                            entity_id: d.id,
                            mention_count: d.fois,
                        }),
                );
            }
            let montrees = montrees.into_iter().map(|(s, _)| montrer(etat, s));
            Ok((montrees.collect(), discutees))
        })
        .await
    }
}
