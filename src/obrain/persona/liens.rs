//! What a persona is linked to, on obrain. The methods belong to `PersonaStore` and `AnalyticsStore`
//! (`persona.rs`, `analytics.rs`), which delegate here. Reference: `src/neo4j/persona.rs`.
//!
//! # How the other end is named
//!
//! - A file by its path, or by the end of its path: of several, one of the project of the persona, then
//!   the one nearest to the root.
//! - A function by its identifier, or by its name: then every function of this name in the project of
//!   the persona.
//! - The others by their identifier.
//!
//! # Rules
//!
//! - **One edge per pair**, written whole ([`trace::tracer`]). A persona has one scope: a new one takes the
//!   place of the old one ([`trace::remplacer`]).
//! - **What is not there refuses**: a link to draw needs its two ends. A link to remove that is not
//!   there is removed.
//! - **Nothing partial.** A persona linked to what opening could not read refuses to list its links.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, HashMap, VecDeque};

use anyhow::{anyhow, bail, Result};
use obrain_common::types::{EdgeId, NodeId, PropertyKey, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::recherche::fichiers_sus;
use super::{EntreePersona, ETEND, MAITRISE, PORTEE, SAIT, SUIT, UTILISE};
use crate::neo4j::models::{
    Knows, PersonaSubgraph, PersonaSubgraphStats, PersonaWeightedRelation, PERSONA_RELATION_NAME,
};
use crate::neo4j::Missing;
use crate::notes::EntityType;
use crate::obrain::code::changements::changent_avec;
use crate::obrain::entites::{entite_du_noeud, etiquette, noeud_de, noeuds_de};
use crate::obrain::vues::{aretes_de_type, texte, voisins};
use crate::obrain::{trace, Ecriture, Etat, ObrainGraphStore};

/// How far up a persona inherits.
const PROFONDEUR_HERITAGE: usize = 10;

/// The weight that a link is given.
#[derive(Clone, Copy)]
pub(super) enum Poids {
    /// This one, whatever it was.
    Vaut(f64),
    /// This one, or the one there was when it is higher.
    AuMoins(f64),
}

/// A link of a persona, as it is asked for.
pub(super) struct Lien {
    pub(super) relation: &'static str,
    pub(super) genre: EntityType,
    pub(super) id: String,
    pub(super) poids: Option<Poids>,
    /// Who draws it, when it is not someone.
    pub(super) origine: Option<&'static str>,
}

impl Lien {
    pub(super) fn vers(relation: &'static str, genre: EntityType, id: impl ToString) -> Self {
        Self {
            relation,
            genre,
            id: id.to_string(),
            poids: None,
            origine: None,
        }
    }

    pub(super) fn de_poids(self, poids: Poids) -> Self {
        Self {
            poids: Some(poids),
            ..self
        }
    }

    pub(super) fn trace_par(self, origine: &'static str) -> Self {
        Self {
            origine: Some(origine),
            ..self
        }
    }
}

/// The weight of an edge; `None` for one that has none.
pub(super) fn poids(db: &ObrainDB, arete: EdgeId) -> Option<f64> {
    let poids = db
        .store()
        .get_edge_property(arete, &PropertyKey::new("weight"))?;
    let entier = || poids.as_int64().map(|p| p as f64);
    poids.as_float64().or_else(entier)
}

/// The nodes that a link names, for a persona of this project.
fn designes(db: &ObrainDB, etat: &Etat, projet: Option<Uuid>, lien: &Lien) -> Result<Vec<NodeId>> {
    let id = &lien.id;
    if lien.genre == EntityType::File {
        let projets: Vec<Uuid> = projet.into_iter().collect();
        let fichiers = noeuds_de(db, etat, &lien.genre, id, &projets)?.into_iter();
        let du_plus_haut = fichiers.min_by_key(|(_, chemin)| (chemin.len(), chemin.clone()));
        return Ok(du_plus_haut.map(|(noeud, _)| noeud).into_iter().collect());
    }
    if let Some(noeud) = noeud_de(db, etat, &lien.genre, id)? {
        return Ok(vec![noeud]);
    }
    Ok(match lien.genre {
        EntityType::Function => etat.code.symboles_nommes(db, "Function", id, projet),
        _ => Vec::new(),
    })
}

/// Whether this is what a link names, by what the node says of itself: what opening could not read is
/// named as well.
fn est_designe(db: &ObrainDB, noeud: NodeId, genre: &EntityType, id: &str) -> bool {
    let dit = |cle: &str| texte(db, noeud, cle);
    etiquette(db, noeud).as_deref() == Some(genre.neo4j_label())
        && match genre {
            EntityType::File => dit("path").is_some_and(|chemin| {
                let debut = chemin.strip_suffix(id).filter(|_| !id.starts_with('/'));
                chemin == id || debut.is_some_and(|debut| debut.ends_with('/'))
            }),
            EntityType::Function => {
                dit("id").as_deref() == Some(id) || dit("name").as_deref() == Some(id)
            }
            _ => dit("id").as_deref() == Some(id),
        }
}

/// Draws the links from a persona to these nodes, or gives those that are there their new weight.
pub(super) fn tracer(
    w: &mut Ecriture<'_>,
    persona: NodeId,
    cibles: &[NodeId],
    lien: &Lien,
) -> Result<()> {
    let tenues: BTreeMap<NodeId, EdgeId> =
        voisins(w.db, persona, Direction::Outgoing, lien.relation)
            .into_iter()
            .collect();
    for cible in cibles {
        let tenue = tenues.get(cible).copied();
        let actuel = tenue.and_then(|arete| poids(w.db, arete));
        let nouveau = lien.poids.map(|p| match p {
            Poids::Vaut(p) => p,
            Poids::AuMoins(p) => actuel.map_or(p, |actuel| actuel.max(p)),
        });
        if tenue.is_some() && nouveau == actuel {
            continue;
        }
        let origine = lien.origine.filter(|_| tenue.is_none());
        let poids = nouveau.map(|p| ("weight", Value::from(p)));
        let origine = origine.map(|o| ("source", Value::from(o)));
        let proprietes = poids.into_iter().chain(origine).collect();
        trace::tracer(w, persona, *cible, lien.relation, tenue, proprietes)?;
    }
    Ok(())
}

fn relation(genre: &str, id: String, poids: f64) -> PersonaWeightedRelation {
    PersonaWeightedRelation {
        entity_type: genre.to_string(),
        entity_id: id,
        weight: poids,
        ..Default::default()
    }
}

/// The same, with how one calls what it is linked to.
fn nommee(
    db: &ObrainDB,
    genre: &EntityType,
    noeud: NodeId,
    id: String,
    poids: f64,
) -> PersonaWeightedRelation {
    let (nom, precision) = match genre {
        EntityType::Note => (Some("content"), Some("note_type")),
        EntityType::Decision => (Some("description"), Some("chosen_option")),
        EntityType::Skill => (Some("name"), Some("status")),
        EntityType::Protocol => (Some("name"), None),
        // Its identifier says it.
        _ => (None, None),
    };
    let dit = |cle: Option<&str>| texte(db, noeud, cle?).filter(|dit| !dit.is_empty());
    let nom = dit(nom).map(|nom| match nom.char_indices().nth(PERSONA_RELATION_NAME) {
        Some((fin, _)) => nom[..fin].to_string(),
        None => nom,
    });
    PersonaWeightedRelation {
        name: nom,
        detail: dit(precision),
        ..relation(&genre.to_string(), id, poids)
    }
}

/// What a persona is linked to by this relation, each with the weight of its link (1.0 for one that has
/// none). `Err` for what no domain serves: the list would be short of it.
fn lies(
    db: &ObrainDB,
    etat: &Etat,
    persona: NodeId,
    par: &str,
) -> Result<Vec<(NodeId, EntityType, String, f64)>> {
    let voisins = voisins(db, persona, Direction::Outgoing, par);
    let decrire = |(noeud, arete)| {
        let (genre, id) = entite_du_noeud(db, etat, noeud).ok_or_else(|| {
            anyhow!(
                "la persona {persona:?} est liée ({par}) à {noeud:?}, qu'aucun domaine ne sert \
                 (quarantaine) : son sous-graphe serait partiel, il est refusé"
            )
        })?;
        Ok((noeud, genre, id, poids(db, arete).unwrap_or(1.0)))
    };
    voisins.into_iter().map(decrire).collect()
}

/// Those that this persona extends, up to [`PROFONDEUR_HERITAGE`] times removed: the nearest first, then
/// by identifier.
fn ancetres(db: &ObrainDB, etat: &Etat, e: &EntreePersona) -> Result<Vec<Uuid>> {
    let mut distances: BTreeMap<Uuid, usize> = BTreeMap::new();
    let mut front = VecDeque::from([(e.noeud, 0)]);
    while let Some((noeud, distance)) = front.pop_front() {
        if distance == PROFONDEUR_HERITAGE {
            continue;
        }
        for (parent, _) in aretes_de_type(db, noeud, Direction::Outgoing, ETEND) {
            let id = etat.personas.du_noeud(db, parent)?.persona.id;
            if let Entry::Vacant(nouvelle) = distances.entry(id) {
                nouvelle.insert(distance + 1);
                front.push_back((parent, distance + 1));
            }
        }
    }
    let mut ancetres: Vec<(usize, Uuid)> = distances.into_iter().map(|(id, d)| (d, id)).collect();
    ancetres.sort_unstable();
    Ok(ancetres.into_iter().map(|(_, id)| id).collect())
}

/// All that a persona is linked to, for its context: of the notes and the decisions, the current ones.
fn sous_graphe(db: &ObrainDB, etat: &Etat, e: &EntreePersona) -> Result<PersonaSubgraph> {
    let ponderes = |par: &str, garde: &dyn Fn(&EntityType, &str) -> bool| {
        let mut lies = lies(db, etat, e.noeud, par)?;
        lies.retain(|(_, genre, id, _)| garde(genre, id));
        // The heaviest first, then the greatest identifier.
        lies.sort_by(|a, b| b.3.total_cmp(&a.3).then_with(|| b.2.cmp(&a.2)));
        Ok::<_, anyhow::Error>(lies)
    };
    let est_courante = |genre: &EntityType, id: &str| {
        let id = id.parse().unwrap_or_default();
        match genre {
            EntityType::Note => etat.notes.est_courante(id),
            _ => etat.decisions.est_courante(id),
        }
    };
    let (sues, utilisees) = (
        ponderes(SAIT, &|_, _| true)?,
        ponderes(UTILISE, &est_courante)?,
    );
    let de_genre = |lies: &[(NodeId, EntityType, String, f64)], genre: EntityType| {
        let du_genre = lies.iter().filter(|(_, g, ..)| *g == genre);
        let decrire = |(noeud, _, id, poids): &(NodeId, _, String, f64)| {
            nommee(db, &genre, *noeud, id.clone(), *poids)
        };
        du_genre.map(decrire).collect::<Vec<_>>()
    };
    let par_nom = |par: &str| {
        let mut lies = lies(db, etat, e.noeud, par)?;
        lies.sort_by_cached_key(|(noeud, _, id, _)| (texte(db, *noeud, "name"), id.clone()));
        let decrire =
            |(noeud, genre, id, _): (_, EntityType, _, _)| nommee(db, &genre, noeud, id, 1.0);
        Ok::<_, anyhow::Error>(lies.into_iter().map(decrire).collect::<Vec<_>>())
    };
    let (skills, protocols) = (par_nom(MAITRISE)?, par_nom(SUIT)?);
    let graphes = lies(db, etat, e.noeud, PORTEE)?.into_iter();
    let feature_graph_id = graphes.filter_map(|(_, _, id, _)| id.parse().ok()).min();

    let personas = |ids: Vec<Uuid>| {
        let nom = |id| {
            etat.personas
                .par_id
                .get(&id)
                .map(|e| e.persona.name.clone())
        };
        let decrire = |id: Uuid| PersonaWeightedRelation {
            name: nom(id),
            ..relation("persona", id.to_string(), 1.0)
        };
        ids.into_iter().map(decrire).collect::<Vec<_>>()
    };
    let enfants = voisins(db, e.noeud, Direction::Incoming, ETEND).into_iter();
    let enfants = enfants.map(|(n, _)| Ok(etat.personas.du_noeud(db, n)?.persona.id));
    let mut enfants = enfants.collect::<Result<Vec<Uuid>>>()?;
    enfants.sort_unstable();

    let files = de_genre(&sues, EntityType::File);
    let functions = de_genre(&sues, EntityType::Function);
    let notes = de_genre(&utilisees, EntityType::Note);
    let decisions = de_genre(&utilisees, EntityType::Decision);
    let listes = [&files, &functions, &notes, &decisions, &skills, &protocols];
    let total_entities =
        listes.iter().map(|l| l.len()).sum::<usize>() + usize::from(feature_graph_id.is_some());
    Ok(PersonaSubgraph {
        persona_id: e.persona.id,
        persona_name: e.persona.name.clone(),
        files,
        functions,
        notes,
        decisions,
        skills,
        protocols,
        feature_graph_id,
        parents: personas(ancetres(db, etat, e)?),
        children: personas(enfants),
        stats: PersonaSubgraphStats {
            total_entities,
            coverage_score: 0.0,
            freshness: 0.0,
        },
    })
}

impl ObrainGraphStore {
    /// A persona that is there, for a write.
    fn persona_tenue(etat: &Etat, id: Uuid) -> Result<&EntreePersona> {
        let e = etat.personas.par_id.get(&id);
        Ok(e.ok_or_else(|| Missing::new("Persona", id))?)
    }

    pub(super) async fn lier_la_persona(&self, persona: Uuid, lien: Lien) -> Result<()> {
        if let Some(Poids::Vaut(p) | Poids::AuMoins(p)) = lien.poids {
            if !p.is_finite() {
                bail!("poids non fini ({p}) refusé : les listes sont triées dessus");
            }
        }
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let (noeud, cibles) = {
                let etat = w.index()?;
                let e = Self::persona_tenue(&etat, persona)?;
                (e.noeud, designes(w.db, &etat, e.persona.project_id, &lien)?)
            };
            if cibles.is_empty() {
                bail!(Missing::new(lien.genre.neo4j_label(), &lien.id));
            }
            tracer(w, noeud, &cibles, &lien)
        })
        .await
    }

    pub(super) async fn delier_la_persona(&self, persona: Uuid, lien: Lien) -> Result<()> {
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let noeud = w.index()?.personas.noeud_de(persona);
            let aretes = noeud.map(|n| aretes_de_type(w.db, n, Direction::Outgoing, lien.relation));
            for (cible, arete) in aretes.unwrap_or_default() {
                if est_designe(w.db, cible, &lien.genre, &lien.id) {
                    w.etape()?;
                    super::super::note::supprimer_arete(w, arete, "remove_persona_*")?;
                }
            }
            Ok(())
        })
        .await
    }

    /// Gives a persona this scope, in the place of the one it had; none for `None`.
    pub(super) async fn cadrer_la_persona(
        &self,
        persona: Uuid,
        graphe: Option<Uuid>,
    ) -> Result<()> {
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let (noeud, cible) = {
                let etat = w.index()?;
                let noeud = match graphe {
                    None => etat.personas.noeud_de(persona),
                    Some(_) => Some(Self::persona_tenue(&etat, persona)?.noeud),
                };
                let cible = graphe.map(|id| {
                    let graphe = noeud_de(w.db, &etat, &EntityType::FeatureGraph, &id.to_string())?;
                    Ok::<_, anyhow::Error>(graphe.ok_or_else(|| Missing::new("Feature graph", id))?)
                });
                (noeud, cible.transpose()?)
            };
            let Some(noeud) = noeud else {
                return Ok(());
            };
            if let Some(cible) = cible {
                return trace::remplacer(w, noeud, cible, PORTEE);
            }
            for (_, arete) in aretes_de_type(w.db, noeud, Direction::Outgoing, PORTEE) {
                w.etape()?;
                super::super::note::supprimer_arete(w, arete, "remove_persona_feature_graph")?;
            }
            Ok(())
        })
        .await
    }

    /// Makes a persona inherit from another.
    pub(super) async fn etendre_une_persona(&self, enfant: Uuid, parent: Uuid) -> Result<()> {
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let (de, vers) = {
                let etat = w.index()?;
                let noeud = |id| Self::persona_tenue(&etat, id).map(|e| e.noeud);
                (noeud(enfant)?, noeud(parent)?)
            };
            let tenues = voisins(w.db, de, Direction::Outgoing, ETEND);
            if tenues.iter().all(|(n, _)| *n != vers) {
                trace::tracer(w, de, vers, ETEND, None, Vec::new())?;
            }
            Ok(())
        })
        .await
    }

    pub(super) async fn ne_plus_etendre(&self, enfant: Uuid, parent: Uuid) -> Result<()> {
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let noeud = w.index()?.personas.noeud_de(enfant);
            let aretes = noeud.map(|n| aretes_de_type(w.db, n, Direction::Outgoing, ETEND));
            for (cible, arete) in aretes.unwrap_or_default() {
                if texte(w.db, cible, "id") == Some(parent.to_string()) {
                    w.etape()?;
                    super::super::note::supprimer_arete(w, arete, "remove_persona_extends")?;
                }
            }
            Ok(())
        })
        .await
    }

    pub(super) async fn sous_graphe_de_la_persona(&self, id: Uuid) -> Result<PersonaSubgraph> {
        self.lire_le_graphe_indexe(move |db, etat| {
            let e = etat.personas.par_id.get(&id);
            let e = e.ok_or_else(|| Missing::new("Persona", id))?;
            sous_graphe(db, etat, e)
        })
        .await
    }

    pub(super) async fn ce_que_les_personas_savent(
        &self,
        personas: &[Uuid],
    ) -> Result<HashMap<Uuid, Knows>> {
        let personas = personas.to_vec();
        self.lire_le_graphe_indexe(move |db, etat| {
            let celles = personas
                .iter()
                .filter_map(|id| etat.personas.par_id.get(id));
            let savoir = |e: &EntreePersona| {
                let sues = fichiers_sus(db, e.noeud).into_iter();
                let sues = sues
                    .filter_map(|(n, poids)| Some((poids.unwrap_or(1.0), texte(db, n, "path")?)));
                let mut sues: Vec<(f64, String)> = sues.collect();
                sues.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
                let files = sues.len();
                sues.truncate(3);
                let skills = aretes_de_type(db, e.noeud, Direction::Outgoing, MAITRISE).len();
                let first_files = sues.into_iter().map(|(_, chemin)| chemin).collect();
                (
                    e.persona.id,
                    Knows {
                        files,
                        first_files,
                        skills,
                    },
                )
            };
            Ok(celles.map(savoir).collect())
        })
        .await
    }

    /// Links a persona to a file met in passing, by a weight of at least this one, then to those that
    /// change the most with it.
    pub(in crate::obrain) async fn etendre_au_fichier(
        &self,
        persona: Uuid,
        fichier: &str,
        poids: f64,
    ) -> Result<()> {
        let lien = Lien::vers(SAIT, EntityType::File, fichier)
            .de_poids(Poids::AuMoins(poids))
            .trace_par("auto-grow");
        self.lier_la_persona(persona, lien).await?;
        self.etendre_par_les_changements(persona, fichier, poids)
            .await?;
        Ok(())
    }

    /// Links a persona to the files that change the most with this one, by a part of this weight. How
    /// many there are.
    pub(in crate::obrain) async fn etendre_par_les_changements(
        &self,
        persona: Uuid,
        fichier: &str,
        poids: f64,
    ) -> Result<usize> {
        const PART: f64 = 0.4;
        const FOIS_AU_MOINS: i64 = 3;
        const FICHIERS_AU_PLUS: i64 = 5;
        let fichier = fichier.to_string();
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let lien = Lien::vers(SAIT, EntityType::File, &fichier)
                .de_poids(Poids::AuMoins(poids * PART))
                .trace_par("co-change");
            let (noeud, cibles) = {
                let etat = w.index()?;
                let Some(e) = etat.personas.par_id.get(&persona) else {
                    return Ok(0);
                };
                let depart = designes(w.db, &etat, e.persona.project_id, &lien)?;
                let depart = depart.into_iter().collect();
                let forts = changent_avec(w.db, &depart, FOIS_AU_MOINS, FICHIERS_AU_PLUS)?;
                let noeuds = forts.iter().filter_map(|f| etat.code.noeud_de(&f.path));
                (e.noeud, noeuds.collect::<Vec<_>>())
            };
            tracer(w, noeud, &cibles, &lien)?;
            Ok(cibles.len())
        })
        .await
    }
}
