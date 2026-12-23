//! What a feature graph includes, on obrain, and what is measured of it. The methods belong to
//! `FeatureGraphStore` (`featuregraph.rs`), which delegates here. Reference:
//! `src/neo4j/feature_graph.rs`.
//!
//! An entity is designated by its path for a file, by its name for a symbol. A symbol that moves stays
//! included. A graph can include several symbols of one name: they count as one when two graphs are
//! compared.

use std::collections::{BTreeMap, HashMap};

use anyhow::{anyhow, bail, Result};
use obrain_common::types::{EdgeId, NodeId, PropertyKey, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::{EntreeGraphe, INCLUT};
use crate::graph::features::{self, Border};
use crate::neo4j::models::*;
use crate::notes::EntityType;
use crate::obrain::code::{Lu, RELATIONS_DU_CODE};
use crate::obrain::entites::{etiquette, noeuds_de};
use crate::obrain::task::ecritures;
use crate::obrain::vues::{aretes_de_type, texte, voisins};
use crate::obrain::{etiquettes, trace, Ecriture, Etat, ObrainGraphStore, RapportOuverture};

pub(super) const ROLE: &str = "role";
/// On a graph: what it is to include, as long as its edges do not say it.
const COMMENCE: &str = "_contenu";

/// What a graph is to include: each node with its role.
pub(super) type Contenu = BTreeMap<NodeId, String>;

fn role(db: &ObrainDB, arete: EdgeId) -> Option<String> {
    let role = db.store().get_edge_property(arete, &PropertyKey::new(ROLE));
    role.and_then(|r| r.as_str().map(str::to_string))
}

// ============================================================================
// The content written whole
// ============================================================================

/// Makes the edges of a graph say what it is to include: in a write, or at open, where there is none.
pub(super) fn accorder(
    db: &ObrainDB,
    graphe: NodeId,
    contenu: &Contenu,
    mut w: Option<&mut Ecriture<'_>>,
) -> Result<()> {
    fn etape(w: &mut Option<&mut Ecriture<'_>>) -> Result<()> {
        w.as_deref_mut().map_or(Ok(()), Ecriture::etape)
    }
    let mut a_tracer: Vec<(NodeId, Option<EdgeId>, &String)> = Vec::new();
    let tenues: HashMap<NodeId, EdgeId> = voisins(db, graphe, Direction::Outgoing, INCLUT)
        .into_iter()
        .collect();
    for (entite, role_voulu) in contenu {
        let tenue = tenues.get(entite).copied();
        if tenue.and_then(|arete| role(db, arete)).as_ref() != Some(role_voulu) {
            a_tracer.push((*entite, tenue, role_voulu));
        }
    }
    for (entite, arete) in tenues {
        if !contenu.contains_key(&entite) {
            etape(&mut w)?;
            db.delete_edge(arete);
        }
    }
    for (entite, tenue, role) in a_tracer {
        if etiquettes::de(db, entite).is_none() {
            continue; // it is gone since it was found
        }
        let arete = match tenue {
            Some(arete) => arete,
            None => {
                etape(&mut w)?;
                db.create_edge(graphe, entite, INCLUT)
            }
        };
        etape(&mut w)?;
        let role = Value::from(role.clone());
        match w.as_deref_mut() {
            Some(w) => w.poser_arete(arete, ROLE, role),
            // hors-poser: at open, before any write; opening makes it durable
            None => db.set_edge_property(arete, ROLE, role),
        }
    }
    Ok(())
}

/// Gives a graph this content in the place of its own. Cut, it is finished at open ([`achever`]).
pub(super) fn remplacer(w: &mut Ecriture<'_>, graphe: NodeId, contenu: &Contenu) -> Result<()> {
    let mut par_role: BTreeMap<&String, Vec<u64>> = BTreeMap::new();
    for (entite, role) in contenu {
        par_role.entry(role).or_default().push(entite.as_u64());
    }
    let commence = serde_json::to_string(&par_role)?;
    ecritures(w, |w| {
        w.etape()?;
        w.poser(graphe, COMMENCE, Value::from(commence));
        accorder(w.db, graphe, contenu, Some(w))?;
        w.etape()?;
        w.db.remove_node_property(graphe, COMMENCE);
        Ok(())
    })
}

/// At open: finishes the content that this graph says it is to have.
pub(super) fn achever(db: &ObrainDB, graphe: NodeId, rapport: &mut RapportOuverture) {
    let Some(commence) = texte(db, graphe, COMMENCE) else {
        return;
    };
    let par_role = serde_json::from_str::<BTreeMap<String, Vec<u64>>>(&commence);
    let fini = par_role.map_err(anyhow::Error::from).and_then(|par_role| {
        let des_roles = par_role.into_iter().flat_map(|(role, entites)| {
            let avec_role = move |n| (NodeId::new(n), role.clone());
            entites.into_iter().map(avec_role)
        });
        accorder(db, graphe, &des_roles.collect(), None)
    });
    match fini {
        Ok(()) => {
            db.remove_node_property(graphe, COMMENCE);
            rapport.mises_a_jour_achevees += 1;
        }
        Err(e) => rapport.en_quarantaine.push(format!(
            "nœud {graphe:?} : `{COMMENCE}` illisible ({e}), le graphe garde ce qu'il inclut"
        )),
    }
}

// ============================================================================
// What is read
// ============================================================================

/// An entity that a graph includes.
struct Inclus {
    noeud: NodeId,
    genre: String,
    /// What designates it: see the module header.
    id: String,
    role: Option<String>,
}

/// What a graph includes, by kind, then by what designates it.
fn inclus_par(db: &ObrainDB, graphe: NodeId) -> Vec<Inclus> {
    let decrire = |(noeud, arete)| {
        let cles = ["path", "name", "id"].into_iter();
        Inclus {
            noeud,
            genre: etiquette(db, noeud).unwrap_or_default(),
            id: cles
                .filter_map(|c| texte(db, noeud, c))
                .next()
                .unwrap_or_default(),
            role: role(db, arete),
        }
    };
    let voisins = voisins(db, graphe, Direction::Outgoing, INCLUT);
    let mut inclus: Vec<Inclus> = voisins.into_iter().map(decrire).collect();
    inclus.sort_by(|a, b| (&a.genre, &a.id, a.noeud).cmp(&(&b.genre, &b.id, b.noeud)));
    inclus
}

/// An entity as it is shown; `premier` is the highest rank of the graph.
fn montrer(db: &ObrainDB, inclus: &Inclus, premier: f64) -> FeatureGraphEntity {
    let lu = Lu::de(db, inclus.noeud);
    let nom = lu.texte("name").or_else(|| lu.texte("path"));
    let visibilite = lu.non_vide("visibility");
    let visibilite = visibilite.and_then(|v| normalize_visibility(&v));
    let signature = nom.as_deref().and_then(|nom| match inclus.genre.as_str() {
        "Function" => Some(build_function_signature(
            nom,
            visibilite.as_deref(),
            lu.vrai("is_async"),
            lu.vrai("is_unsafe"),
            lu.non_vide("params").as_deref(),
            lu.non_vide("return_type").as_deref(),
        )),
        genre @ ("Struct" | "Trait" | "Enum") => Some(build_type_signature(
            &genre.to_lowercase(),
            nom,
            visibilite.as_deref(),
        )),
        _ => None,
    });
    let rang = lu.mesure("pagerank").filter(|_| premier > 0.0);
    FeatureGraphEntity {
        entity_type: inclus.genre.clone(),
        entity_id: inclus.id.clone(),
        name: nom,
        role: inclus.role.clone(),
        importance_score: rang.map(|rang| rang / premier),
        file_path: lu.non_vide("file_path").or_else(|| lu.non_vide("path")),
        docstring: lu
            .texte("docstring")
            .and_then(|d| clean_entity_docstring(&d)),
        signature,
        line_start: lu.ligne("line_start"),
        visibility: visibilite,
    }
}

/// A graph with what it includes and what links it, and the edges that lead out of it or into it.
fn detailler(db: &ObrainDB, e: &EntreeGraphe) -> (FeatureGraphDetail, Border) {
    let inclus = inclus_par(db, e.noeud);
    let par_noeud: HashMap<NodeId, &Inclus> = inclus.iter().map(|i| (i.noeud, i)).collect();
    let (mut relations, mut border) = (Vec::new(), Border::default());
    for de in &inclus {
        for relation in RELATIONS_DU_CODE {
            for (noeud, _) in voisins(db, de.noeud, Direction::Outgoing, relation) {
                match par_noeud.get(&noeud) {
                    Some(vers) if noeud != de.noeud => relations.push(FeatureGraphRelation {
                        source_type: de.genre.clone(),
                        source_id: de.id.clone(),
                        target_type: vers.genre.clone(),
                        target_id: vers.id.clone(),
                        relation_type: relation.to_string(),
                    }),
                    Some(_) => {}
                    None => border.cross(de.id.clone(), true),
                }
            }
            for (noeud, _) in voisins(db, de.noeud, Direction::Incoming, relation) {
                if !par_noeud.contains_key(&noeud) {
                    border.cross(de.id.clone(), false);
                }
            }
        }
    }
    let rangs = inclus
        .iter()
        .map(|i| Lu::de(db, i.noeud).mesure("pagerank"));
    let premier = rangs.flatten().fold(0.0, f64::max);
    let detail = FeatureGraphDetail {
        graph: e.graphe.clone(),
        entities: inclus.iter().map(|i| montrer(db, i, premier)).collect(),
        relations,
    };
    (detail, border)
}

/// The node of the code that each of these designates, for a graph of this project.
fn designees(
    db: &ObrainDB,
    etat: &Etat,
    genre: &EntityType,
    id: &str,
    projet: Option<Uuid>,
) -> Result<Vec<NodeId>> {
    if *genre == EntityType::File {
        let projets: Vec<Uuid> = projet.into_iter().collect();
        let fichiers = noeuds_de(db, etat, genre, id, &projets)?;
        return Ok(fichiers.into_iter().map(|(noeud, _)| noeud).collect());
    }
    Ok(etat
        .code
        .symboles_nommes(db, genre.neo4j_label(), id, projet))
}

/// The kinds of entity that a graph can be given.
fn genre_dit(genre: &str) -> Option<EntityType> {
    let genre = genre.to_lowercase().parse().ok()?;
    let admis = matches!(
        genre,
        EntityType::File
            | EntityType::Function
            | EntityType::Struct
            | EntityType::Trait
            | EntityType::Enum
    );
    admis.then_some(genre)
}

impl ObrainGraphStore {
    /// Includes what this designates; all the symbols of a name, in the project when one is given. A
    /// role replaces the one there was; none leaves it.
    pub(super) async fn inclure(
        &self,
        graphe: Uuid,
        genre: &str,
        id: &str,
        role: Option<&str>,
        projet: Option<Uuid>,
    ) -> Result<()> {
        let genre = genre_dit(genre)
            .ok_or_else(|| anyhow!("Unsupported entity type for feature graph: {genre}"))?;
        let (id, role) = (id.to_string(), role.map(str::to_string));
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let (noeud, entites) = {
                let etat = w.index()?;
                let noeud = etat.graphes.noeud_de(graphe).ok_or_else(|| {
                    anyhow!("graphe de fonctionnalités {graphe} introuvable : rien n'est ajouté")
                })?;
                (noeud, designees(w.db, &etat, &genre, &id, projet)?)
            };
            if entites.is_empty() {
                bail!("{genre} « {id} » introuvable : rien n'est ajouté au graphe {graphe}");
            }
            let tenues: HashMap<NodeId, EdgeId> = voisins(w.db, noeud, Direction::Outgoing, INCLUT)
                .into_iter()
                .collect();
            for entite in entites {
                let tenue = tenues.get(&entite).copied();
                let role = role.clone().map(|role| (ROLE, Value::from(role)));
                if tenue.is_none() || role.is_some() {
                    trace::tracer(w, noeud, entite, INCLUT, tenue, role.into_iter().collect())?;
                }
            }
            Self::dater_le_graphe(w, noeud)
        })
        .await
    }

    /// Takes out what this designates. `false` when the graph includes no such thing.
    pub(super) async fn ne_plus_inclure(
        &self,
        graphe: Uuid,
        genre: &str,
        id: &str,
    ) -> Result<bool> {
        let genre = genre_dit(genre).ok_or_else(|| anyhow!("Unsupported entity type: {genre}"))?;
        let id = id.to_string();
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let noeud = w.index()?.graphes.noeud_de(graphe);
            let est_designee = |entite: NodeId| {
                let cle = genre.match_property();
                let cle = if cle == "path" { cle } else { "name" };
                etiquette(w.db, entite).as_deref() == Some(genre.neo4j_label())
                    && texte(w.db, entite, cle).is_some_and(|nom| {
                        let fin = nom.strip_suffix(id.as_str());
                        let par_sa_fin = cle == "path" && !id.starts_with('/');
                        nom == id || par_sa_fin && fin.is_some_and(|debut| debut.ends_with('/'))
                    })
            };
            let aretes = noeud.map(|n| aretes_de_type(w.db, n, Direction::Outgoing, INCLUT));
            let mut aretes = aretes.unwrap_or_default();
            aretes.retain(|(entite, _)| est_designee(*entite));
            for (_, arete) in &aretes {
                w.etape()?;
                super::super::note::supprimer_arete(w, *arete, "remove_entity_from_feature_graph")?;
            }
            Ok(!aretes.is_empty())
        })
        .await
    }

    pub(super) async fn detail_du_graphe(&self, id: Uuid) -> Result<Option<FeatureGraphDetail>> {
        self.lire_le_graphe_indexe(move |db, etat| {
            let e = etat.graphes.par_id.get(&id);
            Ok(e.map(|e| detailler(db, e).0))
        })
        .await
    }

    pub(super) async fn statistiques_du_graphe(
        &self,
        id: Uuid,
    ) -> Result<Option<FeatureGraphStatistics>> {
        self.lire_le_graphe_indexe(move |db, etat| {
            let e = etat.graphes.par_id.get(&id);
            Ok(e.map(|e| {
                let (detail, border) = detailler(db, e);
                features::statistics(detail, border)
            }))
        })
        .await
    }

    pub(super) async fn comparer_les_graphes(
        &self,
        a: Uuid,
        b: Uuid,
    ) -> Result<Option<FeatureGraphComparison>> {
        self.lire_le_graphe_indexe(move |db, etat| {
            let detail = |id| Some(detailler(db, etat.graphes.par_id.get(&id)?).0);
            let (Some(a), Some(b)) = (detail(a), detail(b)) else {
                return Ok(None);
            };
            Ok(Some(features::comparison(&a, &b)))
        })
        .await
    }

    pub(super) async fn graphes_proches(
        &self,
        id: Uuid,
        au_moins: f64,
    ) -> Result<Vec<FeatureGraphOverlap>> {
        self.lire_le_graphe_indexe(move |db, etat| {
            let Some(reference) = etat.graphes.par_id.get(&id) else {
                return Ok(Vec::new());
            };
            // What designates the entities is all that is compared.
            let designer = |e: &EntreeGraphe| FeatureGraphDetail {
                graph: e.graphe.clone(),
                entities: inclus_par(db, e.noeud)
                    .into_iter()
                    .map(|i| FeatureGraphEntity {
                        entity_type: i.genre,
                        entity_id: i.id,
                        ..Default::default()
                    })
                    .collect(),
                relations: Vec::new(),
            };
            let autres = etat.graphes.listes(Some(reference.graphe.project_id));
            let autres: Vec<_> = autres.into_iter().map(designer).collect();
            Ok(features::overlaps(&designer(reference), &autres, au_moins))
        })
        .await
    }
}
