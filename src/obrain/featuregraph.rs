//! `FeatureGraphStore` on obrain: the feature graphs. Reference: `src/neo4j/feature_graph.rs`.
//!
//! - this file: the node of a graph, its index, its life;
//! - `contenu.rs`: what a graph includes, and what is measured of it;
//! - `construction.rs`: the graphs built from the calls of the code (`code/fonctionnalite.rs` walks).
//!
//! # Layout (the Neo4j one)
//!
//! `(:FeatureGraph {id, name, description, project_id, created_at, updated_at, entry_function,
//! build_depth, include_relations, filter_community})-[:BELONGS_TO]->(:Project)`, and
//! `-[:INCLUDES_ENTITY {role}]->` a file, a function, a struct, a trait or an enum. An absent description,
//! function or list of relations is stored `""`, an absent depth `0`. The edges are read from the engine:
//! the index holds the nodes.
//!
//! # Atomicity
//!
//! - A graph is a draft until the last edge of what it includes: cut, it is deleted at open.
//! - What a graph includes is replaced whole, or finished at open ([`contenu::remplacer`]); one entity
//!   is added whole ([`trace::tracer`]).
//! - A deletion is marked first: cut, it is finished at open. The scopes of the personas go with it.
//!
//! # Differences with the Neo4j adapter
//!
//! - An id already taken is refused.
//! - A file is added to a graph by its path or by the end of its path (`entites.rs`), by its path alone
//!   on Neo4j.
//! - A node with a date that does not read is quarantined at open; Neo4j reads it as "now".
//! - The graphs are listed by the instant of their last change. Neo4j compares the texts, which do not
//!   order as the instants when their fractions differ in length.

use std::collections::{BTreeSet, HashMap, HashSet};

use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use obrain_common::types::{NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use self::contenu::Contenu;
use super::task::{detacher, ecritures, supprimer_a_l_ouverture};
use super::vues::degre;
use super::{etiquettes, trace, Ecriture, ObrainGraphStore, RapportOuverture};
use crate::neo4j::models::{
    FeatureGraphComparison, FeatureGraphDetail, FeatureGraphNode, FeatureGraphOverlap,
    FeatureGraphSort, FeatureGraphStatistics, FeatureGraphsWanted,
};
use crate::neo4j::traits::FeatureGraphStore;
use crate::neo4j::Missing;

mod construction;
mod contenu;

pub(super) const LABEL: &str = "FeatureGraph";
const BROUILLON: &str = "_brouillon";
/// The deletion marker: a node that still carries it at open has its deletion finished there.
const SUPPRESSION: &str = "_suppression";
const APPARTIENT: &str = "BELONGS_TO";
pub(super) const INCLUT: &str = "INCLUDES_ENTITY";
/// The role of a file that is in a graph for what it holds.
const SOUTIEN: &str = "support";

/// The properties a creation writes, in the order it writes them: those of
/// Neo4j's `CREATE`, with its conventions for the absent values.
fn proprietes_de_creation(g: &FeatureGraphNode) -> Vec<(&'static str, Value)> {
    let mut proprietes = vec![
        ("id", Value::from(g.id.to_string())),
        ("name", Value::from(g.name.clone())),
        (
            "description",
            Value::from(g.description.clone().unwrap_or_default()),
        ),
        ("project_id", Value::from(g.project_id.to_string())),
        ("created_at", Value::from(g.created_at.to_rfc3339())),
        ("updated_at", Value::from(g.updated_at.to_rfc3339())),
        (
            "entry_function",
            Value::from(g.entry_function.clone().unwrap_or_default()),
        ),
        (
            "build_depth",
            Value::from(g.build_depth.map(i64::from).unwrap_or(0)),
        ),
        (
            "include_relations",
            Value::from(
                g.include_relations
                    .as_ref()
                    .map(|r| serde_json::to_string(r).unwrap_or_default())
                    .unwrap_or_default(),
            ),
        ),
    ];
    let bornee = g.filter_community.map(Value::from);
    proprietes.extend(bornee.map(|bornee| ("filter_community", bornee)));
    proprietes
}

/// The domain value of a `FeatureGraph` node: the counterpart of
/// `Neo4jClient::node_to_feature_graph`, except that an unreadable timestamp is
/// an error (quarantine), not "now".
fn lire_graphe(get: &dyn Fn(&str) -> Option<Value>) -> Result<FeatureGraphNode> {
    let chaine = |cle: &str| get(cle).and_then(|v| v.as_str().map(str::to_string));
    let id: Uuid = chaine("id")
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| anyhow!("nœud FeatureGraph sans propriété `id` lisible"))?;
    let requise = |cle: &str| {
        chaine(cle).ok_or_else(|| anyhow!("graphe de fonctionnalité {id} sans propriété `{cle}`"))
    };
    // The three stored shapes (ISO string, Timestamp, ZonedDatetime): the
    // migrator wrote `ZonedDatetime`, which a string-only read could not see.
    let instant = |cle: &str| -> Result<DateTime<Utc>> {
        super::date_propriete(get, cle)?
            .ok_or_else(|| anyhow!("graphe de fonctionnalité {id} sans propriété `{cle}`"))
    };
    let project_id: Uuid = requise("project_id")?
        .parse()
        .map_err(|e| anyhow!("graphe de fonctionnalité {id} : `project_id` illisible : {e}"))?;
    Ok(FeatureGraphNode {
        id,
        name: requise("name")?,
        description: chaine("description").filter(|s| !s.is_empty()),
        project_id,
        created_at: instant("created_at")?,
        updated_at: instant("updated_at")?,
        entity_count: None,
        entry_function: chaine("entry_function").filter(|f| !f.is_empty()),
        build_depth: get("build_depth")
            .and_then(|v| v.as_int64())
            .filter(|v| *v > 0)
            .and_then(|v| u32::try_from(v).ok()),
        include_relations: chaine("include_relations").and_then(|s| serde_json::from_str(&s).ok()),
        filter_community: get("filter_community").and_then(|v| v.as_bool()),
    })
}

/// One feature graph: its node, and what the node says.
pub(super) struct EntreeGraphe {
    noeud: NodeId,
    graphe: FeatureGraphNode,
}

impl EntreeGraphe {
    fn decoder(db: &ObrainDB, noeud: NodeId) -> Result<Self> {
        let n = db
            .get_node(noeud)
            .ok_or_else(|| anyhow!("nœud FeatureGraph {noeud:?} indexé mais absent de la base"))?;
        let get = |cle: &str| {
            let valeur = n.get_property(cle);
            valeur.filter(|v| !matches!(v, Value::Null)).cloned()
        };
        Ok(Self {
            noeud,
            graphe: lire_graphe(&get)?,
        })
    }
}

/// The feature graphs of the base, rebuilt at open.
#[derive(Default)]
pub(super) struct IndexGraphes {
    par_id: HashMap<Uuid, EntreeGraphe>,
    par_projet: HashMap<Uuid, BTreeSet<Uuid>>,
    /// Ids of nodes on disk that could not be read at open: never reused.
    reserves: HashSet<Uuid>,
}

impl IndexGraphes {
    pub(super) fn noeud_de(&self, id: Uuid) -> Option<NodeId> {
        self.par_id.get(&id).map(|e| e.noeud)
    }

    /// The feature graphs of a project, by identifier.
    pub(super) fn du_projet(&self, projet: Uuid) -> Vec<(Uuid, NodeId)> {
        let siens = self.par_projet.get(&projet).into_iter().flatten();
        siens
            .filter_map(|id| Some((*id, self.noeud_de(*id)?)))
            .collect()
    }

    /// The first graph of this name in a project.
    pub(super) fn de_ce_nom(&self, projet: Uuid, nom: &str) -> Option<NodeId> {
        let siens = self.par_projet.get(&projet).into_iter().flatten();
        let mut siens = siens.filter_map(|id| self.par_id.get(id));
        siens.find(|e| e.graphe.name == nom).map(|e| e.noeud)
    }

    /// The feature graphs of a project, or of them all: the last changed first, then the greatest
    /// identifier.
    fn listes(&self, projet: Option<Uuid>) -> Vec<&EntreeGraphe> {
        let mut graphes: Vec<&EntreeGraphe> = match projet {
            Some(projet) => {
                let siens = self.par_projet.get(&projet).into_iter().flatten();
                siens.filter_map(|id| self.par_id.get(id)).collect()
            }
            None => self.par_id.values().collect(),
        };
        graphes.sort_by_key(|e| std::cmp::Reverse((e.graphe.updated_at, e.graphe.id)));
        graphes
    }

    fn inscrire(&mut self, e: EntreeGraphe) {
        let du_projet = self.par_projet.entry(e.graphe.project_id).or_default();
        du_projet.insert(e.graphe.id);
        self.par_id.insert(e.graphe.id, e);
    }

    fn oublier(&mut self, id: Uuid) {
        let Some(e) = self.par_id.remove(&id) else {
            return;
        };
        if let Some(du_projet) = self.par_projet.get_mut(&e.graphe.project_id) {
            du_projet.remove(&id);
        }
    }

    /// Rebuilds the index: drafts and marked deletions go, what was cut is finished, what does not read
    /// is quarantined (named in the report, left untouched, its id reserved).
    pub(super) fn reconstruire(db: &ObrainDB, rapport: &mut RapportOuverture) -> Self {
        let store = db.store();
        let mut index = Self::default();
        for noeud in etiquettes::noeuds(db, LABEL) {
            let porte = |cle: &str| {
                let n = db.get_node(noeud);
                n.is_some_and(|n| n.get_property(cle).is_some())
            };
            if porte(SUPPRESSION) {
                supprimer_a_l_ouverture(db, noeud);
                rapport.suppressions_achevees += 1;
                continue;
            }
            let vide = db.get_node(noeud).is_some_and(|n| n.properties.is_empty());
            if porte(BROUILLON) || (vide && store.out_degree(noeud) == 0) {
                supprimer_a_l_ouverture(db, noeud);
                rapport.brouillons_supprimes += 1;
                continue;
            }
            trace::achever(db, noeud, rapport);
            contenu::achever(db, noeud, rapport);
            let lu = EntreeGraphe::decoder(db, noeud).and_then(|e| {
                match index.par_id.contains_key(&e.graphe.id) {
                    true => bail!("id {} déjà pris", e.graphe.id),
                    false => Ok(e),
                }
            });
            match lu {
                Ok(e) => index.inscrire(e),
                Err(e) => {
                    let id = super::vues::texte(db, noeud, "id");
                    index
                        .reserves
                        .extend(id.and_then(|id| id.parse::<Uuid>().ok()));
                    rapport
                        .en_quarantaine
                        .push(format!("nœud FeatureGraph {noeud:?} : {e}"));
                }
            }
        }
        index
    }
}

impl ObrainGraphStore {
    /// Creates a graph with all that it includes: a draft until its last edge.
    fn creer_le_graphe(
        w: &mut Ecriture<'_>,
        g: FeatureGraphNode,
        contenu: &Contenu,
    ) -> Result<NodeId> {
        let projet = {
            let etat = w.index()?;
            if etat.graphes.par_id.contains_key(&g.id) {
                bail!(
                    "un graphe de fonctionnalités d'id {} existe déjà (unicité de FeatureGraph.id)",
                    g.id
                );
            }
            if etat.graphes.reserves.contains(&g.id) {
                bail!(
                    "l'id {} est réservé : un nœud FeatureGraph de cet id est sur disque, illisible \
                     à l'ouverture (quarantaine)",
                    g.id
                );
            }
            let projet = etat.projets.noeud_de(g.project_id);
            projet.ok_or_else(|| Missing::new("Project", g.project_id))?
        };
        let noeud = ecritures(w, |w| {
            w.etape()?;
            let noeud = etiquettes::nouveau(w, LABEL);
            w.etape()?;
            w.poser(noeud, BROUILLON, Value::from(true));
            for (cle, valeur) in proprietes_de_creation(&g) {
                w.etape()?;
                w.poser(noeud, cle, valeur);
            }
            w.etape()?;
            w.db.create_edge(noeud, projet, APPARTIENT);
            contenu::accorder(w.db, noeud, contenu, Some(w))?;
            w.etape()?;
            w.db.remove_node_property(noeud, BROUILLON);
            Ok(noeud)
        })?;
        Self::publier_le_graphe(w, noeud)?;
        Ok(noeud)
    }

    /// The same, for a graph of files that are there for what they hold.
    pub(super) fn creer_un_graphe_de_fichiers(
        w: &mut Ecriture<'_>,
        g: FeatureGraphNode,
        fichiers: &[NodeId],
    ) -> Result<NodeId> {
        let contenu = fichiers.iter().map(|n| (*n, SOUTIEN.to_string()));
        Self::creer_le_graphe(w, g, &contenu.collect())
    }

    /// Adds these files to a graph, which includes none of them.
    pub(super) fn completer_le_graphe(
        w: &mut Ecriture<'_>,
        graphe: NodeId,
        fichiers: &[NodeId],
    ) -> Result<()> {
        for fichier in fichiers {
            let role = vec![(contenu::ROLE, Value::from(SOUTIEN))];
            trace::tracer(w, graphe, *fichier, INCLUT, None, role)?;
        }
        Self::dater_le_graphe(w, graphe)
    }

    /// Dates the change just made to what a graph includes, and publishes it.
    fn dater_le_graphe(w: &mut Ecriture<'_>, noeud: NodeId) -> Result<()> {
        ecritures(w, |w| {
            w.etape()?;
            w.poser(noeud, "updated_at", Value::from(Utc::now().to_rfc3339()));
            Ok(())
        })?;
        Self::publier_le_graphe(w, noeud)
    }

    fn publier_le_graphe(w: &mut Ecriture<'_>, noeud: NodeId) -> Result<()> {
        let e = w.apres_ecriture(EntreeGraphe::decoder(w.db, noeud))?;
        w.rendre_durable()?;
        w.index_mut()?.graphes.inscrire(e);
        Ok(())
    }
}

#[async_trait]
impl FeatureGraphStore for ObrainGraphStore {
    async fn create_feature_graph(&self, graph: &FeatureGraphNode) -> Result<()> {
        let g = graph.clone();
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            Self::creer_le_graphe(w, g, &Contenu::new()).map(|_| ())
        })
        .await
    }

    async fn get_feature_graph(&self, id: Uuid) -> Result<Option<FeatureGraphNode>> {
        self.lire(|_, etat| Ok(etat.graphes.par_id.get(&id).map(|e| e.graphe.clone())))
    }

    async fn get_feature_graph_detail(&self, id: Uuid) -> Result<Option<FeatureGraphDetail>> {
        self.detail_du_graphe(id).await
    }

    async fn list_feature_graphs(&self, project_id: Option<Uuid>) -> Result<Vec<FeatureGraphNode>> {
        self.lire_le_graphe_indexe(move |db, etat| {
            let compter = |e: &EntreeGraphe| FeatureGraphNode {
                entity_count: Some(degre(db, e.noeud, Direction::Outgoing, INCLUT) as i64),
                ..e.graphe.clone()
            };
            let graphes = etat.graphes.listes(project_id).into_iter();
            Ok(graphes.map(compter).collect())
        })
        .await
    }

    async fn list_feature_graphs_among(
        &self,
        wanted: &FeatureGraphsWanted<'_>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<FeatureGraphNode>, usize)> {
        let (projets, mots) = (
            wanted.projects.map(<[Uuid]>::to_vec),
            wanted.words.to_string(),
        );
        let sort = wanted.sort;
        self.lire_le_graphe_indexe(move |db, etat| {
            let wanted = FeatureGraphsWanted {
                projects: projets.as_deref(),
                words: &mots,
                sort,
            };
            let compter = |e: &EntreeGraphe| FeatureGraphNode {
                entity_count: Some(degre(db, e.noeud, Direction::Outgoing, INCLUT) as i64),
                ..e.graphe.clone()
            };
            let tous = etat.graphes.listes(None).into_iter();
            let mut gardes: Vec<&EntreeGraphe> = tous.filter(|e| wanted.holds(&e.graphe)).collect();
            let total = gardes.len();
            // What each includes is only counted for those that are shown, unless it says which ones they are.
            let page: Vec<FeatureGraphNode> = match wanted.sort {
                FeatureGraphSort::Entities => {
                    let mut comptes: Vec<_> = gardes.into_iter().map(compter).collect();
                    comptes.sort_by(|a, b| wanted.order(a, b));
                    comptes.into_iter().skip(offset).take(limit).collect()
                }
                FeatureGraphSort::Changed | FeatureGraphSort::Name => {
                    gardes.sort_by(|a, b| wanted.order(&a.graphe, &b.graphe));
                    let page = gardes.into_iter().skip(offset).take(limit);
                    page.map(compter).collect()
                }
            };
            Ok((page, total))
        })
        .await
    }

    async fn delete_feature_graph(&self, id: Uuid) -> Result<bool> {
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let Some(noeud) = w.index()?.graphes.noeud_de(id) else {
                return Ok(false);
            };
            w.verifier_vivants(&[noeud], &format!("suppression du graphe {id}"))?;
            ecritures(w, |w| {
                w.etape()?;
                w.poser(noeud, SUPPRESSION, Value::from(true));
                detacher(w, noeud)
            })?;
            w.rendre_durable()?;
            w.index_mut()?.graphes.oublier(id);
            Ok(true)
        })
        .await
    }

    async fn add_entity_to_feature_graph(
        &self,
        feature_graph_id: Uuid,
        entity_type: &str,
        entity_id: &str,
        role: Option<&str>,
        project_id: Option<Uuid>,
    ) -> Result<bool> {
        self.inclure(feature_graph_id, entity_type, entity_id, role, project_id)
            .await
    }

    async fn remove_entity_from_feature_graph(
        &self,
        feature_graph_id: Uuid,
        entity_type: &str,
        entity_id: &str,
    ) -> Result<bool> {
        self.ne_plus_inclure(feature_graph_id, entity_type, entity_id)
            .await
    }

    async fn auto_build_feature_graph(
        &self,
        name: &str,
        description: Option<&str>,
        project_id: Uuid,
        entry_function: &str,
        depth: u32,
        include_relations: Option<&[String]>,
        filter_community: Option<bool>,
    ) -> Result<Option<FeatureGraphDetail>> {
        let maintenant = Utc::now();
        let graphe = FeatureGraphNode {
            id: Uuid::new_v4(),
            name: name.to_string(),
            description: description.map(str::to_string),
            project_id,
            created_at: maintenant,
            updated_at: maintenant,
            entity_count: None,
            entry_function: Some(entry_function.to_string()),
            build_depth: Some(depth.clamp(1, 5)),
            include_relations: include_relations.map(<[_]>::to_vec),
            filter_community,
        };
        self.construire_un_graphe(graphe).await
    }

    async fn refresh_feature_graph(&self, id: Uuid) -> Result<Option<FeatureGraphDetail>> {
        self.reconstruire_un_graphe(id).await
    }

    async fn get_top_entry_functions(&self, project_id: Uuid, limit: usize) -> Result<Vec<String>> {
        self.fonctions_les_plus_liees(project_id, limit).await
    }

    async fn get_feature_graph_statistics(
        &self,
        id: Uuid,
    ) -> Result<Option<FeatureGraphStatistics>> {
        self.statistiques_du_graphe(id).await
    }

    async fn compare_feature_graphs(
        &self,
        id_a: Uuid,
        id_b: Uuid,
    ) -> Result<Option<FeatureGraphComparison>> {
        self.comparer_les_graphes(id_a, id_b).await
    }

    async fn find_overlapping_feature_graphs(
        &self,
        id: Uuid,
        min_overlap: f64,
    ) -> Result<Vec<FeatureGraphOverlap>> {
        self.graphes_proches(id, min_overlap).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neo4j::models::{ProjectNode, ProjectProfile};
    use crate::neo4j::traits::ProjectStore;
    use crate::obrain::Creation;
    use chrono::TimeZone;

    fn projet() -> ProjectNode {
        let id = Uuid::new_v4();
        ProjectNode {
            id,
            name: "fg".into(),
            slug: format!("fg-{id}"),
            root_path: String::new(),
            description: None,
            created_at: Utc::now(),
            last_synced: None,
            analytics_computed_at: None,
            last_co_change_computed_at: None,
            default_note_energy: None,
            scaffolding_override: None,
            sharing_policy: None,
            watch_enabled: false,
            profile: ProjectProfile::Software,
        }
    }

    fn graphe(projet: Uuid, nom: &str, decalage: i64) -> FeatureGraphNode {
        let t = Utc.timestamp_opt(1_700_000_000 + decalage, 0).unwrap();
        FeatureGraphNode {
            id: Uuid::new_v4(),
            name: nom.into(),
            description: None,
            project_id: projet,
            created_at: t,
            updated_at: t,
            entity_count: None,
            entry_function: None,
            build_depth: None,
            include_relations: None,
            filter_community: None,
        }
    }

    #[tokio::test]
    async fn cycle_de_vie_et_conventions_de_neo4j() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let p = projet();
        store.create_project(&p).await.unwrap();
        let a = graphe(p.id, "a", 0);
        let mut b = graphe(p.id, "b", 10);
        b.entry_function = Some("main".into());
        b.build_depth = Some(3);
        b.include_relations = Some(vec!["CALLS".into()]);
        b.description = Some("d".into());
        store.create_feature_graph(&a).await.unwrap();
        store.create_feature_graph(&b).await.unwrap();
        assert!(store.create_feature_graph(&a).await.is_err(), "id unique");

        // Un graphe que personne n'a construit depuis une fonction.
        let relu = store.get_feature_graph(a.id).await.unwrap().unwrap();
        assert_eq!(relu.entry_function, None);
        assert_eq!(relu.build_depth, None);
        assert_eq!(relu.include_relations, None);
        assert_eq!(relu.description, None);
        let relu = store.get_feature_graph(b.id).await.unwrap().unwrap();
        assert_eq!(relu.entry_function.as_deref(), Some("main"));
        assert_eq!(relu.build_depth, Some(3));
        assert_eq!(relu.include_relations, Some(vec!["CALLS".to_string()]));

        let liste = store.list_feature_graphs(Some(p.id)).await.unwrap();
        assert_eq!(
            liste.iter().map(|g| g.id).collect::<Vec<_>>(),
            vec![b.id, a.id]
        );
        assert!(liste.iter().all(|g| g.entity_count == Some(0)));
        let detail = store.get_feature_graph_detail(a.id).await.unwrap().unwrap();
        assert!(detail.entities.is_empty() && detail.relations.is_empty());
        assert!(store.delete_feature_graph(a.id).await.unwrap());
        assert!(!store.delete_feature_graph(a.id).await.unwrap());
        assert!(store.get_feature_graph(a.id).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn un_projet_absent_est_refuse() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let g = graphe(Uuid::new_v4(), "orphelin", 0);
        assert!(store.create_feature_graph(&g).await.is_err());
        assert!(store.get_feature_graph(g.id).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn survit_a_la_reouverture() {
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let p = projet();
        let g = graphe(p.id, "durable", 0);
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_project(&p).await.unwrap();
            store.create_feature_graph(&g).await.unwrap();
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        let relu = store.get_feature_graph(g.id).await.unwrap().unwrap();
        assert_eq!(relu.name, "durable");
        assert_eq!(relu.created_at, g.created_at);
    }
}
