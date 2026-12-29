//! What is read of the code graph on obrain: the symbols of a file, those of a name, and what the
//! calls, the imports and the inheritance lead to. The methods belong to `CodeStore` (`code.rs`) and,
//! for three of them, to `CommitStore` (`commit.rs`), which delegate here. Reference:
//! `src/neo4j/code.rs`, `src/neo4j/analytics.rs`.
//!
//! Everything is read from the engine, where the symbols are: nothing of them is kept in memory. A
//! read sees one state of the base and holds nobody while it runs
//! ([`ObrainGraphStore::lire_le_graphe`]).
//!
//! # Order
//!
//! Neo4j states no order for most of these answers. Here each has one, said by its function.
//!
//! # Differences with the Neo4j adapter
//!
//! - A function is read whole. The Neo4j walks leave its visibility, its parameters and its generics
//!   out, and answer "private" for every function.
//! - An absent return type or documentation is `None`; the Neo4j reads answer the `""` it is stored as.
//! - An import cycle stays among the files that the project contains.
//! - A stored symbol that lacks what makes it one (a name, a file) fails the read that meets it, by
//!   name.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use obrain_common::types::{EdgeId, NodeId, PropertyKey, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use serde_json::json;
use uuid::Uuid;

use super::aretes::{APPELLE, HERITE, IMPLEMENTE, IMPORTE, IMPORTE_SYMBOLE};
use super::noms::{Homonyme, Noms};
use super::symboles::{enfants, est_externe, sorties, Genre, POUR, REALISE};
use super::{Etat, Fichier, IndexCode};
use crate::meilisearch::indexes::{CodeDocument, SearchedFile, SearchedSymbol};
use crate::neo4j::client::Neo4jClient;
use crate::neo4j::models::*;
use crate::neo4j::unsigned::unsigned;
use crate::obrain::vues::{degre, en_nombre, texte, voisins};
use crate::obrain::ObrainGraphStore;

/// A symbol as the graph of the code shows it.
type SymboleDit = (String, String, String, String, Option<String>, Option<i64>);

/// The files a project contains.
pub(super) type Fichiers = Arc<BTreeSet<String>>;

/// The scope of a read: the files of the project asked for, or no limit. A project that is not in the
/// base contains nothing.
fn portee(etat: &Etat, projet: Option<Uuid>) -> Option<Fichiers> {
    projet.map(|id| etat.code.contenus.get(&id).cloned().unwrap_or_default())
}

/// What a read by a name takes of the indexes, with its scope.
fn noms_et_portee(etat: &Etat, projet: Option<Uuid>) -> (Arc<Noms>, Option<Fichiers>) {
    (etat.code.noms.clone(), portee(etat, projet))
}

fn dans(fichiers: &Option<Fichiers>, chemin: &str) -> bool {
    fichiers.as_ref().is_none_or(|f| f.contains(chemin))
}

// ============================================================================
// Decoding
// ============================================================================

/// What is said of an `impl` block, from the traits it implements.
type DecrireUnBloc<T> = fn(&ObrainDB, &Lu, &[NodeId], &mut Fonctions) -> Result<Vec<T>>;

/// The properties of a node, read once.
pub(in crate::obrain) struct Lu {
    noeud: NodeId,
    lu: Option<obrain_core::graph::lpg::Node>,
}

impl Lu {
    pub(in crate::obrain) fn de(db: &ObrainDB, noeud: NodeId) -> Self {
        Self {
            noeud,
            lu: db.get_node(noeud),
        }
    }

    fn valeur(&self, cle: &str) -> Option<&Value> {
        self.lu.as_ref()?.get_property(cle)
    }

    pub(in crate::obrain) fn texte(&self, cle: &str) -> Option<String> {
        self.valeur(cle)?.as_str().map(str::to_string)
    }

    /// A text that is stored `""` when there is none.
    pub(in crate::obrain) fn non_vide(&self, cle: &str) -> Option<String> {
        self.texte(cle).filter(|t| !t.is_empty())
    }

    pub(super) fn requis(&self, cle: &str) -> Result<String> {
        self.texte(cle).ok_or_else(|| sans(self.noeud, cle))
    }

    pub(in crate::obrain) fn entier(&self, cle: &str) -> Option<i64> {
        self.valeur(cle)?.as_int64()
    }

    /// A count; 0 when there is none.
    pub(super) fn nombre(&self, cle: &str) -> u32 {
        unsigned(self.entier(cle).unwrap_or(0), u32::MAX)
    }

    /// The line of a symbol; none for what has none.
    pub(in crate::obrain) fn ligne(&self, cle: &str) -> Option<u32> {
        u32::try_from(self.valeur(cle)?.as_int64()?).ok()
    }

    pub(in crate::obrain) fn vrai(&self, cle: &str) -> bool {
        self.valeur(cle).and_then(Value::as_bool).unwrap_or(false)
    }

    fn textes(&self, cle: &str) -> Vec<String> {
        let liste = self.valeur(cle).and_then(Value::as_list);
        let texte = |v: &Value| v.as_str().map(str::to_string);
        liste.map_or_else(Vec::new, |l| l.iter().filter_map(texte).collect())
    }

    pub(in crate::obrain) fn mesure(&self, cle: &str) -> Option<f64> {
        en_nombre(self.valeur(cle)?)
    }

    pub(in crate::obrain) fn nombres(&self, cle: &str) -> Option<Vec<f64>> {
        self.valeur(cle)?.as_list()?.iter().map(en_nombre).collect()
    }
}

/// The functions of the files that were read, with their first and last lines: a file may hold the blocks of a type by
/// the dozen, and thousands of functions.
type Fonctions = HashMap<NodeId, Vec<(u32, u32, NodeId)>>;

/// A text that every symbol has, and nothing else of this one.
pub(super) fn requis(db: &ObrainDB, symbole: NodeId, cle: &str) -> Result<String> {
    texte(db, symbole, cle).ok_or_else(|| sans(symbole, cle))
}

/// What a symbol without something that every symbol has is refused with.
fn sans(symbole: NodeId, cle: &str) -> anyhow::Error {
    anyhow!("symbole {symbole:?} du graphe de code : sans `{cle}`")
}

fn fonction(db: &ObrainDB, noeud: NodeId) -> Result<FunctionNode> {
    let lu = Lu::de(db, noeud);
    let params = lu.non_vide("params");
    let params = params.as_deref().map(serde_json::from_str).transpose();
    Ok(FunctionNode {
        name: lu.requis("name")?,
        visibility: Visibility::from_stored(&lu.texte("visibility").unwrap_or_default()),
        params: params
            .map_err(|e| anyhow!("fonction {noeud:?} : `params` illisible : {e}"))?
            .unwrap_or_default(),
        return_type: lu.non_vide("return_type"),
        generics: lu.textes("generics"),
        is_async: lu.vrai("is_async"),
        is_unsafe: lu.vrai("is_unsafe"),
        complexity: lu.nombre("complexity"),
        file_path: lu.requis("file_path")?,
        line_start: lu.nombre("line_start"),
        line_end: lu.nombre("line_end"),
        docstring: lu.non_vide("docstring"),
        owner: lu
            .texte("owner_type")
            .map(|t| SymbolOwner::new(t, lu.texte("owner_trait"))),
    })
}

// ============================================================================
// Walks
// ============================================================================

/// What `pas` steps at most reach, the nearest first. A node one starts from is reached when a path
/// comes back to it.
pub(super) fn atteints(
    db: &ObrainDB,
    departs: &[NodeId],
    sens: Direction,
    relation: &str,
    pas: u32,
) -> Vec<NodeId> {
    let mut vus: HashSet<NodeId> = HashSet::new();
    let mut atteints = Vec::new();
    let mut front: VecDeque<(NodeId, u32)> = departs.iter().map(|n| (*n, 0)).collect();
    while let Some((noeud, distance)) = front.pop_front() {
        if distance == pas {
            continue;
        }
        for (voisin, _) in voisins(db, noeud, sens, relation) {
            if vus.insert(voisin) {
                atteints.push(voisin);
                front.push_back((voisin, distance + 1));
            }
        }
    }
    atteints
}

/// The names and the depths that the paths of this relation lead to, up to `pas` steps: one line per
/// node and per depth, as Neo4j. A path takes an edge once.
fn lignee(
    db: &ObrainDB,
    departs: &[NodeId],
    sens: Direction,
    pas: u32,
) -> BTreeSet<(u32, String, String)> {
    fn suivre(
        db: &ObrainDB,
        noeud: NodeId,
        sens: Direction,
        pas: u32,
        chemin: &mut Vec<EdgeId>,
        trouves: &mut BTreeSet<(u32, String, String)>,
    ) {
        if chemin.len() as u32 == pas {
            return;
        }
        for (voisin, arete) in voisins(db, noeud, sens, HERITE) {
            if chemin.contains(&arete) {
                continue;
            }
            chemin.push(arete);
            let nom = texte(db, voisin, "name").unwrap_or_default();
            let fichier = texte(db, voisin, "file_path").unwrap_or_default();
            trouves.insert((chemin.len() as u32, fichier, nom));
            suivre(db, voisin, sens, pas, chemin, trouves);
            chemin.pop();
        }
    }
    let mut trouves = BTreeSet::new();
    for depart in departs {
        suivre(db, *depart, sens, pas, &mut Vec::new(), &mut trouves);
    }
    trouves
}

fn nommes(db: &ObrainDB, noms: &Noms, nom: &str) -> Vec<NodeId> {
    let homonymes = noms.homonymes(db, nom).into_iter();
    homonymes.map(|h| h.noeud).collect()
}

/// The functions of this name in the scope.
pub(super) fn fonctions_nommees(
    db: &ObrainDB,
    noms: &Noms,
    nom: &str,
    fichiers: &Option<Fichiers>,
) -> Vec<NodeId> {
    let homonymes = noms.homonymes(db, nom).into_iter();
    homonymes
        .filter(|h| h.genre == Genre::Fonction && dans(fichiers, &h.fichier))
        .map(|h| h.noeud)
        .collect()
}

/// The traits of this name, those that a file declares first, and of these the last written first.
fn traits_nommes(db: &ObrainDB, noms: &Noms, nom: &str) -> Vec<NodeId> {
    let homonymes = noms.homonymes(db, nom).into_iter();
    let mut traits: Vec<NodeId> = homonymes
        .rev()
        .filter(|h| h.genre == Genre::Trait)
        .map(|h| h.noeud)
        .collect();
    traits.sort_by_key(|n| est_externe(db, *n));
    traits
}

/// The symbols of one kind of a file, in the order of its lines.
fn du_fichier(db: &ObrainDB, fichier: NodeId, genre: Genre) -> Vec<NodeId> {
    let ligne = if genre == Genre::Import {
        "line"
    } else {
        "line_start"
    };
    let ligne = PropertyKey::new(ligne);
    let place = |noeud: NodeId| {
        let ligne = db.store().get_node_property(noeud, &ligne);
        let id = texte(db, noeud, "id").unwrap_or_default();
        (ligne.and_then(|v| v.as_int64()).unwrap_or(0), id)
    };
    let symboles = enfants(db, fichier).into_iter();
    let mut symboles: Vec<_> = symboles
        .filter(|(_, g)| *g == genre)
        .map(|(noeud, _)| (place(noeud), noeud))
        .collect();
    symboles.sort_unstable();
    symboles.into_iter().map(|(_, noeud)| noeud).collect()
}

/// What is searched of a file: what its sync gave, but for the names that the graph does not keep. None for
/// a file that no project holds.
pub(in crate::obrain) fn document_du_fichier(
    db: &ObrainDB,
    etat: &Etat,
    chemin: &str,
) -> Result<Option<CodeDocument>> {
    let fichier = etat.code.fichiers.get(chemin);
    let projet = fichier.and_then(|f| etat.projets.projet(f.valeur.project_id?));
    let (Some(fichier), Some(projet)) = (fichier, projet) else {
        return Ok(None);
    };
    let symboles = |genre| du_fichier(db, fichier.noeud, genre).into_iter();
    let fonctions = symboles(Genre::Fonction).map(|n| fonction(db, n));
    let fonctions = fonctions.collect::<Result<Vec<FunctionNode>>>()?;
    let types = [Genre::Structure, Genre::Trait, Genre::Enumeration];
    let types = types.into_iter().flat_map(symboles).map(|n| {
        let lu = Lu::de(db, n);
        let nom = lu.requis("name")?;
        Ok((lu.nombre("line_start"), nom, lu.non_vide("docstring")))
    });
    let types = types.collect::<Result<Vec<_>>>()?;
    let imports = symboles(Genre::Import).map(|n| {
        let lu = Lu::de(db, n);
        Ok((lu.nombre("line"), lu.requis("path")?))
    });
    let dits = types
        .iter()
        .map(|(ligne, nom, dit)| SearchedSymbol::of_type(*ligne, nom, dit.as_deref()));
    let lu = SearchedFile {
        path: chemin,
        language: &fichier.valeur.language,
        symbols: fonctions
            .iter()
            .map(SearchedSymbol::function)
            .chain(dits)
            .collect(),
        others: vec![],
        imports: imports.collect::<Result<_>>()?,
    };
    let document = CodeDocument::of(lu, &projet.id.to_string(), &projet.slug);
    Ok(Some(document))
}

/// The symbol of this identifier, among those of the files that may hold it.
fn designe(db: &ObrainDB, fichiers: &[NodeId], genre: Genre, id: &str) -> Option<NodeId> {
    let symboles = fichiers.iter().flat_map(|f| enfants(db, *f));
    let mut du_genre = symboles.filter(|(_, g)| *g == genre).map(|(n, _)| n);
    du_genre.find(|n| texte(db, *n, "id").as_deref() == Some(id))
}

/// What the identifier of a trait that no file declares starts with.
const EXTERNE: &str = "external:trait:";

impl IndexCode {
    /// The node of a symbol, by its label and its identifier.
    pub(in crate::obrain) fn symbole_de(
        &self,
        db: &ObrainDB,
        etiquette: &str,
        id: &str,
    ) -> Option<NodeId> {
        let genre = Genre::TOUS
            .into_iter()
            .find(|g| g.etiquette() == etiquette)?;
        if let Some(chemin) = id.strip_prefix(EXTERNE).filter(|_| genre == Genre::Trait) {
            let (nom, _) = Neo4jClient::parse_trait_path(chemin);
            let traits = nommes(db, &self.noms, &nom).into_iter();
            return traits
                .filter(|n| Genre::du_noeud(db, *n) == Some(genre))
                .find(|n| texte(db, *n, "id").as_deref() == Some(id));
        }
        designe(db, &self.fichiers_possibles(id), genre, id)
    }

    /// The symbol of this name, by its label: of several, one of these projects, then the last written.
    pub(in crate::obrain) fn symbole_nomme(
        &self,
        db: &ObrainDB,
        etiquette: &str,
        nom: &str,
        projets: &[Uuid],
    ) -> Option<NodeId> {
        let est_d_un_de = |h: &Homonyme| h.projet.parse().is_ok_and(|p| projets.contains(&p));
        let trouves = self.noms.homonymes(db, nom).into_iter();
        trouves
            .filter(|h| h.genre.etiquette() == etiquette)
            .max_by_key(|h| (est_d_un_de(h), h.noeud))
            .map(|h| h.noeud)
    }

    /// The symbols of this name, by their label: those of a project, or of the whole base.
    pub(in crate::obrain) fn symboles_nommes(
        &self,
        db: &ObrainDB,
        etiquette: &str,
        nom: &str,
        projet: Option<Uuid>,
    ) -> Vec<NodeId> {
        let portee = projet.map(|projet| self.contenus_de(projet));
        let nommes = self.noms.homonymes(db, nom).into_iter();
        nommes
            .filter(|h| h.genre.etiquette() == etiquette && dans(&portee, &h.fichier))
            .map(|h| h.noeud)
            .collect()
    }

    /// Whether the file that this identifier starts with the path of has a node in quarantine.
    pub(in crate::obrain) fn est_dans_un_ecarte(&self, id: &str) -> bool {
        let mut coupes = id.match_indices(':').rev();
        coupes.any(|(fin, _)| self.est_ecarte(&id[..fin]))
    }

    /// The files that an identifier may start with the path of.
    pub(super) fn fichiers_possibles(&self, id: &str) -> Vec<NodeId> {
        let coupes = id.match_indices(':').rev();
        coupes
            .filter_map(|(fin, _)| self.noeud_de(&id[..fin]))
            .collect()
    }
}

/// The files that an identifier may start with the path of.
fn fichiers_possibles(etat: &Etat, id: &str) -> Vec<NodeId> {
    etat.code.fichiers_possibles(id)
}

pub(super) fn noeud_du_fichier(etat: &Etat, chemin: &str) -> Option<NodeId> {
    etat.code.noeud_de(chemin)
}

// ============================================================================
// The reads of a file
// ============================================================================

impl ObrainGraphStore {
    /// Reads the names of the symbols, unless it is done, and holds nobody meanwhile.
    pub(super) async fn connaitre_les_noms(&self) -> Result<()> {
        if self.interne.noms.sont_connus() {
            return Ok(());
        }
        let interne = self.interne.clone();
        tokio::task::spawn_blocking(move || interne.noms.connaitre(&interne.db))
            .await
            .context("tâche bloquante obrain interrompue")
    }

    /// The names a file declares, each once, in the order of its lines. A file that is not in the base
    /// declares nothing, as on Neo4j.
    pub(super) async fn noms_du_fichier(&self, chemin: &str) -> Result<FileSymbolNamesNode> {
        let chemin = chemin.to_string();
        self.lire_le_graphe(
            move |etat| Ok(noeud_du_fichier(etat, &chemin)),
            |db, fichier| {
                let noms = |genre: Genre| {
                    let symboles = fichier.map(|f| du_fichier(db, f, genre));
                    let symboles = symboles.into_iter().flatten();
                    let mut dits = HashSet::new();
                    let noms = symboles.filter_map(|n| texte(db, n, "name"));
                    noms.filter(|nom| dits.insert(nom.clone())).collect()
                };
                Ok(FileSymbolNamesNode {
                    functions: noms(Genre::Fonction),
                    structs: noms(Genre::Structure),
                    traits: noms(Genre::Trait),
                    enums: noms(Genre::Enumeration),
                })
            },
        )
        .await
    }

    /// The symbols of one kind of a file, decoded, in the order of its lines.
    async fn symboles_du_fichier<T: Send + 'static>(
        &self,
        chemin: &str,
        genre: Genre,
        decoder: fn(&ObrainDB, NodeId) -> Result<T>,
    ) -> Result<Vec<T>> {
        let chemin = chemin.to_string();
        self.lire_le_graphe(
            move |etat| Ok(noeud_du_fichier(etat, &chemin)),
            move |db, fichier| {
                let symboles = fichier.map(|f| du_fichier(db, f, genre));
                let symboles = symboles.into_iter().flatten();
                symboles.map(|n| decoder(db, n)).collect()
            },
        )
        .await
    }

    pub(super) async fn fonctions_du_fichier(
        &self,
        chemin: &str,
    ) -> Result<Vec<FunctionSummaryNode>> {
        self.symboles_du_fichier(chemin, Genre::Fonction, |db, n| {
            Ok(FunctionSummaryNode::of(&fonction(db, n)?))
        })
        .await
    }

    pub(super) async fn structures_du_fichier(
        &self,
        chemin: &str,
    ) -> Result<Vec<StructSummaryNode>> {
        self.symboles_du_fichier(chemin, Genre::Structure, |db, n| {
            let lu = Lu::de(db, n);
            let visibilite = lu.texte("visibility").unwrap_or_default();
            Ok(StructSummaryNode {
                name: lu.requis("name")?,
                line: lu.nombre("line_start"),
                is_public: Visibility::from_stored(&visibilite) == Visibility::Public,
                docstring: lu.non_vide("docstring"),
            })
        })
        .await
    }

    pub(super) async fn imports_du_fichier(&self, chemin: &str) -> Result<Vec<String>> {
        self.symboles_du_fichier(chemin, Genre::Import, |db, n| requis(db, n, "path"))
            .await
    }

    /// The files that a file imports, in path order.
    pub(super) async fn fichiers_importes(&self, chemin: &str) -> Result<Vec<FileImportNode>> {
        let chemin = chemin.to_string();
        self.lire_le_graphe(
            move |etat| Ok(noeud_du_fichier(etat, &chemin)),
            |db, fichier| {
                let importes = fichier.map(|f| voisins(db, f, Direction::Outgoing, IMPORTE));
                let importes = importes.into_iter().flatten().map(|(n, _)| {
                    let lu = Lu::de(db, n);
                    Ok(FileImportNode {
                        path: lu.requis("path")?,
                        language: lu.texte("language").unwrap_or_default(),
                    })
                });
                let mut importes = importes.collect::<Result<Vec<_>>>()?;
                importes.sort_by(|a, b| a.path.cmp(&b.path));
                Ok(importes)
            },
        )
        .await
    }

    // ------------------------------------------------------------------------
    // The calls
    // ------------------------------------------------------------------------

    /// The functions that the calls lead to, or come from, within `pas` steps: the nearest first, then by file and name.
    /// The name and the file of each, once; the start and the end are in the project.
    pub(super) async fn appels_par_nom(
        &self,
        nom: &str,
        sens: Direction,
        pas: u32,
        projet: Option<Uuid>,
    ) -> Result<Vec<(String, String)>> {
        let nom = nom.to_string();
        self.lire_le_graphe(
            move |etat| Ok(noms_et_portee(etat, projet)),
            move |db, (noms, fichiers)| {
                let departs = fonctions_nommees(db, &noms, &nom, &fichiers);
                let mut dites = HashSet::new();
                let mut fonctions = Vec::new();
                for noeud in atteints(db, &departs, sens, APPELLE, pas) {
                    let nom = texte(db, noeud, "name").unwrap_or_default();
                    let fichier = texte(db, noeud, "file_path").unwrap_or_default();
                    let fonction = (nom, fichier);
                    if dans(&fichiers, &fonction.1) && dites.insert(fonction.clone()) {
                        fonctions.push(fonction);
                    }
                }
                Ok(fonctions)
            },
        )
        .await
    }

    /// The direct calls of the functions of this name, or to them: `(name, file, confidence, reason)`
    /// of the other end, each once, in that order.
    pub(super) async fn appels_directs(
        &self,
        nom: &str,
        sens: Direction,
        projet: Option<Uuid>,
    ) -> Result<Vec<(String, String, f64, String)>> {
        let nom = nom.to_string();
        self.lire_le_graphe(
            move |etat| Ok(noms_et_portee(etat, projet)),
            move |db, (noms, fichiers)| {
                let store = db.store();
                let mut appels = Vec::new();
                for depart in fonctions_nommees(db, &noms, &nom, &fichiers) {
                    for (noeud, arete) in voisins(db, depart, sens, APPELLE) {
                        let fichier = texte(db, noeud, "file_path").unwrap_or_default();
                        if !dans(&fichiers, &fichier) {
                            continue;
                        }
                        let dit =
                            |cle: &str| store.get_edge_property(arete, &PropertyKey::new(cle));
                        let confiance = dit("confidence").and_then(|v| v.as_float64());
                        let raison = dit("reason").and_then(|v| v.as_str().map(str::to_string));
                        appels.push((
                            texte(db, noeud, "name").unwrap_or_default(),
                            fichier,
                            // A link drawn before the calls had a confidence, as on Neo4j.
                            confiance.unwrap_or(0.50),
                            raison.unwrap_or_else(|| "unknown".to_string()),
                        ));
                    }
                }
                appels.sort_by(|a, b| {
                    (&a.0, &a.1, &a.3)
                        .cmp(&(&b.0, &b.1, &b.3))
                        .then(a.2.total_cmp(&b.2))
                });
                appels.dedup();
                Ok(appels)
            },
        )
        .await
    }

    pub(super) async fn compter_les_appelants(
        &self,
        nom: &str,
        projet: Option<Uuid>,
    ) -> Result<i64> {
        let nom = nom.to_string();
        self.lire_le_graphe(
            move |etat| Ok(noms_et_portee(etat, projet)),
            move |db, (noms, fichiers)| {
                let departs = fonctions_nommees(db, &noms, &nom, &fichiers).into_iter();
                let appelants = departs.flat_map(|f| voisins(db, f, Direction::Incoming, APPELLE));
                let compte = appelants.filter(|(n, _)| {
                    fichiers.is_none()
                        || dans(&fichiers, &texte(db, *n, "file_path").unwrap_or_default())
                });
                Ok(compte.count() as i64)
            },
        )
        .await
    }

    /// The functions that a function calls, within `pas` steps, the nearest first.
    pub(super) async fn appelees(&self, id: &str, pas: u32) -> Result<Vec<FunctionNode>> {
        let id = id.to_string();
        let de_l_id = id.clone();
        self.lire_le_graphe(
            move |etat| Ok(fichiers_possibles(etat, &de_l_id)),
            move |db, fichiers| {
                let depart = designe(db, &fichiers, Genre::Fonction, &id);
                let departs: Vec<NodeId> = depart.into_iter().collect();
                let atteintes = atteints(db, &departs, Direction::Outgoing, APPELLE, pas);
                atteintes.into_iter().map(|n| fonction(db, n)).collect()
            },
        )
        .await
    }

    /// The functions that call this one, and not those of its name: for the tests of what a function is.
    pub async fn appelantes_pour_essai(&self, id: &str) -> Result<Vec<FunctionNode>> {
        let id = id.to_string();
        let de_l_id = id.clone();
        self.lire_le_graphe(
            move |etat| Ok(fichiers_possibles(etat, &de_l_id)),
            move |db, fichiers| {
                let appelee = designe(db, &fichiers, Genre::Fonction, &id);
                let appelantes = appelee.map(|n| voisins(db, n, Direction::Incoming, APPELLE));
                let appelantes = appelantes.into_iter().flatten();
                appelantes.map(|(n, _)| fonction(db, n)).collect()
            },
        )
        .await
    }

    /// The functions of a project that nothing calls and that call something: those that call the most
    /// first, then by descending identifier.
    pub(super) async fn points_d_entree(
        &self,
        projet: Uuid,
        limite: usize,
    ) -> Result<Vec<serde_json::Value>> {
        self.lire_le_graphe(
            move |etat| {
                // By the `project_id` of the file, as the Neo4j query.
                let du_projet = etat.code.du_projet(projet);
                Ok(du_projet.map(|f| f.noeud).collect::<Vec<_>>())
            },
            move |db, fichiers| {
                let compte = |n: NodeId, sens| voisins(db, n, sens, APPELLE).len();
                let mut entrees = Vec::new();
                for fichier in fichiers {
                    for (noeud, genre) in enfants(db, fichier) {
                        if genre != Genre::Fonction || compte(noeud, Direction::Incoming) > 0 {
                            continue;
                        }
                        let appelees = compte(noeud, Direction::Outgoing);
                        if appelees > 0 {
                            let id = texte(db, noeud, "id").unwrap_or_default();
                            entrees.push((appelees, id, noeud));
                        }
                    }
                }
                entrees.sort_unstable_by(|a, b| (b.0, &b.1).cmp(&(a.0, &a.1)));
                entrees.truncate(limite);
                let decrire = |(appelees, id, noeud): (usize, String, NodeId)| {
                    json!({
                        "name": texte(db, noeud, "name").unwrap_or_default(),
                        "file_path": texte(db, noeud, "file_path").unwrap_or_default(),
                        "id": id,
                        "in_degree": 0,
                        "out_degree": appelees,
                    })
                };
                Ok(entrees.into_iter().map(decrire).collect())
            },
        )
        .await
    }

    // ------------------------------------------------------------------------
    // The references to a symbol
    // ------------------------------------------------------------------------

    /// Who calls the functions of this name, who imports the structs of this name, who imports the
    /// files that declare it: `limite` of each at most, in this order, each by file then by line.
    pub(super) async fn references(
        &self,
        symbole: &str,
        limite: usize,
        projet: Option<Uuid>,
    ) -> Result<Vec<SymbolReferenceNode>> {
        let symbole = symbole.to_string();
        self.lire_le_graphe(
            move |etat| Ok(noms_et_portee(etat, projet)),
            move |db, (noms, portee)| {
                let nommes = noms.homonymes(db, &symbole).into_iter();
                let nommes: Vec<_> = nommes.filter(|h| dans(&portee, &h.fichier)).collect();
                let vers = |genre: Genre, relation: &str| {
                    let cibles = nommes.iter().filter(|h| h.genre == genre);
                    let mut origines: Vec<NodeId> = cibles
                        .flat_map(|h| voisins(db, h.noeud, Direction::Incoming, relation))
                        .map(|(n, _)| n)
                        .collect();
                    origines.sort_unstable();
                    origines
                };
                let citer =
                    |origines: Vec<NodeId>, ligne: &str, contexte: &str, genre: &str, dit: &str| {
                        let mut citations = Vec::new();
                        for noeud in origines {
                            let lu = Lu::de(db, noeud);
                            let fichier = lu.requis("file_path")?;
                            if dans(&portee, &fichier) {
                                citations.push(SymbolReferenceNode {
                                    file_path: fichier,
                                    line: lu.nombre(ligne),
                                    context: format!("{dit} {}", lu.requis(contexte)?),
                                    reference_type: genre.to_string(),
                                });
                            }
                        }
                        Ok::<_, anyhow::Error>(citations)
                    };
                let appels = citer(
                    vers(Genre::Fonction, APPELLE),
                    "line_start",
                    "name",
                    "call",
                    "called from",
                )?;
                let imports = citer(
                    vers(Genre::Structure, IMPORTE_SYMBOLE),
                    "line",
                    "path",
                    "import",
                    "imported via",
                )?;
                let mut par_fichier = Vec::new();
                for h in &nommes {
                    // From the symbol up to its file: the edge that leads to it.
                    let relation = h.genre.relation();
                    for (fichier, _) in voisins(db, h.noeud, Direction::Incoming, relation) {
                        for (importeur, _) in voisins(db, fichier, Direction::Incoming, IMPORTE) {
                            let chemin = requis(db, importeur, "path")?;
                            if dans(&portee, &chemin) {
                                par_fichier.push(SymbolReferenceNode {
                                    file_path: chemin,
                                    line: 0,
                                    context: format!("imports module {}", h.fichier),
                                    reference_type: "file_import".to_string(),
                                });
                            }
                        }
                    }
                }
                let mut references = Vec::new();
                for mut partie in [appels, imports, par_fichier] {
                    partie.sort_by(|a, b| {
                        (&a.file_path, a.line, &a.context).cmp(&(&b.file_path, b.line, &b.context))
                    });
                    partie.dedup_by(|a, b| {
                        (&a.file_path, a.line, &a.context) == (&b.file_path, b.line, &b.context)
                    });
                    partie.truncate(limite);
                    references.append(&mut partie);
                }
                Ok(references)
            },
        )
        .await
    }

    // ------------------------------------------------------------------------
    // The types
    // ------------------------------------------------------------------------

    /// What the `impl` blocks of the types of this name say: the block, and a trait it implements when
    /// it does. A line per block and trait, by file, line, then trait.
    async fn blocs_du_type<T: Send + 'static>(
        &self,
        nom: &str,
        decrire: DecrireUnBloc<T>,
    ) -> Result<Vec<T>> {
        let nom = nom.to_string();
        self.lire_le_graphe(
            |etat| Ok(etat.code.noms.clone()),
            move |db, noms| {
                let types = nommes(db, &noms, &nom).into_iter();
                let blocs = types.flat_map(|n| voisins(db, n, Direction::Incoming, POUR));
                let blocs: BTreeSet<NodeId> = blocs.map(|(n, _)| n).collect();
                let mut blocs: Vec<Lu> = blocs.into_iter().map(|n| Lu::de(db, n)).collect();
                blocs.sort_by_key(|b| {
                    let fichier = b.texte("file_path").unwrap_or_default();
                    (
                        fichier,
                        b.nombre("line_start"),
                        b.texte("trait_name"),
                        b.noeud,
                    )
                });
                let (mut dits, mut fonctions) = (Vec::new(), Fonctions::new());
                for bloc in blocs {
                    let traits = voisins(db, bloc.noeud, Direction::Outgoing, REALISE);
                    let traits: Vec<NodeId> = traits.into_iter().map(|(n, _)| n).collect();
                    dits.extend(decrire(db, &bloc, &traits, &mut fonctions)?);
                }
                Ok(dits)
            },
        )
        .await
    }

    /// The names of the traits that a type implements, in alphabetical order.
    pub(super) async fn traits_du_type(&self, nom: &str) -> Result<Vec<String>> {
        let traits = self.blocs_du_type(nom, |db, _, traits, _| {
            traits.iter().map(|t| requis(db, *t, "name")).collect()
        });
        Ok(BTreeSet::from_iter(traits.await?).into_iter().collect())
    }

    pub(super) async fn traits_du_type_en_detail(
        &self,
        nom: &str,
    ) -> Result<Vec<TypeTraitInfoNode>> {
        let traits = self.blocs_du_type(nom, |db, _, traits, _| {
            let decrire = |t: &NodeId| {
                let lu = Lu::de(db, *t);
                Ok(TypeTraitInfoNode {
                    name: lu.requis("name")?,
                    full_path: lu.texte("full_path"),
                    file_path: lu.texte("file_path").unwrap_or_default(),
                    is_external: lu.vrai("is_external"),
                    source: lu.texte("source"),
                })
            };
            traits.iter().map(decrire).collect()
        });
        let mut traits: Vec<TypeTraitInfoNode> = traits.await?;
        traits.sort_by(|a, b| {
            let dit = |t: &TypeTraitInfoNode| {
                let ailleurs = t.full_path.clone().unwrap_or_default();
                (t.name.clone(), ailleurs, t.file_path.clone())
            };
            dit(a).cmp(&dit(b))
        });
        Ok(traits)
    }

    pub(super) async fn blocs_impl(&self, nom: &str) -> Result<Vec<serde_json::Value>> {
        self.blocs_du_type(nom, |db, bloc, traits, _| {
            let ligne = |du_trait: Option<NodeId>| {
                let du_trait = du_trait.map(|t| Lu::de(db, t));
                Ok(json!({
                    "file_path": bloc.texte("file_path").unwrap_or_default(),
                    "start_line": bloc.nombre("line_start"),
                    "end_line": bloc.nombre("line_end"),
                    "trait_name": du_trait.as_ref().map(|t| t.requis("name")).transpose()?,
                    "is_external": du_trait.is_some_and(|t| t.vrai("is_external")),
                }))
            };
            match traits {
                [] => Ok(vec![ligne(None)?]),
                _ => traits.iter().map(|t| ligne(Some(*t))).collect(),
            }
        })
        .await
    }

    /// With the functions of its file that lie within its lines, in the order of the lines.
    pub(super) async fn blocs_impl_en_detail(&self, nom: &str) -> Result<Vec<ImplBlockDetailNode>> {
        self.blocs_du_type(nom, |db, bloc, _, lues| {
            let (debut, fin) = (bloc.nombre("line_start"), bloc.nombre("line_end"));
            let mut methodes = Vec::new();
            for (fichier, _) in voisins(db, bloc.noeud, Direction::Incoming, super::CONTIENT) {
                let fonctions = lues.entry(fichier).or_insert_with(|| {
                    let fonctions = du_fichier(db, fichier, Genre::Fonction).into_iter();
                    let ligne = |n, cle: &str| {
                        let ligne = db.store().get_node_property(n, &PropertyKey::new(cle));
                        unsigned(ligne.and_then(|v| v.as_int64()).unwrap_or(0), u32::MAX)
                    };
                    let places =
                        fonctions.map(|n| (ligne(n, "line_start"), ligne(n, "line_end"), n));
                    places.collect()
                });
                for (_, _, n) in fonctions
                    .iter()
                    .filter(|(d, f, _)| *d >= debut && *f <= fin)
                {
                    methodes.push(requis(db, *n, "name")?);
                }
            }
            Ok(vec![ImplBlockDetailNode {
                file_path: bloc.requis("file_path")?,
                line_start: debut,
                line_end: fin,
                trait_name: bloc.non_vide("trait_name"),
                methods: methodes,
            }])
        })
        .await
    }

    /// The types that implement the traits of this name: a line per block, by file, line, then type.
    pub(super) async fn implementeurs(&self, nom: &str) -> Result<Vec<TraitImplementorNode>> {
        let nom = nom.to_string();
        self.lire_le_graphe(
            |etat| Ok(etat.code.noms.clone()),
            move |db, noms| {
                let mut lignes = Vec::new();
                for un_trait in traits_nommes(db, &noms, &nom) {
                    for (bloc, _) in voisins(db, un_trait, Direction::Incoming, REALISE) {
                        let lu = Lu::de(db, bloc);
                        for (type_, _) in voisins(db, bloc, Direction::Outgoing, POUR) {
                            lignes.push(TraitImplementorNode {
                                type_name: requis(db, type_, "name")?,
                                file_path: lu.requis("file_path")?,
                                line: lu.nombre("line_start"),
                            });
                        }
                    }
                }
                lignes.sort_by(|a, b| {
                    (&a.file_path, a.line, &a.type_name).cmp(&(&b.file_path, b.line, &b.type_name))
                });
                Ok(lignes)
            },
        )
        .await
    }

    /// The trait of this name: one that a file declares before one from elsewhere, the last written.
    pub(super) async fn un_trait_nomme(
        &self,
        nom: &str,
    ) -> Result<Option<(String, TraitInfoNode)>> {
        let nom = nom.to_string();
        self.lire_le_graphe(
            |etat| Ok(etat.code.noms.clone()),
            move |db, noms| {
                let premier = traits_nommes(db, &noms, &nom).into_iter().next();
                let decrire = |noeud| {
                    let lu = Lu::de(db, noeud);
                    let dit = TraitInfoNode {
                        is_external: lu.vrai("is_external"),
                        source: lu.texte("source"),
                    };
                    Ok((lu.requis("id")?, dit))
                };
                premier.map(decrire).transpose()
            },
        )
        .await
    }

    /// The types that inherit from those of this name (`Incoming`), or that these inherit from: one line
    /// per type and distance, the nearest first, then by file and by name.
    pub(super) async fn lignee_du_type(
        &self,
        nom: &str,
        sens: Direction,
        pas: u32,
    ) -> Result<BTreeSet<(u32, String, String)>> {
        let nom = nom.to_string();
        self.lire_le_graphe(
            |etat| Ok(etat.code.noms.clone()),
            move |db, noms| Ok(lignee(db, &nommes(db, &noms, &nom), sens, pas)),
        )
        .await
    }

    /// The types that implement the interfaces of this name, `(name, file)`, in that order.
    pub(super) async fn implementeurs_de_l_interface(
        &self,
        nom: &str,
    ) -> Result<BTreeSet<(String, String)>> {
        let nom = nom.to_string();
        self.lire_le_graphe(
            |etat| Ok(etat.code.noms.clone()),
            move |db, noms| {
                let interfaces = nommes(db, &noms, &nom).into_iter();
                let types =
                    interfaces.flat_map(|n| voisins(db, n, Direction::Incoming, IMPLEMENTE));
                let dire = |(n, _)| {
                    let lu = Lu::de(db, n);
                    Ok((
                        lu.requis("name")?,
                        lu.texte("file_path").unwrap_or_default(),
                    ))
                };
                types.map(dire).collect()
            },
        )
        .await
    }

    // ------------------------------------------------------------------------
    // The files
    // ------------------------------------------------------------------------

    /// The files that import a file, directly or not, within `pas` steps, in path order.
    pub(in crate::obrain) async fn fichiers_dependants(
        &self,
        chemin: &str,
        pas: u32,
        projet: Option<Uuid>,
    ) -> Result<Vec<String>> {
        self.fichiers_touches(chemin, pas, projet, false).await
    }

    /// With those whose functions call the functions of this file.
    pub(in crate::obrain) async fn fichiers_atteints(
        &self,
        chemin: &str,
        pas: u32,
        projet: Option<Uuid>,
    ) -> Result<Vec<String>> {
        self.fichiers_touches(chemin, pas, projet, true).await
    }

    async fn fichiers_touches(
        &self,
        chemin: &str,
        pas: u32,
        projet: Option<Uuid>,
        par_les_appels: bool,
    ) -> Result<Vec<String>> {
        let chemin = chemin.to_string();
        self.lire_le_graphe(
            move |etat| {
                let portee = portee(etat, projet);
                // A file that the project does not contain has nothing in it, as on Neo4j.
                let fichier = noeud_du_fichier(etat, &chemin).filter(|_| dans(&portee, &chemin));
                Ok((fichier, portee))
            },
            move |db, (fichier, portee)| {
                let Some(fichier) = fichier else {
                    return Ok(Vec::new());
                };
                let mut touches = BTreeSet::new();
                for n in atteints(db, &[fichier], Direction::Incoming, IMPORTE, pas) {
                    touches.insert(requis(db, n, "path")?);
                }
                if par_les_appels {
                    for (fonction, genre) in enfants(db, fichier) {
                        if genre != Genre::Fonction {
                            continue;
                        }
                        for (appelante, _) in voisins(db, fonction, Direction::Incoming, APPELLE) {
                            let origines =
                                voisins(db, appelante, Direction::Incoming, super::CONTIENT);
                            for (origine, _) in origines.into_iter().filter(|(n, _)| *n != fichier)
                            {
                                touches.insert(requis(db, origine, "path")?);
                            }
                        }
                    }
                }
                Ok(touches.into_iter().filter(|c| dans(&portee, c)).collect())
            },
        )
        .await
    }

    /// The functions, structs, traits and enums of a project, by file, then by line: `(identifier, name,
    /// kind, path, visibility, line)`.
    pub(in crate::obrain) async fn symboles_du_projet(
        &self,
        projet: Uuid,
        limite: usize,
    ) -> Result<Vec<SymboleDit>> {
        self.lire_le_graphe(
            move |etat| Ok(etat.code.fichiers_de(projet)),
            move |db, fichiers| {
                let mut dits = Vec::new();
                for (chemin, fichier) in fichiers {
                    if dits.len() >= limite {
                        break;
                    }
                    let symboles = enfants(db, fichier).into_iter();
                    let symboles =
                        symboles.filter(|(_, g)| !matches!(g, Genre::Impl | Genre::Import));
                    let dire = |(noeud, genre): (NodeId, Genre)| {
                        let lu = Lu::de(db, noeud);
                        let texte = |cle| lu.texte(cle).unwrap_or_default();
                        let genre = genre.etiquette().to_lowercase();
                        let visibilite = lu.texte("visibility");
                        let ligne = lu.entier("line_start");
                        (
                            texte("id"),
                            texte("name"),
                            genre,
                            chemin.clone(),
                            visibilite,
                            ligne,
                        )
                    };
                    let mut siens: Vec<SymboleDit> = symboles.map(dire).collect();
                    siens.sort_by(|a, b| (a.5, &a.0).cmp(&(b.5, &b.0)));
                    dits.extend(siens);
                }
                dits.truncate(limite);
                Ok(dits)
            },
        )
        .await
    }

    /// The files of a project that import nothing, that nothing imports, and that hold no function.
    pub(super) async fn compter_les_orphelins(&self, projet: Uuid) -> Result<i64> {
        self.lire_le_graphe(
            move |etat| Ok(fichiers_du_projet(etat, projet)),
            |db, fichiers| {
                let orphelins = fichiers.iter().filter(|f| est_orphelin(db, **f));
                Ok(orphelins.count() as i64)
            },
        )
        .await
    }

    /// The files that others import, by how many do, then by path.
    pub(super) async fn plus_importes(&self, limite: usize) -> Result<Vec<String>> {
        self.lire_le_graphe(
            |etat| Ok(tous_les_fichiers(etat)),
            move |db, fichiers| {
                let mut importes = Vec::new();
                for (chemin, fichier) in fichiers {
                    let par = voisins(db, fichier, Direction::Incoming, IMPORTE).len();
                    if par > 0 {
                        importes.push((std::cmp::Reverse(par), chemin));
                    }
                }
                importes.sort_unstable();
                importes.truncate(limite);
                Ok(importes.into_iter().map(|(_, chemin)| chemin).collect())
            },
        )
        .await
    }

    /// The files by their rank (`pagerank`, which the analysis writes), then by their imports in both
    /// directions, then by path.
    pub(super) async fn plus_connectes(
        &self,
        projet: Option<Uuid>,
        limite: usize,
    ) -> Result<Vec<ConnectedFileNode>> {
        self.lire_le_graphe(
            move |etat| {
                // By the `project_id` of the file, as the Neo4j query.
                Ok(match projet {
                    Some(projet) => etat.code.du_projet(projet).map(nomme).collect(),
                    None => tous_les_fichiers(etat),
                })
            },
            move |db, fichiers| {
                let decrire = |(path, fichier): (String, NodeId)| {
                    let lu = Lu::de(db, fichier);
                    let compte = |sens| voisins(db, fichier, sens, IMPORTE).len() as i64;
                    ConnectedFileNode {
                        path,
                        imports: compte(Direction::Outgoing),
                        dependents: compte(Direction::Incoming),
                        pagerank: lu.mesure("pagerank"),
                        betweenness: lu.mesure("betweenness"),
                        community_label: lu.texte("community_label"),
                        community_id: lu.entier("community_id"),
                    }
                };
                let mut fichiers: Vec<ConnectedFileNode> =
                    fichiers.into_iter().map(decrire).collect();
                fichiers.sort_by(|a, b| {
                    let rang = |f: &ConnectedFileNode| f.pagerank.unwrap_or(0.0);
                    let liens = |f: &ConnectedFileNode| f.imports + f.dependents;
                    rang(b)
                        .total_cmp(&rang(a))
                        .then_with(|| liens(b).cmp(&liens(a)))
                        .then_with(|| a.path.cmp(&b.path))
                });
                fichiers.truncate(limite);
                Ok(fichiers)
            },
        )
        .await
    }

    /// The ten shortest import cycles of a project, of two to five files: by length, then by path. Each
    /// starts and ends with the first of its paths.
    pub(super) async fn cycles_d_imports(&self, projet: Uuid) -> Result<Vec<Vec<String>>> {
        self.lire_le_graphe(
            move |etat| Ok(etat.code.fichiers_de(projet)),
            |db, fichiers| {
                // Numbered in path order: a cycle is found from its first file, whose number is the least.
                let rangs: HashMap<NodeId, usize> = fichiers
                    .iter()
                    .enumerate()
                    .map(|(k, (_, n))| (*n, k))
                    .collect();
                let importe = |(_, n): &(String, NodeId)| {
                    let mut vers: Vec<usize> = sorties(db, *n, IMPORTE)
                        .keys()
                        .filter_map(|m| rangs.get(m).copied())
                        .collect();
                    vers.sort_unstable();
                    vers
                };
                let importe: Vec<Vec<usize>> = fichiers.iter().map(importe).collect();
                let cycles = cycles(&importe, 2..=5, 10);
                let nommer = |cycle: Vec<usize>| {
                    let ferme = cycle.iter().chain(cycle.first());
                    ferme.map(|k| fichiers[*k].0.clone()).collect()
                };
                Ok(cycles.into_iter().map(nommer).collect())
            },
        )
        .await
    }
}

pub(super) fn fichiers_du_projet(etat: &Etat, projet: Uuid) -> Vec<NodeId> {
    let fichiers = etat.code.fichiers_de(projet).into_iter();
    fichiers.map(|(_, noeud)| noeud).collect()
}

fn nomme(fichier: &Fichier) -> (String, NodeId) {
    (fichier.valeur.path.clone(), fichier.noeud)
}

fn tous_les_fichiers(etat: &Etat) -> Vec<(String, NodeId)> {
    etat.code.fichiers.values().map(nomme).collect()
}

/// The functions of a file.
pub(in crate::obrain) fn fonctions_de(db: &ObrainDB, fichier: NodeId) -> Vec<NodeId> {
    let symboles = enfants(db, fichier).into_iter();
    let fonctions = symboles.filter(|(_, genre)| *genre == Genre::Fonction);
    fonctions.map(|(noeud, _)| noeud).collect()
}

/// A file in the layout of the code: how much it holds, and whether it is linked to others.
pub(super) fn decrire(db: &ObrainDB, noeud: NodeId, fichier: &FileNode) -> FileShapeNode {
    let symboles = enfants(db, noeud);
    let combien = |genre| symboles.iter().filter(|(_, g)| *g == genre).count();
    FileShapeNode {
        path: fichier.path.clone(),
        project_id: fichier.project_id,
        language: fichier.language.clone(),
        functions: combien(Genre::Fonction),
        structs: combien(Genre::Structure),
        linked: degre(db, noeud, Direction::Both, IMPORTE) > 0,
    }
}

/// Where these functions are, by path then by line.
pub(super) fn places(db: &ObrainDB, fonctions: &[NodeId]) -> Vec<FunctionPlaceNode> {
    let place = |noeud: &NodeId| {
        let lu = Lu::de(db, *noeud);
        Some(FunctionPlaceNode {
            file_path: lu.texte("file_path")?,
            line: lu.ligne("line_start").unwrap_or(0),
        })
    };
    let mut places: Vec<_> = fonctions.iter().filter_map(place).collect();
    places.sort_by(|a, b| (&a.file_path, a.line).cmp(&(&b.file_path, b.line)));
    places.dedup();
    places
}

/// Whether a file imports nothing, nothing imports it, and it holds no function.
pub(in crate::obrain) fn est_orphelin(db: &ObrainDB, fichier: NodeId) -> bool {
    degre(db, fichier, Direction::Both, IMPORTE) == 0 && fonctions_de(db, fichier).is_empty()
}

/// The first cycles of a graph, the shortest first, each once: from its least node, and through a node
/// once.
fn cycles(
    vers: &[Vec<usize>],
    longueurs: std::ops::RangeInclusive<usize>,
    limite: usize,
) -> Vec<Vec<usize>> {
    fn suivre(
        vers: &[Vec<usize>],
        chemin: &mut Vec<usize>,
        reste: usize,
        limite: usize,
        trouves: &mut Vec<Vec<usize>>,
    ) {
        let (depart, ici) = (chemin[0], chemin[chemin.len() - 1]);
        if reste == 0 {
            if vers[ici].contains(&depart) {
                trouves.push(chemin.clone());
            }
            return;
        }
        for suivant in &vers[ici] {
            if trouves.len() == limite {
                return;
            }
            if *suivant > depart && !chemin.contains(suivant) {
                chemin.push(*suivant);
                suivre(vers, chemin, reste - 1, limite, trouves);
                chemin.pop();
            }
        }
    }
    let vers = &sans_impasse(vers);
    let mut trouves = Vec::new();
    for longueur in longueurs {
        for depart in 0..vers.len() {
            if trouves.len() == limite {
                return trouves;
            }
            suivre(vers, &mut vec![depart], longueur - 1, limite, &mut trouves);
        }
    }
    trouves
}

/// The same graph without the nodes that no cycle can pass by: those that nothing leads to, or that
/// lead nowhere, once and again.
fn sans_impasse(vers: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut depuis: Vec<Vec<usize>> = vec![Vec::new(); vers.len()];
    for (de, suivants) in vers.iter().enumerate() {
        for a in suivants {
            depuis[*a].push(de);
        }
    }
    let mut entrees: Vec<usize> = depuis.iter().map(Vec::len).collect();
    let mut departs: Vec<usize> = vers.iter().map(Vec::len).collect();
    let mut morts = vec![false; vers.len()];
    let mut a_voir: Vec<usize> = (0..vers.len()).collect();
    while let Some(n) = a_voir.pop() {
        if morts[n] || (entrees[n] > 0 && departs[n] > 0) {
            continue;
        }
        morts[n] = true;
        for a in &vers[n] {
            entrees[*a] -= 1;
            a_voir.push(*a);
        }
        for de in &depuis[n] {
            departs[*de] -= 1;
            a_voir.push(*de);
        }
    }
    let vivants = |de: usize| {
        let suivants = vers[de].iter().copied().filter(|a| !morts[*a]);
        if morts[de] {
            Vec::new()
        } else {
            suivants.collect()
        }
    };
    (0..vers.len()).map(vivants).collect()
}
