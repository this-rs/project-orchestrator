//! The symbols of the code graph on obrain: what the sync writes of a file it has parsed, and what
//! links an `impl` block to its type and to its trait.
//!
//! The methods belong to `CodeStore` (`code.rs`), which delegates here. Reference:
//! `src/neo4j/code.rs`; the identities are those of `src/neo4j/symbol_key.rs`.
//!
//! # Layout (the Neo4j one)
//!
//! A node per function, struct, trait, enum and `impl` block, under its file by `CONTAINS`; a node
//! per import, under its file by `HAS_IMPORT`. Same labels, same properties, same conventions for an
//! absent value (`""` where Neo4j writes `""`), so a migrated base is read and written as it is.
//!
//! # A symbol is found through its file
//!
//! No index of the symbols is held here: the real base has a million of them. A symbol is looked for
//! among those of its file, which the engine lists; by name, through the engine's own index
//! ([`Regard::homonymes`]). Opening a base reads no symbol.
//!
//! # Identity
//!
//! The stable key of `symbol_key.rs`, within the file. A function that moved is the same function: its
//! node keeps its callers and takes its new lines, hence its new `id` (`path:name:line`). Neo4j still
//! merges on that `id`, and leaves the former node behind. Two functions of one key in one file (the
//! two sides of a `#[cfg]`) are two symbols, told apart by their place, then by their order.
//! A function that kept its place and changed its parameters is the same one as well.
//!
//! # Whole or absent
//!
//! - **`id` is written last, and removed first.** A symbol without `id` is not one: a creation or a
//!   deletion that a stop cut. Opening deletes it.
//! - **A rewrite goes first on the node, whole** ([`MISE_A_JOUR`]): opening finishes it.
//! - **The file says that its symbols are being written** ([`EN_COURS`]), before the first write and
//!   until the last. That is where opening looks, and nowhere else; it also empties the hash of that
//!   file, so that the next sync reads it again: some of its symbols may be new, and others not yet.
//!
//! # Differences with the Neo4j adapter
//!
//! - A symbol whose file is not in the base is refused, before anything is written. Neo4j creates it
//!   under no file, where no read of a file or of a project finds it.
//! - A call writes by sections of [`PAR_SECTION`] symbols, each durable before the next: a sync of ten
//!   thousand functions does not hold the other writers. Neo4j runs one transaction.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

use anyhow::{anyhow, bail, Result};
use obrain_common::types::{NodeId, PropertyKey, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;

use super::Etat;
use crate::neo4j::client::Neo4jClient;
use crate::neo4j::models::*;
use crate::neo4j::symbol_key::{
    stable_external_trait_key, stable_impl_key, stable_import_key, stable_symbol_key,
    stable_type_key,
};
use crate::obrain::task::{detacher, ecritures, supprimer_a_l_ouverture};
use crate::obrain::{trace, Ecriture, ObrainGraphStore, RapportOuverture};

/// On a file: its symbols are being written.
pub(super) const EN_COURS: &str = "_en_cours";
/// On a symbol: the properties of the rewrite under way.
const MISE_A_JOUR: &str = "_maj";
/// What makes a node a symbol: see the module header.
const ID: &str = "id";

pub(super) const POUR: &str = "IMPLEMENTS_FOR";
pub(super) const REALISE: &str = "IMPLEMENTS_TRAIT";

/// How many symbols a section writes.
const PAR_SECTION: usize = 250;
/// The symbols of one file stay in one section up to this many: they are matched to its nodes in one go.
const PAR_FICHIER: usize = 1000;

/// A kind of symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) enum Genre {
    Fonction,
    Structure,
    Trait,
    Enumeration,
    Impl,
    Import,
}

impl Genre {
    pub(super) const TOUS: [Self; 6] = [
        Self::Fonction,
        Self::Structure,
        Self::Trait,
        Self::Enumeration,
        Self::Impl,
        Self::Import,
    ];

    pub(super) fn etiquette(self) -> &'static str {
        match self {
            Self::Fonction => "Function",
            Self::Structure => "Struct",
            Self::Trait => "Trait",
            Self::Enumeration => "Enum",
            Self::Impl => "Impl",
            Self::Import => "Import",
        }
    }

    /// What leads to it from its file.
    pub(super) fn relation(self) -> &'static str {
        match self {
            Self::Import => "HAS_IMPORT",
            _ => super::CONTIENT,
        }
    }

    pub(super) fn du_noeud(db: &ObrainDB, noeud: NodeId) -> Option<Self> {
        let store = db.store();
        Self::TOUS
            .into_iter()
            .find(|g| store.node_has_label(noeud, g.etiquette()) == Some(true))
    }
}

// ============================================================================
// What is written
// ============================================================================

/// A symbol to write.
pub(super) struct Symbole {
    genre: Genre,
    id: String,
    cle: String,
    fichier: String,
    /// All of its properties but `id` and `project_id`; `Null` for one it must not have.
    proprietes: Vec<(&'static str, Value)>,
}

fn textes(liste: &[String]) -> Value {
    let liste: Vec<Value> = liste.iter().map(|t| Value::from(t.clone())).collect();
    Value::List(liste.into())
}

fn ou_vide(texte: &Option<String>) -> Value {
    Value::from(texte.clone().unwrap_or_default())
}

fn ou_rien(texte: Option<&String>) -> Value {
    texte.map_or(Value::Null, |t| Value::from(t.clone()))
}

fn ligne(n: u32) -> Value {
    Value::from(i64::from(n))
}

impl Symbole {
    fn nouveau(
        genre: Genre,
        fichier: &str,
        id: String,
        cle: String,
        mut proprietes: Vec<(&'static str, Value)>,
    ) -> Self {
        proprietes.push(("stable_key", Value::from(cle.clone())));
        proprietes.push(("file_path", Value::from(fichier.to_string())));
        Self {
            genre,
            id,
            cle,
            fichier: fichier.to_string(),
            proprietes,
        }
    }

    pub(super) fn fonction(f: &FunctionNode) -> Result<Self> {
        let proprietaire = f.owner.as_ref();
        Ok(Self::nouveau(
            Genre::Fonction,
            &f.file_path,
            format!("{}:{}:{}", f.file_path, f.name, f.line_start),
            stable_symbol_key(&f.file_path, proprietaire, &f.name, &f.params),
            vec![
                ("name", Value::from(f.name.clone())),
                ("visibility", Value::from(format!("{:?}", f.visibility))),
                ("params", Value::from(serde_json::to_string(&f.params)?)),
                ("return_type", ou_vide(&f.return_type)),
                ("generics", textes(&f.generics)),
                ("is_async", Value::from(f.is_async)),
                ("is_unsafe", Value::from(f.is_unsafe)),
                ("complexity", ligne(f.complexity)),
                ("line_start", ligne(f.line_start)),
                ("line_end", ligne(f.line_end)),
                ("docstring", ou_vide(&f.docstring)),
                ("owner_type", ou_rien(proprietaire.map(|p| &p.type_name))),
                (
                    "owner_trait",
                    ou_rien(proprietaire.and_then(|p| p.trait_name.as_ref())),
                ),
                ("key_deferred", Value::Null),
            ],
        ))
    }

    pub(super) fn structure(s: &StructNode) -> Self {
        Self::nouveau(
            Genre::Structure,
            &s.file_path,
            format!("{}:{}", s.file_path, s.name),
            stable_type_key(&s.file_path, &s.name),
            vec![
                ("name", Value::from(s.name.clone())),
                ("visibility", Value::from(format!("{:?}", s.visibility))),
                ("generics", textes(&s.generics)),
                ("line_start", ligne(s.line_start)),
                ("line_end", ligne(s.line_end)),
                ("docstring", ou_vide(&s.docstring)),
                ("parent_class", ou_vide(&s.parent_class)),
                ("interfaces", textes(&s.interfaces)),
            ],
        )
    }

    pub(super) fn un_trait(t: &TraitNode) -> Self {
        Self::nouveau(
            Genre::Trait,
            &t.file_path,
            format!("{}:{}", t.file_path, t.name),
            stable_type_key(&t.file_path, &t.name),
            vec![
                ("name", Value::from(t.name.clone())),
                ("visibility", Value::from(format!("{:?}", t.visibility))),
                ("generics", textes(&t.generics)),
                ("line_start", ligne(t.line_start)),
                ("line_end", ligne(t.line_end)),
                ("docstring", ou_vide(&t.docstring)),
            ],
        )
    }

    pub(super) fn enumeration(e: &EnumNode) -> Self {
        Self::nouveau(
            Genre::Enumeration,
            &e.file_path,
            format!("{}:{}", e.file_path, e.name),
            stable_type_key(&e.file_path, &e.name),
            vec![
                ("name", Value::from(e.name.clone())),
                ("visibility", Value::from(format!("{:?}", e.visibility))),
                ("variants", textes(&e.variants)),
                ("line_start", ligne(e.line_start)),
                ("line_end", ligne(e.line_end)),
                ("docstring", ou_vide(&e.docstring)),
            ],
        )
    }

    pub(super) fn bloc_impl(i: &ImplNode) -> Self {
        let du_trait = i.trait_name.as_deref();
        Self::nouveau(
            Genre::Impl,
            &i.file_path,
            format!(
                "{}:impl:{}:{}",
                i.file_path,
                i.for_type,
                du_trait.unwrap_or("self")
            ),
            stable_impl_key(&i.file_path, &i.for_type, du_trait),
            vec![
                ("for_type", Value::from(i.for_type.clone())),
                ("trait_name", ou_vide(&i.trait_name)),
                ("generics", textes(&i.generics)),
                ("where_clause", ou_vide(&i.where_clause)),
                ("line_start", ligne(i.line_start)),
                ("line_end", ligne(i.line_end)),
            ],
        )
    }

    pub(super) fn import(i: &ImportNode) -> Self {
        Self::nouveau(
            Genre::Import,
            &i.file_path,
            format!("{}:{}:{}", i.file_path, i.line, i.path),
            stable_import_key(&i.file_path, &i.path, i.occurrence),
            vec![
                ("path", Value::from(i.path.clone())),
                ("alias", ou_vide(&i.alias)),
                ("items", textes(&i.items)),
                ("line", ligne(i.line)),
                ("occurrence", ligne(i.occurrence)),
            ],
        )
    }

    fn texte(&self, cle: &str) -> &str {
        let trouvee = self.proprietes.iter().find(|(c, _)| *c == cle);
        trouvee.and_then(|(_, v)| v.as_str()).unwrap_or_default()
    }
}

// ============================================================================
// What is read
// ============================================================================

/// A property of a node, when it is a text.
pub(super) fn texte(db: &ObrainDB, noeud: NodeId, cle: &str) -> Option<String> {
    let valeur = db
        .store()
        .get_node_property(noeud, &PropertyKey::new(cle))?;
    valeur.as_str().map(str::to_string)
}

/// The symbols of a file, those that a stop cut included.
pub(super) fn enfants(db: &ObrainDB, fichier: NodeId) -> Vec<(NodeId, Genre)> {
    let store = db.store();
    let enfants: BTreeMap<NodeId, Genre> = store
        .edges_from(fichier, Direction::Outgoing)
        .into_iter()
        .filter_map(|(noeud, arete)| {
            let relation = store.edge_type(arete)?;
            let genre = Genre::du_noeud(db, noeud)?;
            (genre.relation() == relation.as_str()).then_some((noeud, genre))
        })
        .collect();
    enfants.into_iter().collect()
}

/// What a file holds, by what designates it. Of two nodes of one name or of one key, the oldest first.
#[derive(Default)]
pub(super) struct Contenu {
    par_id: HashMap<(Genre, String), NodeId>,
    par_cle: HashMap<(Genre, String), Vec<NodeId>>,
    par_nom: HashMap<(Genre, String), Vec<NodeId>>,
}

impl Contenu {
    fn lire(db: &ObrainDB, fichier: NodeId) -> Self {
        let mut contenu = Self::default();
        for (noeud, genre) in enfants(db, fichier) {
            if let Some(id) = texte(db, noeud, ID) {
                contenu.par_id.insert((genre, id), noeud);
            }
            if let Some(cle) = texte(db, noeud, "stable_key") {
                contenu.par_cle.entry((genre, cle)).or_default().push(noeud);
            }
            if let Some(nom) = texte(db, noeud, "name") {
                contenu.par_nom.entry((genre, nom)).or_default().push(noeud);
            }
        }
        contenu
    }

    pub(super) fn de_cet_id(&self, genre: Genre, id: &str) -> Option<NodeId> {
        self.par_id.get(&(genre, id.to_string())).copied()
    }

    /// The symbols of this kind and of this name, the oldest first.
    pub(super) fn de_ce_nom(&self, genre: Genre, nom: &str) -> &[NodeId] {
        let trouves = self.par_nom.get(&(genre, nom.to_string()));
        trouves.map_or(&[], Vec::as_slice)
    }
}

/// A symbol found by its name.
#[derive(Clone)]
pub(super) struct Homonyme {
    pub(super) noeud: NodeId,
    pub(super) genre: Genre,
    pub(super) fichier: String,
    pub(super) projet: String,
}

/// What a section reads of the graph, each thing once.
pub(super) struct Regard<'a> {
    pub(super) db: &'a ObrainDB,
    contenus: HashMap<NodeId, Rc<Contenu>>,
    homonymes: HashMap<String, Rc<Vec<Homonyme>>>,
}

impl<'a> Regard<'a> {
    pub(super) fn sur(db: &'a ObrainDB) -> Self {
        Self {
            db,
            contenus: HashMap::new(),
            homonymes: HashMap::new(),
        }
    }

    pub(super) fn contenu(&mut self, fichier: NodeId) -> Rc<Contenu> {
        let db = self.db;
        let lu = || Rc::new(Contenu::lire(db, fichier));
        self.contenus.entry(fichier).or_insert_with(lu).clone()
    }

    /// The functions, structs, traits and enums of this name in the whole base, the oldest first. The
    /// engine keeps the names indexed; the first search after a stop builds that index again.
    pub(super) fn homonymes(&mut self, nom: &str) -> Rc<Vec<Homonyme>> {
        if let Some(connus) = self.homonymes.get(nom) {
            return connus.clone();
        }
        let trouves = Rc::new(homonymes(self.db, nom));
        self.homonymes.insert(nom.to_string(), trouves.clone());
        trouves
    }
}

/// See [`Regard::homonymes`].
pub(super) fn homonymes(db: &ObrainDB, nom: &str) -> Vec<Homonyme> {
    let mut noeuds = db.find_nodes_by_property("name", &Value::from(nom.to_string()));
    noeuds.sort_unstable();
    let decrire = |noeud| {
        Some(Homonyme {
            noeud,
            genre: Genre::du_noeud(db, noeud)?,
            fichier: texte(db, noeud, "file_path").unwrap_or_default(),
            projet: texte(db, noeud, "project_id").unwrap_or_default(),
        })
    };
    noeuds.into_iter().filter_map(decrire).collect()
}

/// The edges of one type that leave a node, by where they lead.
pub(super) fn sorties(
    db: &ObrainDB,
    noeud: NodeId,
    relation: &str,
) -> HashMap<NodeId, obrain_common::types::EdgeId> {
    let store = db.store();
    store
        .edges_from(noeud, Direction::Outgoing)
        .into_iter()
        .filter(|(_, arete)| store.edge_type(*arete).as_deref() == Some(relation))
        .collect()
}

// ============================================================================
// The match between the symbols of a file and its nodes
// ============================================================================

/// The node that a rule gives to a symbol, of those that no other has.
type Regle<'a> = &'a dyn Fn(&Symbole, &HashSet<NodeId>) -> Option<NodeId>;

/// The node of each symbol, `None` for one to create; and the nodes whose place another symbol takes.
fn apparier(contenu: &Contenu, symboles: &[Symbole]) -> (Vec<Option<NodeId>>, Vec<NodeId>) {
    let de_l_id = |s: &Symbole| contenu.de_cet_id(s.genre, &s.id);
    let de_la_cle = |s: &Symbole| {
        let trouves = contenu.par_cle.get(&(s.genre, s.cle.clone()));
        trouves.map_or(&[][..], Vec::as_slice)
    };
    let mut noeuds: Vec<Option<NodeId>> = vec![None; symboles.len()];
    let mut pris: HashSet<NodeId> = HashSet::new();
    // Same key and same place, then same key, then same place.
    let regles: [Regle<'_>; 3] = [
        &|s, _| de_l_id(s).filter(|n| de_la_cle(s).contains(n)),
        &|s, pris| de_la_cle(s).iter().find(|n| !pris.contains(n)).copied(),
        &|s, pris| de_l_id(s).filter(|n| !pris.contains(n)),
    ];
    for regle in regles {
        for (noeud, symbole) in noeuds.iter_mut().zip(symboles) {
            if noeud.is_none() {
                *noeud = regle(symbole, &pris).inspect(|n| {
                    pris.insert(*n);
                });
            }
        }
    }
    let evinces = symboles.iter().filter_map(de_l_id);
    let evinces: HashSet<NodeId> = evinces.filter(|n| !pris.contains(n)).collect();
    (noeuds, evinces.into_iter().collect())
}

/// Of these properties, those that the node does not have as they are.
fn a_changer(
    db: &ObrainDB,
    noeud: NodeId,
    voulues: Vec<(&'static str, Value)>,
) -> Vec<(&'static str, Value)> {
    let lu = db.get_node(noeud);
    let tenue = |cle: &str| lu.as_ref().and_then(|n| n.get_property(cle));
    let differe = |(cle, voulue): &(&'static str, Value)| match tenue(cle) {
        Some(tenue) => tenue != voulue,
        None => !matches!(voulue, Value::Null),
    };
    voulues.into_iter().filter(differe).collect()
}

// ============================================================================
// The writes
// ============================================================================

/// A file as a section needs it.
#[derive(Clone)]
pub(super) struct FichierVise {
    pub(super) noeud: NodeId,
    /// Its `project_id`, which its symbols carry as well.
    projet: String,
}

/// These files, every one of them in the base; refused by name otherwise.
fn fichiers_vises<'s>(
    etat: &Etat,
    methode: &'static str,
    chemins: impl Iterator<Item = &'s str>,
) -> Result<HashMap<String, FichierVise>> {
    let mut vises = HashMap::new();
    for chemin in chemins {
        if vises.contains_key(chemin) {
            continue;
        }
        let fichier = etat.code.fichiers.get(chemin).ok_or_else(|| {
            anyhow!(
                "{methode} : le fichier {chemin} n'est pas dans la base, ses symboles n'y auraient \
                 pas de place ; écrire d'abord le fichier. Rien n'a été écrit"
            )
        })?;
        if etat.code.quarantaine.contains(chemin) {
            bail!(
                "{methode} : le chemin {chemin} a un second nœud File, en quarantaine ; ses \
                 symboles iraient sous l'un des deux. Réparer la base, puis rouvrir"
            );
        }
        let projet = fichier.valeur.project_id;
        vises.insert(
            chemin.to_string(),
            FichierVise {
                noeud: fichier.noeud,
                projet: projet.map(|p| p.to_string()).unwrap_or_default(),
            },
        );
    }
    Ok(vises)
}

/// The last word on each symbol, by sections.
fn sections(symboles: Vec<Symbole>) -> Vec<Vec<Symbole>> {
    let mut rangs: HashMap<(Genre, String), (String, usize)> = HashMap::new();
    let mut ordre: Vec<String> = Vec::new();
    let mut par_fichier: HashMap<String, Vec<Symbole>> = HashMap::new();
    for symbole in symboles {
        let fichier = symbole.fichier.clone();
        let groupe = par_fichier.entry(fichier.clone()).or_insert_with(|| {
            ordre.push(fichier.clone());
            Vec::new()
        });
        match rangs.get(&(symbole.genre, symbole.id.clone())) {
            Some((_, rang)) => groupe[*rang] = symbole,
            None => {
                rangs.insert((symbole.genre, symbole.id.clone()), (fichier, groupe.len()));
                groupe.push(symbole);
            }
        }
    }
    let mut sections: Vec<Vec<Symbole>> = Vec::new();
    for fichier in ordre {
        let mut reste = par_fichier.remove(&fichier).unwrap_or_default();
        while !reste.is_empty() {
            let suite = reste.split_off(reste.len().min(PAR_FICHIER));
            match sections.last_mut() {
                Some(s) if s.len() + reste.len() <= PAR_SECTION => s.append(&mut reste),
                _ => sections.push(reste),
            }
            reste = suite;
        }
    }
    sections
}

/// What to do of a symbol.
enum Geste {
    Creer(Symbole),
    Reecrire(NodeId, Vec<(&'static str, Value)>),
}

/// What to do of a file.
struct Travail {
    fichier: FichierVise,
    evinces: Vec<NodeId>,
    gestes: Vec<Geste>,
    /// The `impl` blocks whose links are to draw: the rank of their gesture when they are created now.
    liens: Vec<LiensImpl>,
}

/// Where an `impl` block leads.
struct LiensImpl {
    bloc: Bloc,
    vers: Vec<(NodeId, &'static str)>,
    /// The trait that no file of the base declares.
    externe: Option<TraitExterne>,
}

enum Bloc {
    Tenu(NodeId),
    /// The rank of the gesture that creates it.
    ACreer(usize),
}

/// The trait of an `impl` block that no indexed file declares: one node for the whole base.
#[derive(Clone)]
struct TraitExterne {
    id: String,
    noeud: Option<NodeId>,
    proprietes: Vec<(&'static str, Value)>,
}

impl ObrainGraphStore {
    /// Creates or rewrites these symbols under their files.
    pub(super) async fn ecrire_symboles(
        &self,
        methode: &'static str,
        symboles: Vec<Symbole>,
    ) -> Result<()> {
        // Every file is there, or nothing is written: not even the first section.
        self.lire(|_, etat| {
            fichiers_vises(etat, methode, symboles.iter().map(|s| s.fichier.as_str()))
        })?;
        for section in sections(symboles) {
            self.ecrire_le_code(move |w: &mut Ecriture<'_>| ecrire_la_section(w, methode, section))
                .await?;
        }
        Ok(())
    }
}

fn ecrire_la_section(
    w: &mut Ecriture<'_>,
    methode: &'static str,
    section: Vec<Symbole>,
) -> Result<()> {
    let travaux = {
        let etat = w.index()?;
        let vises = fichiers_vises(&etat, methode, section.iter().map(|s| s.fichier.as_str()))?;
        let mut par_fichier: BTreeMap<String, Vec<Symbole>> = BTreeMap::new();
        for symbole in section {
            let groupe = par_fichier.entry(symbole.fichier.clone()).or_default();
            groupe.push(symbole);
        }
        let mut regard = Regard::sur(w.db);
        let preparer = |(chemin, symboles): (String, Vec<Symbole>)| {
            preparer(&etat, &mut regard, vises[&chemin].clone(), symboles)
        };
        let travaux: Vec<Travail> = par_fichier.into_iter().map(preparer).collect();
        travaux
    };
    ecritures(w, |w| {
        let mut externes: HashMap<String, NodeId> = HashMap::new();
        for travail in travaux {
            ecrire_un_fichier(w, travail, &mut externes)?;
        }
        Ok(())
    })
}

/// Reads everything that decides, and writes nothing.
fn preparer(
    etat: &Etat,
    regard: &mut Regard<'_>,
    fichier: FichierVise,
    symboles: Vec<Symbole>,
) -> Travail {
    let contenu = regard.contenu(fichier.noeud);
    let (noeuds, evinces) = apparier(&contenu, &symboles);
    let mut gestes = Vec::new();
    let mut liens = Vec::new();
    for (symbole, noeud) in symboles.into_iter().zip(noeuds) {
        let bloc = match noeud {
            Some(noeud) => Bloc::Tenu(noeud),
            None => Bloc::ACreer(gestes.len()),
        };
        if symbole.genre == Genre::Impl {
            liens.extend(liens_d_un_impl(etat, regard, &contenu, &symbole, bloc));
        }
        match noeud {
            None => gestes.push(Geste::Creer(symbole)),
            Some(noeud) => {
                let mut voulues = symbole.proprietes;
                voulues.push(("project_id", Value::from(fichier.projet.clone())));
                voulues.push((ID, Value::from(symbole.id)));
                let changees = a_changer(regard.db, noeud, voulues);
                if !changees.is_empty() {
                    gestes.push(Geste::Reecrire(noeud, changees));
                }
            }
        }
    }
    Travail {
        fichier,
        evinces,
        gestes,
        liens,
    }
}

/// The links that an `impl` block lacks: to the type it is for, to its trait.
///
/// The type is the one its file declares, else one that the project declares; the trait is every one
/// of that name that a file declares, else the one node that stands for a trait from elsewhere. As
/// Neo4j; of several types of one name in the project, the last one written.
fn liens_d_un_impl(
    etat: &Etat,
    regard: &mut Regard<'_>,
    contenu: &Contenu,
    bloc: &Symbole,
    noeud: Bloc,
) -> Option<LiensImpl> {
    let types = [Genre::Structure, Genre::Enumeration];
    let pour = bloc.texte("for_type");
    let du_fichier = format!("{}:{pour}", bloc.fichier);
    let du_fichier = types
        .iter()
        .find_map(|g| contenu.de_cet_id(*g, &du_fichier));
    let vise = du_fichier.or_else(|| {
        let projets = etat.code.projets_du_fichier(&bloc.fichier);
        let homonymes = regard.homonymes(pour);
        types.iter().find_map(|genre| {
            let convient =
                |h: &&Homonyme| h.genre == *genre && projets.iter().any(|p| p.contains(&h.fichier));
            homonymes.iter().rev().find(convient).map(|h| h.noeud)
        })
    });
    let mut vers: Vec<(NodeId, &'static str)> = vise.into_iter().map(|n| (n, POUR)).collect();
    let mut externe = None;
    let nom = bloc.texte("trait_name");
    // `""` is stored for an inherent block; a block of an empty trait name is one as well.
    if !nom.is_empty() {
        let homonymes = regard.homonymes(nom);
        let declares = homonymes
            .iter()
            .filter(|h| h.genre == Genre::Trait && !est_externe(regard.db, h.noeud));
        vers.extend(declares.map(|h| (h.noeud, REALISE)));
        if !vers.iter().any(|(_, relation)| *relation == REALISE) {
            externe = Some(trait_externe(regard, nom));
        }
    }
    if let Bloc::Tenu(noeud) = noeud {
        let deja = |relation: &str| sorties(regard.db, noeud, relation);
        let (pour, realise) = (deja(POUR), deja(REALISE));
        vers.retain(|(n, relation)| {
            let tenus = if *relation == POUR { &pour } else { &realise };
            !tenus.contains_key(n)
        });
        // The node is there and linked, and its source is known: nothing to do.
        externe = externe.filter(|e| {
            !e.proprietes.is_empty() || !e.noeud.is_some_and(|n| realise.contains_key(&n))
        });
    }
    (!vers.is_empty() || externe.is_some()).then_some(LiensImpl {
        bloc: noeud,
        vers,
        externe,
    })
}

pub(super) fn est_externe(db: &ObrainDB, noeud: NodeId) -> bool {
    let externe = db
        .store()
        .get_node_property(noeud, &PropertyKey::new("is_external"));
    externe.and_then(|v| v.as_bool()).unwrap_or(false)
}

/// The node of a trait that no file declares, or what it takes to create it.
fn trait_externe(regard: &mut Regard<'_>, chemin: &str) -> TraitExterne {
    let id = format!("external:trait:{chemin}");
    let (nom, source) = Neo4jClient::parse_trait_path(chemin);
    let db = regard.db;
    let homonymes = regard.homonymes(&nom);
    let tenu = homonymes.iter().find(|h| {
        h.genre == Genre::Trait && texte(db, h.noeud, ID).as_deref() == Some(id.as_str())
    });
    if let Some(tenu) = tenu {
        // A source that was not known then, and is now.
        let inconnue = texte(db, tenu.noeud, "source").as_deref() == Some("unknown");
        let precisee = inconnue && source != "unknown";
        return TraitExterne {
            id,
            noeud: Some(tenu.noeud),
            proprietes: precisee
                .then(|| ("source", Value::from(source)))
                .into_iter()
                .collect(),
        };
    }
    TraitExterne {
        id,
        noeud: None,
        proprietes: vec![
            ("stable_key", Value::from(stable_external_trait_key(chemin))),
            ("name", Value::from(nom)),
            ("full_path", Value::from(chemin.to_string())),
            ("is_external", Value::from(true)),
            ("source", Value::from(source)),
            ("visibility", Value::from("public")),
            ("generics", textes(&[])),
            ("file_path", Value::from("")),
            ("line_start", ligne(0)),
            ("line_end", ligne(0)),
        ],
    }
}

/// The writes of a file. Inside [`ecritures`].
fn ecrire_un_fichier(
    w: &mut Ecriture<'_>,
    travail: Travail,
    externes: &mut HashMap<String, NodeId>,
) -> Result<()> {
    let Travail {
        fichier,
        evinces,
        gestes,
        liens,
    } = travail;
    let rien = evinces.is_empty() && gestes.is_empty() && liens.is_empty();
    if rien {
        return Ok(());
    }
    commencer(w, fichier.noeud)?;
    for noeud in evinces {
        supprimer_un_symbole(w, noeud)?;
    }
    let mut noeuds = Vec::with_capacity(gestes.len());
    for geste in gestes {
        noeuds.push(match geste {
            Geste::Creer(symbole) => creer(w, &fichier, symbole)?,
            Geste::Reecrire(noeud, changees) => {
                reecrire(w, noeud, changees)?;
                noeud
            }
        });
    }
    for LiensImpl {
        bloc,
        vers,
        externe,
    } in liens
    {
        let bloc = match bloc {
            Bloc::Tenu(noeud) => noeud,
            Bloc::ACreer(rang) => noeuds[rang],
        };
        for (noeud, relation) in vers {
            w.etape()?;
            let _ = w.db.create_edge(bloc, noeud, relation);
        }
        if let Some(externe) = externe {
            lier_au_trait_externe(w, bloc, externe, externes)?;
        }
    }
    finir(w, fichier.noeud)
}

/// Says that the symbols of this file are being written: see the module header.
pub(super) fn commencer(w: &mut Ecriture<'_>, fichier: NodeId) -> Result<()> {
    w.etape()?;
    w.poser(fichier, EN_COURS, Value::from(true));
    Ok(())
}

pub(super) fn finir(w: &mut Ecriture<'_>, fichier: NodeId) -> Result<()> {
    w.etape()?;
    w.db.remove_node_property(fichier, EN_COURS);
    Ok(())
}

fn creer(w: &mut Ecriture<'_>, fichier: &FichierVise, symbole: Symbole) -> Result<NodeId> {
    w.etape()?;
    let noeud = w.db.create_node(&[symbole.genre.etiquette()]);
    w.etape()?;
    let _ =
        w.db.create_edge(fichier.noeud, noeud, symbole.genre.relation());
    let mut proprietes = symbole.proprietes;
    proprietes.push(("project_id", Value::from(fichier.projet.clone())));
    poser_puis_nommer(w, noeud, proprietes, symbole.id)?;
    Ok(noeud)
}

/// The properties of a new symbol, `id` the last.
fn poser_puis_nommer(
    w: &mut Ecriture<'_>,
    noeud: NodeId,
    proprietes: Vec<(&'static str, Value)>,
    id: String,
) -> Result<()> {
    for (cle, valeur) in proprietes {
        if !matches!(valeur, Value::Null) {
            w.etape()?;
            w.poser(noeud, cle, valeur);
        }
    }
    w.etape()?;
    w.poser(noeud, ID, Value::from(id));
    Ok(())
}

/// Rewrites these properties of a symbol, all of them or none after a stop.
fn reecrire(
    w: &mut Ecriture<'_>,
    noeud: NodeId,
    changees: Vec<(&'static str, Value)>,
) -> Result<()> {
    let entiere = serde_json::to_string(&changees)?;
    w.etape()?;
    w.poser(noeud, MISE_A_JOUR, Value::from(entiere));
    for (cle, valeur) in changees {
        w.etape()?;
        w.poser(noeud, cle, valeur);
    }
    w.etape()?;
    w.db.remove_node_property(noeud, MISE_A_JOUR);
    Ok(())
}

/// A symbol goes with its edges. Its file must say that it is being written: see the module header.
pub(super) fn supprimer_un_symbole(w: &mut Ecriture<'_>, noeud: NodeId) -> Result<()> {
    w.etape()?;
    w.db.remove_node_property(noeud, ID);
    detacher(w, noeud)
}

fn lier_au_trait_externe(
    w: &mut Ecriture<'_>,
    bloc: NodeId,
    externe: TraitExterne,
    crees: &mut HashMap<String, NodeId>,
) -> Result<()> {
    let tenu = externe.noeud.or_else(|| crees.get(&externe.id).copied());
    let noeud = match (tenu, externe.noeud) {
        // Two blocks of one section that ask for the same trait: the first one created it.
        (Some(noeud), None) => noeud,
        (Some(noeud), Some(_)) => {
            for (cle, valeur) in externe.proprietes {
                w.etape()?;
                w.poser(noeud, cle, valeur);
            }
            noeud
        }
        (None, _) => {
            w.etape()?;
            let noeud = w.db.create_node(&[Genre::Trait.etiquette()]);
            poser_puis_nommer(w, noeud, externe.proprietes, externe.id.clone())?;
            crees.insert(externe.id, noeud);
            noeud
        }
    };
    if !sorties(w.db, bloc, REALISE).contains_key(&noeud) {
        w.etape()?;
        let _ = w.db.create_edge(bloc, noeud, REALISE);
    }
    Ok(())
}

// ============================================================================
// At open
// ============================================================================

/// Finishes, or undoes, what a stop cut in the symbols of these files. The caller then removes
/// [`EN_COURS`] from them: until it does, the next opening starts again.
pub(super) fn reprendre(db: &ObrainDB, fichiers: &[NodeId], rapport: &mut RapportOuverture) {
    if fichiers.is_empty() {
        return;
    }
    for (symbole, _) in fichiers.iter().flat_map(|f| enfants(db, *f)) {
        trace::achever(db, symbole, rapport);
        if let Some(entiere) = texte(db, symbole, MISE_A_JOUR) {
            let Ok(changees) = serde_json::from_str::<Vec<(String, Value)>>(&entiere) else {
                rapport.en_quarantaine.push(format!(
                    "symbole {symbole:?} : `{MISE_A_JOUR}` illisible, la réécriture commencée reste \
                     telle quelle"
                ));
                continue;
            };
            for (cle, valeur) in changees {
                // hors-poser: at open, before any write; opening makes it durable
                db.set_node_property(symbole, &cle, valeur);
            }
            db.remove_node_property(symbole, MISE_A_JOUR);
            rapport.mises_a_jour_achevees += 1;
        }
    }
    // Wherever it is: a creation cut before its edge is under no file.
    let id = PropertyKey::new(ID);
    for genre in Genre::TOUS {
        for symbole in db.store().nodes_by_label(genre.etiquette()) {
            let nomme = db.store().get_node_property(symbole, &id);
            if nomme.is_none_or(|v| matches!(v, Value::Null)) {
                supprimer_a_l_ouverture(db, symbole);
                rapport.brouillons_supprimes += 1;
            }
        }
    }
}
