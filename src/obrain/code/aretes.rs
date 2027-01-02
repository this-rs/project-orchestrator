//! What links the symbols and the files of the code graph on obrain: calls, imports, inheritance, use
//! of a type; and what a commit or a task links to a file. The methods belong to `CodeStore`
//! (`code.rs`) and to `CommitStore` (`commit.rs`), which delegate here. Reference: `src/neo4j/code.rs`,
//! `src/neo4j/commit.rs`.
//!
//! # From a name to a symbol
//!
//! The sync knows who calls, imports or inherits, and the NAME of what is called, imported or
//! inherited. The rules are Neo4j's: the file itself first, then the project; and one symbol, when
//! several have that name. Neo4j takes any (`LIMIT 1`). Here it is the last one written: the same data
//! give the same graph, and a second sync adds nothing. What is not found links nothing, without a
//! word: it is outside of the base.
//!
//! # Rules
//!
//! - **One edge per pair** and per relation, with the properties of the last call (`MERGE`, `SET`); one
//!   that is there, and says the same, is not written again.
//! - **An edge that has properties is written whole** ([`trace::tracer`]).
//! - **By sections** of [`PAR_SECTION`] links at most, each durable before the next, and as many as the
//!   others can wait for ([`Allure`]).
//!
//! # Differences with the Neo4j adapter
//!
//! - The file of a caller is the one that holds it. Neo4j cuts it from the identifier of the caller at
//!   its last two `:`, and looks in no file for a function whose name has one.
//! - A class that inherits from one of its own name does not inherit from itself: Neo4j links it to
//!   itself when it is alone of that name in its file.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::time::Instant;

use anyhow::Result;
use obrain_common::types::{NodeId, Value};
use uuid::Uuid;

use super::noms::Homonyme;
use super::symboles::{commencer, finir, sorties, Contenu, Genre, Regard, POUR, REALISE};
use super::Etat;
use crate::neo4j::models::FileChangedInfo;
use crate::obrain::task::ecritures;
use crate::obrain::{trace, Allure, Ecriture, ObrainGraphStore};
use crate::parser::noise_filter::is_builtin_call;
use crate::parser::FunctionCall;

pub(in crate::obrain) const APPELLE: &str = "CALLS";
pub(in crate::obrain) const IMPORTE: &str = "IMPORTS";
pub(super) const IMPORTE_SYMBOLE: &str = "IMPORTS_SYMBOL";
pub(super) const HERITE: &str = "EXTENDS";
pub(super) const IMPLEMENTE: &str = "IMPLEMENTS";
pub(super) const UTILISE: &str = "USES_TYPE";
pub(in crate::obrain) const TOUCHE: &str = "TOUCHES";
pub(in crate::obrain) const MODIFIE: &str = "MODIFIES";
/// What links a file to a file, or a symbol to a symbol.
pub(in crate::obrain) const RELATIONS_DU_CODE: [&str; 6] =
    [APPELLE, IMPORTE, HERITE, IMPLEMENTE, REALISE, POUR];

/// The types that an import, or the body of a function, may name.
const TYPES: [Genre; 3] = [Genre::Structure, Genre::Enumeration, Genre::Trait];

/// How many links a section writes at most.
const PAR_SECTION: usize = 1000;

/// Where a name is looked for, past the file that says it.
#[derive(Clone, Copy)]
pub(in crate::obrain) enum Portee {
    /// The symbols that carry this project: what the sync asks for.
    Projet(Uuid),
    /// The symbols of the files that this project contains.
    FichiersDe(Uuid),
    Partout,
}

impl Portee {
    fn admet(self, etat: &Etat, h: &Homonyme) -> bool {
        match self {
            Self::Projet(id) => h.projet.parse() == Ok(id),
            Self::FichiersDe(id) => {
                let fichiers = etat.code.contenus.get(&id);
                fichiers.is_some_and(|f| f.contains(&h.fichier))
            }
            Self::Partout => true,
        }
    }
}

/// A link to draw, by names.
pub(in crate::obrain) enum Demande {
    Appel {
        appelant: String,
        appelee: String,
        portee: Portee,
        confiance: f64,
        raison: String,
    },
    /// From a file to a file.
    Import {
        de: String,
        vers: String,
        chemin: String,
    },
    /// From an import to the type it names.
    SymboleImporte {
        import: String,
        nom: String,
        portee: Portee,
    },
    Heritage {
        classe: String,
        fichier: String,
        parente: String,
        projet: String,
    },
    Implementation {
        classe: String,
        fichier: String,
        interface: String,
        projet: String,
    },
    TypeUtilise {
        fonction: String,
        nom: String,
    },
    /// From a commit to a file that it changed.
    Touche {
        commit: String,
        fichier: FileChangedInfo,
    },
    /// From a task to a file that it modifies.
    Modification {
        tache: Uuid,
        fichier: String,
    },
}

impl Demande {
    pub(super) fn appel(appel: &FunctionCall, projet: Option<Uuid>) -> Self {
        Self::Appel {
            appelant: appel.caller_id.clone(),
            appelee: appel.callee_name.clone(),
            portee: projet.map_or(Portee::Partout, Portee::Projet),
            confiance: appel.confidence,
            raison: appel.reason.clone(),
        }
    }
}

/// A link found: what is written.
struct Lien {
    de: NodeId,
    vers: NodeId,
    relation: &'static str,
    proprietes: Vec<(&'static str, Value)>,
    /// The file of the symbol it leaves, when the link has properties: opening looks there for a link
    /// that a stop cut (`symboles.rs`). The other links that have some leave a file or a commit, which
    /// opening reads anyway.
    fichier: Option<NodeId>,
}

impl ObrainGraphStore {
    /// Draws the links that the base has both ends of.
    pub(in crate::obrain) async fn lier_le_code(&self, demandes: Vec<Demande>) -> Result<()> {
        self.connaitre_les_noms().await?;
        let mut allure = Allure::au_plus(PAR_SECTION);
        let mut reste = demandes.into_iter();
        while reste.len() > 0 {
            let section: Vec<Demande> = reste.by_ref().take(allure.section).collect();
            let combien = section.len();
            let ecrire = move |w: &mut Ecriture<'_>| {
                let debut = Instant::now();
                lier_la_section(w, section)?;
                Ok(debut.elapsed())
            };
            allure.apres(combien, self.ecrire_le_code(ecrire).await?);
        }
        Ok(())
    }
}

fn lier_la_section(w: &mut Ecriture<'_>, section: Vec<Demande>) -> Result<()> {
    let liens = {
        let etat = w.index()?;
        let mut regard = Regard::sur(w.db, &etat);
        // The last word on each pair.
        let mut rangs: HashMap<(NodeId, NodeId, &'static str), usize> = HashMap::new();
        let mut liens: Vec<Lien> = Vec::new();
        for demande in section {
            for lien in trouver(&etat, &mut regard, demande)? {
                match rangs.get(&(lien.de, lien.vers, lien.relation)) {
                    Some(rang) => liens[*rang] = lien,
                    None => {
                        rangs.insert((lien.de, lien.vers, lien.relation), liens.len());
                        liens.push(lien);
                    }
                }
            }
        }
        a_ecrire(w, liens)
    };
    let fichiers: HashSet<NodeId> = liens.iter().filter_map(|(l, _)| l.fichier).collect();
    ecritures(w, |w| {
        for fichier in &fichiers {
            commencer(w, *fichier)?;
        }
        for (lien, tenue) in liens {
            if lien.proprietes.is_empty() {
                w.etape()?;
                let _ = w.db.create_edge(lien.de, lien.vers, lien.relation);
            } else {
                trace::tracer(w, lien.de, lien.vers, lien.relation, tenue, lien.proprietes)?;
            }
        }
        for fichier in &fichiers {
            finir(w, *fichier)?;
        }
        Ok(())
    })
}

/// Of these links, those that the base does not have as they are, with the edge to rewrite if any.
fn a_ecrire(
    w: &Ecriture<'_>,
    liens: Vec<Lien>,
) -> Vec<(Lien, Option<obrain_common::types::EdgeId>)> {
    let mut tenus: HashMap<(NodeId, &'static str), HashMap<NodeId, _>> = HashMap::new();
    liens
        .into_iter()
        .filter_map(|lien| {
            let depart = tenus
                .entry((lien.de, lien.relation))
                .or_insert_with(|| sorties(w.db, lien.de, lien.relation));
            let Some(arete) = depart.get(&lien.vers).copied() else {
                return Some((lien, None));
            };
            let lue = w.db.get_edge(arete);
            let tenue = |cle: &str| lue.as_ref().and_then(|a| a.get_property(cle));
            let differe = lien.proprietes.iter().any(|(c, v)| tenue(c) != Some(v));
            differe.then_some((lien, Some(arete)))
        })
        .collect()
}

/// A symbol designated by its identifier, and the file that holds it.
struct Designe {
    noeud: NodeId,
    fichier: NodeId,
    contenu: Rc<Contenu>,
}

/// The identifier of a symbol starts with the path of its file, then `:`. A path may hold one as well.
fn designer(etat: &Etat, regard: &mut Regard<'_>, genre: Genre, id: &str) -> Option<Designe> {
    id.match_indices(':').rev().find_map(|(fin, _)| {
        let fichier = etat.code.fichiers.get(&id[..fin])?.noeud;
        let contenu = regard.contenu(fichier);
        Some(Designe {
            noeud: contenu.de_cet_id(genre, id)?,
            fichier,
            contenu,
        })
    })
}

/// The last symbol written of this name among those that the scope admits, by the first of these kinds.
fn choisir(
    regard: &mut Regard<'_>,
    genres: &[Genre],
    nom: &str,
    admis: impl Fn(&Homonyme) -> bool,
) -> Option<NodeId> {
    let homonymes = regard.homonymes(nom);
    genres.iter().find_map(|genre| {
        let convient = |h: &&Homonyme| h.genre == *genre && admis(h);
        homonymes.iter().rev().find(convient).map(|h| h.noeud)
    })
}

/// What a request links. A name that is a word of the language calls nothing (`noise_filter`).
fn trouver(etat: &Etat, regard: &mut Regard<'_>, demande: Demande) -> Result<Vec<Lien>> {
    let nu = |de: NodeId, vers: NodeId, relation: &'static str| Lien {
        de,
        vers,
        relation,
        proprietes: Vec::new(),
        fichier: None,
    };
    let noeud = |chemin: &str| etat.code.fichiers.get(chemin).map(|f| f.noeud);
    let trouve: Option<Lien> = match demande {
        Demande::Appel { appelee, .. } if is_builtin_call(&appelee) => None,
        Demande::Appel {
            appelant,
            appelee,
            portee,
            confiance,
            raison,
        } => designer(etat, regard, Genre::Fonction, &appelant).and_then(|appelant| {
            let autre = |n: &NodeId| *n != appelant.noeud;
            let voisines = appelant.contenu.de_ce_nom(Genre::Fonction, &appelee);
            let vers = voisines.iter().rev().copied().find(autre).or_else(|| {
                choisir(regard, &[Genre::Fonction], &appelee, |h| {
                    autre(&h.noeud) && portee.admet(etat, h)
                })
            })?;
            Some(Lien {
                de: appelant.noeud,
                vers,
                relation: APPELLE,
                proprietes: vec![
                    ("confidence", Value::from(confiance)),
                    ("reason", Value::from(raison)),
                ],
                fichier: Some(appelant.fichier),
            })
        }),
        Demande::Import { de, vers, chemin } => {
            etat.code.refus_si_quarantaine(
                "CodeStore::create_import_relationship (quarantaine)",
                [&de, &vers],
            )?;
            noeud(&de).zip(noeud(&vers)).map(|(de, vers)| Lien {
                proprietes: vec![("import_path", Value::from(chemin))],
                ..nu(de, vers, IMPORTE)
            })
        }
        Demande::SymboleImporte {
            import,
            nom,
            portee,
        } => designer(etat, regard, Genre::Import, &import).and_then(|import| {
            let vers = choisir(regard, &TYPES, &nom, |h| portee.admet(etat, h))?;
            Some(nu(import.noeud, vers, IMPORTE_SYMBOLE))
        }),
        Demande::Heritage {
            classe,
            fichier,
            parente,
            projet,
        } => classe_de(etat, regard, &fichier, &classe).and_then(|(classe, contenu)| {
            let voisines = contenu.de_ce_nom(Genre::Structure, &parente);
            let vers = voisines.iter().rev().copied().find(|n| *n != classe);
            let vers = vers.or_else(|| {
                choisir(regard, &[Genre::Structure], &parente, |h| {
                    h.projet == projet && h.fichier != fichier
                })
            })?;
            Some(nu(classe, vers, HERITE))
        }),
        Demande::Implementation {
            classe,
            fichier,
            interface,
            projet,
        } => classe_de(etat, regard, &fichier, &classe).and_then(|(classe, _)| {
            let vers = choisir(regard, &[Genre::Trait], &interface, |h| h.projet == projet)?;
            Some(nu(classe, vers, IMPLEMENTE))
        }),
        Demande::TypeUtilise { fonction, nom } => {
            // Every type of that name, wherever it is.
            let Some(fonction) = designer(etat, regard, Genre::Fonction, &fonction) else {
                return Ok(Vec::new());
            };
            let homonymes = regard.homonymes(&nom);
            let types = homonymes.iter().filter(|h| TYPES.contains(&h.genre));
            return Ok(types
                .map(|h| nu(fonction.noeud, h.noeud, UTILISE))
                .collect());
        }
        Demande::Touche { commit, fichier } => {
            etat.code.refus_si_quarantaine(
                "CommitStore::create_commit_touches (quarantaine)",
                [&fichier.path],
            )?;
            let bouts = etat.commits.noeud_de(&commit)?.zip(noeud(&fichier.path));
            bouts.map(|(de, vers)| {
                // Only what is known: a commit read again without its figures keeps those it had.
                let connu = |cle, n: Option<i64>| Some((cle, Value::from(n.filter(|n| *n >= 0)?)));
                let mut proprietes = vec![("file_path", Value::from(fichier.path))];
                proprietes.extend(connu("additions", fichier.additions));
                proprietes.extend(connu("deletions", fichier.deletions));
                Lien {
                    proprietes,
                    ..nu(de, vers, TOUCHE)
                }
            })
        }
        Demande::Modification { tache, fichier } => {
            etat.code.refus_si_quarantaine(
                "CommitStore::link_task_to_files (quarantaine)",
                [&fichier],
            )?;
            let tache = etat.taches.tache(tache)?.map(|e| e.noeud);
            let bouts = tache.zip(noeud(&fichier));
            bouts.map(|(de, vers)| nu(de, vers, MODIFIE))
        }
    };
    Ok(trouve.into_iter().collect())
}

/// A class of a file, by its name.
fn classe_de(
    etat: &Etat,
    regard: &mut Regard<'_>,
    fichier: &str,
    nom: &str,
) -> Option<(NodeId, Rc<Contenu>)> {
    let contenu = regard.contenu(etat.code.fichiers.get(fichier)?.noeud);
    let classe = contenu.de_ce_nom(Genre::Structure, nom).last().copied()?;
    Some((classe, contenu))
}
