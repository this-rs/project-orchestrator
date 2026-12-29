//! What the analysis of the code takes of the graph, and what it writes on the files and the functions, on
//! obrain. The methods belong to `AnalyticsStore` (`analytics.rs`), which delegates here; the analysis
//! itself is in `src/graph/`. Reference: `src/neo4j/analytics.rs`.
//!
//! # Layout (the Neo4j one)
//!
//! On a file and on a function: `pagerank`, `betweenness`, `community_id`, `clustering_coefficient`,
//! `component_id`. On a file besides:
//!
//! - `community_label`, and the same but the component for all the layers of the graph, each after
//!   `fabric_`;
//! - `structural_dna` and `structural_fingerprint`, two lists of numbers;
//! - what is counted of it: `churn_score`, `commit_count`, `co_change_count`; `knowledge_density`,
//!   `note_count`, `decision_count`; `risk_score`, `risk_level` (`mesures.rs`);
//! - its context card, `cc_*` (`cartes.rs`).
//!
//! `(:File)-[:PREDICTED_LINK {plausibility, suggested_relation, signals, computed_at}]->(:File)`: a link
//! that the analysis finds likely.
//!
//! # Rules
//!
//! - **Only what changes is written**: an analysis of a code that did not move writes nothing.
//! - **By sections** of [`PAR_SECTION`] nodes at most, each durable before the next, so that the others
//!   write in between ([`Allure`]). A stop leaves the nodes that it did not reach as the last analysis
//!   had left them; the next one, which the sync asks for, writes them all.
//! - What is not there is passed over: a file deleted while it was analysed has nothing to be told.
//! - A measure that is no number refuses, before anything is written: the lists are sorted by it.
//!
//! # Differences with the Neo4j adapter
//!
//! - The date of each pass is not written on each node: nobody reads it.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::time::Instant;

use anyhow::{bail, Result};
use chrono::Utc;
use obrain_common::types::{NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::aretes::{APPELLE, HERITE, IMPLEMENTE, IMPORTE};
use super::lectures::{fonctions_de, Lu};
use super::symboles::{enfants, Genre, Regard};
use crate::graph::extraction::synapse_top_k_from_env;
use crate::graph::models::{
    FabricFileAnalyticsUpdate, FileAnalyticsUpdate, FileSignalRecord, FunctionAnalyticsUpdate,
    LinkPrediction, StructuralDnaUpdate, StructuralFingerprintUpdate,
};
use crate::neo4j::analytics::bridge_synapses;
use crate::obrain::note::supprimer_arete;
use crate::obrain::synapse::synapses_de;
use crate::obrain::task::ecritures;
use crate::obrain::vues::{aretes_de_type, texte, voisins};
use crate::obrain::{trace, Allure, Ecriture, Etat, ObrainGraphStore};

/// How many nodes a section writes at most.
pub(super) const PAR_SECTION: usize = 1000;
/// From this weight on, a synapse links the files of its two notes.
const SYNAPSE_FORTE: f64 = 0.3;
pub(super) const PREDIT: &str = "PREDICTED_LINK";

/// What is written on a node.
pub(super) type Mesures = Vec<(&'static str, Value)>;

pub(super) fn nombres(valeurs: &[f64]) -> Value {
    Value::List(
        valeurs
            .iter()
            .copied()
            .map(Value::from)
            .collect::<Vec<_>>()
            .into(),
    )
}

/// Whether every number of a value is one.
pub(super) fn est_finie(valeur: &Value) -> bool {
    match valeur {
        Value::Float64(v) => v.is_finite(),
        Value::List(l) => l.iter().all(est_finie),
        _ => true,
    }
}

/// How the node that a measure is for is found.
type Trouver = fn(&mut Regard<'_>, &Etat, &str) -> Option<NodeId>;

fn le_fichier(_: &mut Regard<'_>, etat: &Etat, chemin: &str) -> Option<NodeId> {
    etat.code.noeud_de(chemin)
}

fn la_fonction(regard: &mut Regard<'_>, etat: &Etat, id: &str) -> Option<NodeId> {
    let fichiers = etat.code.fichiers_possibles(id).into_iter();
    let mut trouvees = fichiers.map(|f| regard.contenu(f).de_cet_id(Genre::Fonction, id));
    trouvees.find_map(|trouvee| trouvee)
}

impl ObrainGraphStore {
    /// Gives each of these its measures (module doc).
    async fn mesurer(&self, mut mesures: Vec<(String, Mesures)>, trouver: Trouver) -> Result<()> {
        for (id, siennes) in &mesures {
            if let Some((cle, valeur)) = siennes.iter().find(|(_, v)| !est_finie(v)) {
                bail!(
                    "`{cle}` de {id} n'est pas un nombre ({valeur:?}) : aucune mesure n'est écrite"
                );
            }
        }
        // The functions of a file follow one another: it is read once.
        mesures.sort_by(|(a, _), (b, _)| a.cmp(b));
        let mut allure = Allure::au_plus(PAR_SECTION);
        let mut suite = mesures.into_iter();
        while suite.len() > 0 {
            let section: Vec<(String, Mesures)> = suite.by_ref().take(allure.section).collect();
            let combien = section.len();
            let ecrire = move |w: &mut Ecriture<'_>| {
                let debut = Instant::now();
                let (db, mut a_poser) = (w.db, Vec::new());
                {
                    let etat = w.index()?;
                    let mut regard = Regard::sur(db, &etat);
                    for (id, mut mesures) in section {
                        let noeud = trouver(&mut regard, &etat, &id);
                        let Some((noeud, lu)) = noeud.and_then(|n| Some((n, db.get_node(n)?)))
                        else {
                            continue;
                        };
                        mesures.retain(|(cle, valeur)| lu.get_property(cle) != Some(valeur));
                        a_poser.extend(mesures.into_iter().map(|(cle, v)| (noeud, cle, v)));
                    }
                }
                ecritures(w, |w| {
                    for (noeud, cle, valeur) in a_poser {
                        w.etape()?;
                        w.poser(noeud, cle, valeur);
                    }
                    Ok(())
                })?;
                Ok(debut.elapsed())
            };
            allure.apres(combien, self.ecrire_le_code(ecrire).await?);
        }
        Ok(())
    }

    pub(in crate::obrain) async fn mesurer_les_fichiers(
        &self,
        mesures: Vec<(String, Mesures)>,
    ) -> Result<()> {
        self.mesurer(mesures, le_fichier).await
    }

    pub(in crate::obrain) async fn ecrire_l_analyse_des_fichiers(
        &self,
        analyses: &[FileAnalyticsUpdate],
    ) -> Result<()> {
        let mesures = |a: &FileAnalyticsUpdate| {
            let mesures = vec![
                ("pagerank", Value::from(a.pagerank)),
                ("betweenness", Value::from(a.betweenness)),
                ("community_id", Value::from(i64::from(a.community_id))),
                ("community_label", Value::from(a.community_label.clone())),
                (
                    "clustering_coefficient",
                    Value::from(a.clustering_coefficient),
                ),
                ("component_id", Value::from(i64::from(a.component_id))),
            ];
            (a.path.clone(), mesures)
        };
        self.mesurer_les_fichiers(analyses.iter().map(mesures).collect())
            .await
    }

    pub(in crate::obrain) async fn ecrire_l_analyse_des_fonctions(
        &self,
        analyses: &[FunctionAnalyticsUpdate],
    ) -> Result<()> {
        let mesures = |a: &FunctionAnalyticsUpdate| {
            let mesures = vec![
                ("pagerank", Value::from(a.pagerank)),
                ("betweenness", Value::from(a.betweenness)),
                ("community_id", Value::from(i64::from(a.community_id))),
                (
                    "clustering_coefficient",
                    Value::from(a.clustering_coefficient),
                ),
                ("component_id", Value::from(i64::from(a.component_id))),
            ];
            (a.id.clone(), mesures)
        };
        self.mesurer(analyses.iter().map(mesures).collect(), la_fonction)
            .await
    }

    pub(in crate::obrain) async fn ecrire_l_analyse_des_couches(
        &self,
        analyses: &[FabricFileAnalyticsUpdate],
    ) -> Result<()> {
        let mesures = |a: &FabricFileAnalyticsUpdate| {
            let label = a.fabric_community_label.clone();
            let mesures = vec![
                ("fabric_pagerank", Value::from(a.fabric_pagerank)),
                ("fabric_betweenness", Value::from(a.fabric_betweenness)),
                (
                    "fabric_community_id",
                    Value::from(i64::from(a.fabric_community_id)),
                ),
                ("fabric_community_label", Value::from(label)),
                (
                    "fabric_clustering_coefficient",
                    Value::from(a.fabric_clustering_coefficient),
                ),
            ];
            (a.path.clone(), mesures)
        };
        self.mesurer_les_fichiers(analyses.iter().map(mesures).collect())
            .await
    }

    pub(in crate::obrain) async fn ecrire_l_adn(&self, adn: &[StructuralDnaUpdate]) -> Result<()> {
        let mesures =
            |a: &StructuralDnaUpdate| (a.path.clone(), vec![("structural_dna", nombres(&a.dna))]);
        self.mesurer_les_fichiers(adn.iter().map(mesures).collect())
            .await
    }

    pub(in crate::obrain) async fn ecrire_les_empreintes(
        &self,
        empreintes: &[StructuralFingerprintUpdate],
    ) -> Result<()> {
        let mesures = |e: &StructuralFingerprintUpdate| {
            let empreinte = nombres(&e.fingerprint);
            (e.path.clone(), vec![("structural_fingerprint", empreinte)])
        };
        self.mesurer_les_fichiers(empreintes.iter().map(mesures).collect())
            .await
    }

    /// Puts these links in the place of all those that were predicted from the files of a project.
    pub(in crate::obrain) async fn ecrire_les_liens_predits(
        &self,
        projet: &str,
        liens: &[LinkPrediction],
    ) -> Result<()> {
        let (projet, liens): (Uuid, _) = (projet.parse()?, liens.to_vec());
        if let Some(lien) = liens.iter().find(|l| !l.plausibility.is_finite()) {
            bail!(
                "plausibilité non finie de {} vers {} : refusée",
                lien.source,
                lien.target
            );
        }
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let (anciens, nouveaux) = {
                let etat = w.index()?;
                let fichiers = etat.code.fichiers_de(projet).into_iter();
                let anciens = fichiers
                    .flat_map(|(_, f)| aretes_de_type(w.db, f, Direction::Outgoing, PREDIT))
                    .map(|(_, arete)| arete);
                // Of two predictions of one link, the last.
                let mut nouveaux: BTreeMap<(NodeId, NodeId), LinkPrediction> = BTreeMap::new();
                for lien in liens {
                    let bouts = [&lien.source, &lien.target].map(|c| etat.code.noeud_de(c));
                    if let [Some(de), Some(vers)] = bouts {
                        nouveaux.insert((de, vers), lien);
                    }
                }
                (anciens.collect::<Vec<_>>(), nouveaux)
            };
            for arete in anciens {
                w.etape()?;
                supprimer_arete(w, arete, "write_predicted_links")?;
            }
            let maintenant = Utc::now().to_rfc3339();
            for ((de, vers), lien) in nouveaux {
                let signaux = lien.signals.iter().map(|(nom, v)| format!("{nom}={v:.4}"));
                let signaux = signaux.collect::<Vec<_>>().join(",");
                let proprietes = vec![
                    ("plausibility", Value::from(lien.plausibility)),
                    ("suggested_relation", Value::from(lien.suggested_relation)),
                    ("signals", Value::from(signaux)),
                    ("computed_at", Value::from(maintenant.clone())),
                ];
                trace::tracer(w, de, vers, PREDIT, None, proprietes)?;
            }
            Ok(())
        })
        .await
    }

    // ------------------------------------------------------------------------
    // What the analysis takes of the graph
    // ------------------------------------------------------------------------

    /// The imports between the files of a project, one that imports itself left aside; between these ones
    /// alone, when some are given.
    pub(in crate::obrain) async fn imports_du_projet(
        &self,
        projet: Uuid,
        parmi: Option<&[String]>,
    ) -> Result<Vec<(String, String)>> {
        let parmi: Option<HashSet<String>> = parmi.map(|p| p.iter().cloned().collect());
        self.lire_le_graphe(
            move |etat| {
                let mut fichiers = etat.code.fichiers_de(projet);
                fichiers.retain(|(c, _)| parmi.as_ref().is_none_or(|p| p.contains(c)));
                Ok(fichiers)
            },
            |db, fichiers| {
                let chemins: HashMap<NodeId, &String> =
                    fichiers.iter().map(|(c, n)| (*n, c)).collect();
                let mut imports = Vec::new();
                for (chemin, fichier) in &fichiers {
                    let importes = voisins(db, *fichier, Direction::Outgoing, IMPORTE).into_iter();
                    let autres = importes.filter(|(n, _)| n != fichier);
                    let importes = autres.filter_map(|(n, _)| chemins.get(&n));
                    imports.extend(importes.map(|importe| (chemin.clone(), importe.to_string())));
                }
                Ok(imports)
            },
        )
        .await
    }

    /// The calls between the functions of a project; between these ones alone, when some are given.
    pub(in crate::obrain) async fn appels_du_projet(
        &self,
        projet: Uuid,
        parmi: Option<&[String]>,
    ) -> Result<Vec<(String, String)>> {
        let parmi: Option<HashSet<String>> = parmi.map(|p| p.iter().cloned().collect());
        self.lire_le_graphe(
            move |etat| Ok(etat.code.fichiers_de(projet)),
            move |db, fichiers| {
                let mut fonctions: Vec<(String, NodeId)> = Vec::new();
                for (_, fichier) in fichiers {
                    let siennes = fonctions_de(db, fichier).into_iter();
                    fonctions.extend(siennes.filter_map(|n| Some((texte(db, n, "id")?, n))));
                }
                fonctions.retain(|(id, _)| parmi.as_ref().is_none_or(|p| p.contains(id)));
                let ids: HashMap<NodeId, &String> =
                    fonctions.iter().map(|(id, n)| (*n, id)).collect();
                let mut appels = Vec::new();
                for (id, fonction) in &fonctions {
                    let appelees = voisins(db, *fonction, Direction::Outgoing, APPELLE).into_iter();
                    let appelees = appelees.filter_map(|(n, _)| ids.get(&n));
                    appels.extend(appelees.map(|appelee| (id.clone(), appelee.to_string())));
                }
                Ok(appels)
            },
        )
        .await
    }

    /// The types of a project that extend or implement one of another file of it, each as the two files.
    /// Two types of a file that follow one of another file count twice.
    pub(in crate::obrain) async fn heritages_entre_fichiers(
        &self,
        projet: Uuid,
        relation: &'static str,
    ) -> Result<Vec<(String, String)>> {
        let liens = self.heritages(projet, vec![relation]).await?;
        let entre = |(enfant, parent, _): Heritage| {
            (enfant.fichier != parent.fichier).then_some((enfant.fichier, parent.fichier))
        };
        Ok(liens.into_iter().filter_map(entre).collect())
    }

    /// The types of a project and those of it that they extend or implement, by identifier, with the
    /// relation.
    pub(in crate::obrain) async fn heritages_du_projet(
        &self,
        projet: Uuid,
    ) -> Result<Vec<(String, String, String)>> {
        let liens = self.heritages(projet, vec![HERITE, IMPLEMENTE]).await?;
        let dire =
            |(enfant, parent, relation): Heritage| (enfant.id, parent.id, relation.to_string());
        Ok(liens.into_iter().map(dire).collect())
    }

    async fn heritages(&self, projet: Uuid, relations: Vec<&'static str>) -> Result<Vec<Heritage>> {
        self.lire_le_graphe(
            move |etat| Ok(etat.code.fichiers_de(projet)),
            move |db, fichiers| {
                let mut types: Vec<(NodeId, TypeDuCode)> = Vec::new();
                for (chemin, fichier) in fichiers {
                    let est_un_type = |g: Genre| matches!(g, Genre::Structure | Genre::Trait);
                    let siens = enfants(db, fichier)
                        .into_iter()
                        .filter(|(_, g)| est_un_type(*g));
                    types.extend(siens.filter_map(|(noeud, _)| {
                        let (id, fichier) = (texte(db, noeud, "id")?, chemin.clone());
                        Some((noeud, TypeDuCode { id, fichier }))
                    }));
                }
                let par_noeud: HashMap<NodeId, &TypeDuCode> =
                    types.iter().map(|(n, t)| (*n, t)).collect();
                let mut heritages = Vec::new();
                for (noeud, enfant) in &types {
                    for relation in &relations {
                        for (parent, _) in voisins(db, *noeud, Direction::Outgoing, relation) {
                            if let Some(parent) = par_noeud.get(&parent) {
                                heritages.push((enfant.clone(), (*parent).clone(), *relation));
                            }
                        }
                    }
                }
                Ok(heritages)
            },
        )
        .await
    }

    /// The files that strong synapses link, through the notes linked to them: from a file of the project.
    /// See [`bridge_synapses`].
    pub(in crate::obrain) async fn synapses_entre_fichiers(
        &self,
        projet: Uuid,
    ) -> Result<Vec<(String, String, f64)>> {
        // One reading held the base for nine seconds, with everybody who wrote behind it.
        let notes = self.lire(|_, etat| {
            let mut notes: BTreeMap<NodeId, Uuid> = BTreeMap::new();
            for (_, fichier) in etat.code.fichiers_de(projet) {
                let liees = etat.notes.lisibles(fichier).map(|n| n.id);
                notes.extend(liees.filter_map(|id| Some((etat.notes.noeud_de(id)?, id))));
            }
            Ok(notes.into_iter().collect::<Vec<_>>())
        })?;
        let synapses = self.lire_par_sections(notes, |db, etat, (noeud, note)| {
            let mut fortes = Vec::new();
            if etat.notes.du_noeud(*noeud) != Some(*note) {
                return Ok(fortes);
            }
            for synapse in synapses_de(db, *noeud, Direction::Outgoing)? {
                let (autre, poids) = (etat.notes.du_noeud(synapse.vers), synapse.poids()?);
                let autre = autre.filter(|_| poids >= SYNAPSE_FORTE);
                fortes.extend(autre.map(|autre| (*note, autre, poids)));
            }
            Ok(fortes)
        });
        let synapses: Vec<(Uuid, Uuid, f64)> = synapses.await?;
        let liees: BTreeSet<Uuid> = synapses.iter().flat_map(|(a, b, _)| [*a, *b]).collect();
        let contenus = self.lire(|_, etat| Ok(etat.code.contenus_de(projet)))?;
        let liens = self.lire_par_sections(liees.into_iter().collect(), move |db, etat, note| {
            let chemins = etat.notes.fichiers_de(db, *note).into_iter();
            let siens: Vec<_> = chemins.map(|c| (contenus.contains(&c), c)).collect();
            let siens = siens.into_iter().map(|(dedans, c)| (c, dedans)).collect();
            Ok(vec![(note.to_string(), siens)])
        });
        let liens: HashMap<String, Vec<(String, bool)>> = liens.await?.into_iter().collect();
        let synapses: Vec<(String, String, f64)> = synapses
            .into_iter()
            .map(|(a, b, poids)| (a.to_string(), b.to_string(), poids))
            .collect();
        let par_fichier = synapse_top_k_from_env();
        crate::graph::cpu::run_cpu(move || bridge_synapses(&synapses, &liens, par_fichier)).await
    }

    // ------------------------------------------------------------------------
    // What the analysis wrote, read again
    // ------------------------------------------------------------------------

    /// A list of numbers of each file of a project that has it.
    pub(in crate::obrain) async fn nombres_des_fichiers(
        &self,
        projet: &str,
        cle: &'static str,
    ) -> Result<Vec<(String, Vec<f64>)>> {
        let lire = move |db: &ObrainDB, chemin: String, noeud: NodeId| {
            let nombres = Lu::de(db, noeud).nombres(cle)?;
            Some((chemin, nombres))
        };
        self.des_fichiers_de(projet.parse()?, lire).await
    }

    pub(in crate::obrain) async fn adn_du_fichier(
        &self,
        projet: &str,
        chemin: &str,
    ) -> Result<Option<Vec<f64>>> {
        let (projet, chemin): (Uuid, _) = (projet.parse()?, chemin.to_string());
        self.lire_le_graphe_indexe(move |db, etat| {
            let sien = etat.code.est_d_un_de(&[projet], &chemin);
            let noeud = etat.code.noeud_de(&chemin).filter(|_| sien);
            Ok(noeud.and_then(|n| Lu::de(db, n).nombres("structural_dna")))
        })
        .await
    }

    pub(in crate::obrain) async fn signaux_des_fichiers(
        &self,
        projet: &str,
    ) -> Result<Vec<FileSignalRecord>> {
        let lire = |db: &ObrainDB, path: String, noeud: NodeId| {
            let lu = Lu::de(db, noeud);
            let fingerprint = lu.nombres("structural_fingerprint")?;
            Some(FileSignalRecord {
                path,
                fingerprint,
                wl_hash: lu.entier("cc_wl_hash").unwrap_or(0) as u64,
                function_count: fonctions_de(db, noeud).len(),
            })
        };
        self.des_fichiers_de(projet.parse()?, lire).await
    }

    /// What `lire` tells of each file of a project, by path.
    pub(in crate::obrain) async fn des_fichiers_de<R, F>(
        &self,
        projet: Uuid,
        lire: F,
    ) -> Result<Vec<R>>
    where
        R: Send + 'static,
        F: Fn(&ObrainDB, String, NodeId) -> Option<R> + Send + 'static,
    {
        self.lire_le_graphe(
            move |etat| Ok(etat.code.fichiers_de(projet)),
            move |db, fichiers| {
                let dits = fichiers.into_iter().filter_map(|(c, n)| lire(db, c, n));
                Ok(dits.collect())
            },
        )
        .await
    }
}

/// A struct or a trait, by its identifier, with the path of its file.
#[derive(Clone)]
struct TypeDuCode {
    id: String,
    fichier: String,
}

/// A type, the one it follows, and how.
type Heritage = (TypeDuCode, TypeDuCode, &'static str);
