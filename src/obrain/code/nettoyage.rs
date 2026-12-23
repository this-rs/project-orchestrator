//! What leaves the code graph on obrain: a file and its symbols, the files that are gone from the
//! disk, the calls that should not be there, or everything a sync wrote. The methods belong to
//! `CodeStore` (`code.rs`), which delegates here. Reference: `src/neo4j/code.rs`.
//!
//! # Rules
//!
//! - **A file goes with its symbols, whole.** It carries [`SUPPRESSION`] first: opening finishes a
//!   deletion that a stop cut.
//! - **By sections**, each durable before the next: what a stop leaves is a set of whole files, and the
//!   next call takes the rest.
//!
//! # Differences with the Neo4j adapter
//!
//! - The imports of a file go with it. Neo4j leaves their nodes, which nothing leads to any more. They
//!   are not counted among the symbols deleted, so the answers are the same.
//! - `cleanup_sync_data` counts the edges of the code graph and its nodes, as Neo4j; an edge that leads
//!   to the code from elsewhere (a note, a commit, a session) goes as well, uncounted, as there.

use std::collections::HashSet;

use anyhow::Result;
use obrain_common::types::{EdgeId, NodeId, PropertyKey, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::aretes::{APPELLE, HERITE, IMPLEMENTE, IMPORTE, IMPORTE_SYMBOLE, UTILISE};
use super::processus::PROCESSUS;
use super::symboles::{enfants, homonymes, supprimer_un_symbole, Genre, POUR, REALISE};
use super::{IndexCode, CONTIENT, ETIQUETTE_FICHIER};
use crate::neo4j::traits::FeatureGraphStore;
use crate::obrain::task::{detacher, ecritures, supprimer_a_l_ouverture};
use crate::obrain::vues::texte;
use crate::obrain::{Ecriture, ObrainGraphStore, RapportOuverture};
use crate::parser::noise_filter::builtin_names;

/// On a file: it is being deleted, with what it holds.
pub(super) const SUPPRESSION: &str = "_suppression";

/// The relations of the code graph: what `cleanup_sync_data` counts.
const DU_CODE: [&str; 12] = [
    CONTIENT,
    IMPORTE,
    "HAS_IMPORT",
    APPELLE,
    POUR,
    REALISE,
    "INCLUDES_ENTITY",
    IMPORTE_SYMBOLE,
    UTILISE,
    HERITE,
    IMPLEMENTE,
    "STEP_IN_PROCESS",
];

/// How many files a section deletes, or a page of a cleaning reads.
const FICHIERS_PAR_SECTION: usize = 25;
/// How many edges or lone nodes a section takes.
const PAR_SECTION: usize = 1000;

/// What a deletion took.
#[derive(Default)]
struct Emporte {
    /// Without the imports: what Neo4j counts.
    symboles: usize,
    noeuds: usize,
    /// Those of [`DU_CODE`].
    aretes: usize,
}

/// The edges of the code graph at a node, each once.
fn aretes_du_code(db: &ObrainDB, noeud: NodeId) -> usize {
    let store = db.store();
    let aretes = [Direction::Outgoing, Direction::Incoming].into_iter();
    let aretes: HashSet<EdgeId> = aretes
        .flat_map(|sens| store.edges_from(noeud, sens))
        .map(|(_, a)| a)
        .collect();
    let du_code = |a: &&EdgeId| {
        let relation = store.edge_type(**a);
        relation.is_some_and(|r| DU_CODE.contains(&r.as_str()))
    };
    aretes.iter().filter(du_code).count()
}

/// Deletes these files with what they hold. Inside [`ecritures`].
fn supprimer(w: &mut Ecriture<'_>, fichiers: &[NodeId]) -> Result<Emporte> {
    let mut emporte = Emporte::default();
    for fichier in fichiers {
        w.etape()?;
        w.poser(*fichier, SUPPRESSION, Value::from(true));
        for (symbole, genre) in enfants(w.db, *fichier) {
            emporte.symboles += usize::from(genre != Genre::Import);
            emporte.noeuds += 1;
            emporte.aretes += aretes_du_code(w.db, symbole);
            supprimer_un_symbole(w, symbole)?;
        }
        emporte.noeuds += 1;
        emporte.aretes += aretes_du_code(w.db, *fichier);
        detacher(w, *fichier)?;
    }
    Ok(emporte)
}

impl IndexCode {
    /// Forgets files that are no longer in the base.
    fn oublier(&mut self, chemins: &[String]) {
        for chemin in chemins {
            self.desinscrire(chemin);
        }
        for contenus in self.contenus.values_mut() {
            if chemins.iter().any(|c| contenus.contains(c)) {
                let contenus = std::sync::Arc::make_mut(contenus);
                for chemin in chemins {
                    contenus.remove(chemin);
                }
            }
        }
    }
}

impl ObrainGraphStore {
    pub(super) async fn supprimer_un_fichier(&self, chemin: &str) -> Result<()> {
        let chemin = chemin.to_string();
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let noeud = {
                let etat = w.index()?;
                etat.code
                    .refus_si_quarantaine("CodeStore::delete_file (quarantaine)", [&chemin])?;
                etat.code.fichiers.get(&chemin).map(|f| f.noeud)
            };
            let Some(noeud) = noeud else {
                return Ok(());
            };
            w.verifier_vivants(&[noeud], &format!("suppression du fichier {chemin}"))?;
            ecritures(w, |w| supprimer(w, &[noeud]))?;
            w.rendre_durable()?;
            w.index_mut()?.code.oublier(&[chemin]);
            Ok(())
        })
        .await
    }

    /// The files of a project that are not among these paths go. Answers how many, with how many
    /// symbols, and their paths.
    pub(super) async fn supprimer_les_perimes(
        &self,
        projet: Uuid,
        valides: HashSet<String>,
    ) -> Result<(usize, usize, Vec<String>)> {
        // Everything is known, and refused if it has to be, before the first deletion.
        let perimes: Vec<String> = self.lire(|_, etat| {
            let code = &etat.code;
            let perime = |c: &&String| !valides.contains(*c);
            let ecartes = code.quarantaine_contenue.get(&projet);
            let contenus = code.contenus.get(&projet);
            let perimes: Vec<String> = contenus
                .iter()
                .flat_map(|c| c.iter())
                .filter(perime)
                .cloned()
                .collect();
            let ecartes = ecartes.into_iter().flatten().filter(perime);
            code.refus_si_quarantaine(
                "CodeStore::delete_stale_files (quarantaine)",
                ecartes.chain(&perimes),
            )?;
            Ok(perimes)
        })?;
        let mut supprimes = Vec::with_capacity(perimes.len());
        let mut symboles = 0;
        for section in perimes.chunks(FICHIERS_PAR_SECTION) {
            let section = section.to_vec();
            let (partis, emporte) = self
                .ecrire_le_code(move |w: &mut Ecriture<'_>| {
                    // What another call deleted, or took from the project, in the meantime stays out.
                    let vises: Vec<(String, NodeId)> = {
                        let etat = w.index()?;
                        let contenus = etat.code.contenus.get(&projet).cloned().unwrap_or_default();
                        let toujours = section.into_iter().filter(|c| contenus.contains(c));
                        toujours
                            .filter_map(|c| {
                                etat.code.fichiers.get(&c).map(|f| (c.clone(), f.noeud))
                            })
                            .collect()
                    };
                    let (chemins, noeuds): (Vec<String>, Vec<NodeId>) = vises.into_iter().unzip();
                    w.verifier_vivants(&noeuds, "suppression des fichiers périmés")?;
                    let emporte = ecritures(w, |w| supprimer(w, &noeuds))?;
                    w.rendre_durable()?;
                    w.index_mut()?.code.oublier(&chemins);
                    Ok((chemins, emporte))
                })
                .await?;
            symboles += emporte.symboles;
            supprimes.extend(partis);
        }
        Ok((supprimes.len(), symboles, supprimes))
    }

    // ------------------------------------------------------------------------
    // The calls
    // ------------------------------------------------------------------------

    /// Deletes these calls, when they are still there. Answers how many were.
    async fn supprimer_des_appels(&self, appels: Vec<EdgeId>) -> Result<i64> {
        let mut supprimes = 0;
        for section in appels.chunks(PAR_SECTION) {
            let section = section.to_vec();
            supprimes += self
                .ecrire_le_code(move |w: &mut Ecriture<'_>| {
                    ecritures(w, |w| {
                        let mut supprimes = 0;
                        for appel in section {
                            if w.db.store().edge_type(appel).as_deref() == Some(APPELLE) {
                                w.etape()?;
                                w.db.delete_edge(appel);
                                supprimes += 1;
                            }
                        }
                        Ok(supprimes)
                    })
                })
                .await?;
        }
        Ok(supprimes)
    }

    /// The calls that leave the functions of the files, page by page, among which `retenir` chooses.
    async fn appels_a_reprendre(
        &self,
        retenir: fn(&ObrainDB, &Projets, NodeId, EdgeId) -> bool,
    ) -> Result<Vec<EdgeId>> {
        let fichiers = self.lire(|_, etat| {
            let fichiers = etat.code.fichiers.iter();
            let decrire = |(chemin, f): (&String, &super::Fichier)| (chemin.clone(), f.noeud);
            Ok(fichiers.map(decrire).collect::<Vec<_>>())
        })?;
        let mut retenus = Vec::new();
        for page in fichiers.chunks(FICHIERS_PAR_SECTION) {
            let page = page.to_vec();
            let de_la_page = self.lire_le_graphe(
                |etat| Ok(etat.code.contenus.values().cloned().collect::<Vec<_>>()),
                move |db, contenus| {
                    let mut retenus = Vec::new();
                    for (chemin, fichier) in &page {
                        // The projects of the caller's file.
                        let projets: Vec<_> = contenus
                            .iter()
                            .filter(|c| c.contains(chemin))
                            .cloned()
                            .collect();
                        for (fonction, genre) in enfants(db, *fichier) {
                            if genre != Genre::Fonction {
                                continue;
                            }
                            let store = db.store();
                            for (vers, arete) in store.edges_from(fonction, Direction::Outgoing) {
                                if store.edge_type(arete).as_deref() == Some(APPELLE)
                                    && retenir(db, &projets, vers, arete)
                                {
                                    retenus.push(arete);
                                }
                            }
                        }
                    }
                    Ok(retenus)
                },
            );
            retenus.extend(de_la_page.await?);
        }
        Ok(retenus)
    }

    /// The calls whose two ends are not in the same project go.
    pub(super) async fn supprimer_les_appels_entre_projets(&self) -> Result<i64> {
        let ailleurs = |db: &ObrainDB, projets: &Projets, vers: NodeId, _: EdgeId| {
            let fichier = texte(db, vers, "file_path").unwrap_or_default();
            projets.iter().any(|p| !p.contains(&fichier))
        };
        let appels = self.appels_a_reprendre(ailleurs).await?;
        self.supprimer_des_appels(appels).await
    }

    /// The calls to a function that has the name of a word of a language go.
    pub(super) async fn supprimer_les_appels_du_langage(&self) -> Result<i64> {
        let noms: Vec<&'static str> = builtin_names().iter().copied().collect();
        let mut appels = Vec::new();
        for page in noms.chunks(FICHIERS_PAR_SECTION) {
            let page = page.to_vec();
            let de_la_page = self.lire_le_graphe(
                |_| Ok(()),
                move |db, ()| {
                    let store = db.store();
                    let appelees = page.iter().flat_map(|nom| homonymes(db, nom));
                    let appels = appelees
                        .filter(|h| h.genre == Genre::Fonction)
                        .flat_map(|h| store.edges_from(h.noeud, Direction::Incoming))
                        .map(|(_, arete)| arete)
                        .filter(|a| store.edge_type(*a).as_deref() == Some(APPELLE));
                    Ok(appels.collect::<Vec<_>>())
                },
            );
            appels.extend(de_la_page.await?);
        }
        self.supprimer_des_appels(appels).await
    }

    /// The calls drawn before a call had a confidence get the one that is given to a guess.
    pub(super) async fn donner_une_confiance_aux_appels(&self) -> Result<i64> {
        const CONFIANCE: &str = "confidence";
        fn sans_confiance(db: &ObrainDB, arete: EdgeId) -> bool {
            let confiance = PropertyKey::new(CONFIANCE);
            let tenue = db.store().get_edge_property(arete, &confiance);
            tenue.is_none_or(|v| matches!(v, Value::Null))
        }
        let appels = self
            .appels_a_reprendre(|db, _, _, arete| sans_confiance(db, arete))
            .await?;
        let mut repris = 0;
        for section in appels.chunks(PAR_SECTION) {
            let section = section.to_vec();
            repris += self
                .ecrire_le_code(move |w: &mut Ecriture<'_>| {
                    ecritures(w, |w| {
                        let mut repris = 0;
                        for appel in section {
                            let present = w.db.store().edge_type(appel).is_some();
                            if present && sans_confiance(w.db, appel) {
                                // The confidence last: it is what says that the call has one.
                                w.etape()?;
                                w.poser_arete(appel, "reason", Value::from("fuzzy-global"));
                                w.etape()?;
                                w.poser_arete(appel, CONFIANCE, Value::from(0.50));
                                repris += 1;
                            }
                        }
                        Ok(repris)
                    })
                })
                .await?;
        }
        Ok(repris)
    }

    // ------------------------------------------------------------------------
    // Everything
    // ------------------------------------------------------------------------

    /// Everything a sync wrote goes: the files and their symbols, the traits from elsewhere, the
    /// feature graphs, the processes. Answers how many nodes and edges of the code graph.
    pub(super) async fn tout_supprimer(&self) -> Result<i64> {
        let mut partis = 0;
        for graphe in self.list_feature_graphs(None).await? {
            let aretes = graphe.entity_count.unwrap_or(0);
            if self.delete_feature_graph(graphe.id).await? {
                partis += 1 + aretes;
            }
        }
        // Those that opening could not read included.
        loop {
            let emporte = self
                .ecrire_le_code(|w: &mut Ecriture<'_>| {
                    let store = w.db.store();
                    let fichiers =
                        store.nodes_by_label_capped(ETIQUETTE_FICHIER, FICHIERS_PAR_SECTION);
                    if fichiers.is_empty() {
                        return Ok(None);
                    }
                    let chemins = fichiers.iter().filter_map(|f| texte(w.db, *f, "path"));
                    let chemins: Vec<String> = chemins.collect();
                    let emporte = ecritures(w, |w| supprimer(w, &fichiers))?;
                    w.rendre_durable()?;
                    let code = &mut w.index_mut()?.code;
                    code.oublier(&chemins);
                    code.oublier_les_ecartes(&chemins);
                    Ok(Some(emporte))
                })
                .await?;
            let Some(emporte) = emporte else { break };
            partis += (emporte.noeuds + emporte.aretes) as i64;
        }
        // What is under no file: the traits from elsewhere, what another tool may have left.
        for etiquette in Genre::TOUS
            .map(Genre::etiquette)
            .into_iter()
            .chain([PROCESSUS])
        {
            loop {
                let section = self
                    .ecrire_le_code(move |w: &mut Ecriture<'_>| {
                        let seuls = w.db.store().nodes_by_label_capped(etiquette, PAR_SECTION);
                        let mut partis = 0;
                        ecritures(w, |w| {
                            for noeud in &seuls {
                                partis += 1 + aretes_du_code(w.db, *noeud) as i64;
                                detacher(w, *noeud)?;
                            }
                            Ok(())
                        })?;
                        w.rendre_durable()?;
                        w.index_mut()?.code.processus.oublier(&seuls);
                        Ok(partis)
                    })
                    .await?;
                if section == 0 {
                    break;
                }
                partis += section;
            }
        }
        Ok(partis)
    }
}

/// The files of each project of a function.
type Projets = [std::sync::Arc<std::collections::BTreeSet<String>>];

/// At open: these files were being deleted.
pub(super) fn achever(db: &ObrainDB, fichiers: &[NodeId], rapport: &mut RapportOuverture) {
    for fichier in fichiers {
        for (symbole, _) in enfants(db, *fichier) {
            // As a deletion does: a symbol without it is not one, wherever a stop leaves it.
            db.remove_node_property(symbole, "id");
            supprimer_a_l_ouverture(db, symbole);
        }
        supprimer_a_l_ouverture(db, *fichier);
        rapport.suppressions_achevees += 1;
    }
}
