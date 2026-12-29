//! How a project goes, in figures, on obrain: the balance of what is written of it, the health of its code
//! and of its notes, the help that its tasks need, what couples it to another. The methods belong to
//! `AnalyticsStore`, `CodeStore` and `WorkspaceStore` (`analytics.rs`, `code.rs`, `workspace.rs`), which
//! delegate here. The rules are in `src/graph/health.rs`; here it is counted. Reference:
//! `src/neo4j/analytics.rs`, `src/neo4j/workspace.rs`.
//!
//! # Rules
//!
//! - What opening could not read (the report of the opening names it) is not counted: a figure stands for
//!   a whole, that one note more or less does not change. The lists of the other domains refuse.
//! - What reads the synapses waits for the write under way, and holds the next one: a synapse that is
//!   being written has no weight yet. The balance, which every message asks for, reads them by sections,
//!   and the others write in between.
//!
//! # Differences with the Neo4j adapter
//!
//! - A read that fails is an error. There, the learning health counts nothing in its place.
//! - `imported_skills` is always 0: nothing writes from which project a skill comes, there either.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use anyhow::Result;
use obrain_common::types::NodeId;
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::code::changements::CO_CHANGE;
use super::code::{est_orphelin, fonctions_de, forme, Lu, APPELLE, TOUCHE};
use super::decision::effets::AFFECTE;
use super::discussions::{fichiers_dits, DISCUTE};
use super::note::ancres::LIEN;
use super::synapse::synapses_de;
use super::vues::{degre, nombre, texte, voisins};
use super::{lire_l_etat, Etat, ObrainGraphStore};
use crate::analytics::distribution::adaptive_threshold;
use crate::graph::health::{self, Balance, Experience, Identity};
use crate::neo4j::analytics::LearningHealthReport;
use crate::neo4j::models::*;
use crate::notes::{Note, NoteStatus};

/// How many functions the report shows of those that too many others call.
const FONCTIONS_MONTREES: usize = 10;
/// How many files the report shows of those that nothing is linked to.
const ORPHELINS_MONTRES: usize = 20;
/// How many conversations tell how well the next files are foreseen.
const CONVERSATIONS: usize = 10;
/// How many of the last tasks tell how a project goes.
const DERNIERES_TACHES: usize = 20;

fn moyenne(valeurs: impl IntoIterator<Item = f64>) -> Option<f64> {
    let (somme, compte) = valeurs
        .into_iter()
        .fold((0.0, 0), |(s, n), v| (s + v, n + 1));
    (compte > 0).then(|| somme / f64::from(compte))
}

/// The notes of a project, with their nodes.
fn notes_du(etat: &Etat, projet: Uuid) -> Vec<(&Note, NodeId)> {
    let notes = etat.notes.du_projet(projet).into_iter();
    let notes = notes.filter_map(|(id, noeud)| Some((etat.notes.consulter(id)?.0, noeud)));
    notes.collect()
}

fn est_active(note: &Note) -> bool {
    note.status == NoteStatus::Active
}

/// The tasks of the plans of a project.
fn taches_du(etat: &Etat, projet: Uuid) -> Vec<&TaskNode> {
    let plans = etat
        .plans
        .par_id
        .values()
        .filter(|e| e.appartient_a(projet));
    plans
        .flat_map(|e| etat.taches.taches_du_plan(e.plan.id))
        .collect()
}

/// The weights of the synapses that leave these notes, each with the note that it leads to.
fn poids_des_synapses(
    db: &ObrainDB,
    etat: &Etat,
    notes: impl IntoIterator<Item = NodeId>,
) -> Result<Vec<(NodeId, f64)>> {
    let mut synapses = Vec::new();
    for note in notes {
        for synapse in synapses_de(db, note, Direction::Outgoing)? {
            if etat.notes.du_noeud(synapse.vers).is_some() {
                synapses.push((synapse.vers, synapse.poids()?));
            }
        }
    }
    Ok(synapses)
}

fn reseau(db: &ObrainDB, etat: &Etat, projet: Uuid) -> Result<NeuralMetrics> {
    let notes = notes_du(etat, projet);
    let siennes: HashSet<NodeId> = notes.iter().map(|(_, n)| *n).collect();
    let synapses = poids_des_synapses(db, etat, notes.iter().map(|(_, n)| *n))?;
    let mut poids: Vec<f64> = synapses.iter().map(|(_, poids)| *poids).collect();
    poids.sort_by(f64::total_cmp);
    let faible = adaptive_threshold(&poids, 0.25, 0.3);
    let entre_elles = synapses.iter().filter(|(vers, _)| siennes.contains(vers));
    let actives = entre_elles.map(|(_, poids)| *poids).filter(|p| *p >= 0.1);
    let actives: Vec<f64> = actives.collect();
    let faibles = actives.iter().filter(|p| **p < faible).count();
    let fichiers = etat.code.fichiers_de(projet).into_iter();
    let liees = fichiers.flat_map(|(_, n)| etat.notes.lisibles(n).map(|note| note.id));
    let reactivations = notes.iter().map(|(n, _)| n.reactivation_count as f64);
    Ok(NeuralMetrics {
        active_synapses: actives.len() as i64,
        avg_energy: moyenne(actives.iter().copied()).unwrap_or(0.0),
        weak_synapses_ratio: match actives.len() {
            0 => 0.0,
            n => faibles as f64 / n as f64,
        },
        dead_notes_count: notes.iter().filter(|(n, _)| n.energy < 0.05).count() as i64,
        total_notes_count: liees.collect::<HashSet<Uuid>>().len() as i64,
        avg_reactivation_rate: moyenne(reactivations.filter(|n| *n > 0.0)).unwrap_or(0.0),
    })
}

fn compte(db: &ObrainDB, etat: &Etat, projet: Uuid) -> ProjectCounts {
    let fichiers = etat.code.fichiers_de(projet);
    let fonctions = fichiers.iter().map(|(_, n)| fonctions_de(db, *n).len());
    let (mut notes, mut a_revoir) = (BTreeMap::new(), 0);
    for (note, _) in notes_du(etat, projet) {
        *notes.entry(note.note_type.to_string()).or_insert(0) += 1;
        let revoir = matches!(note.status, NoteStatus::NeedsReview | NoteStatus::Stale);
        a_revoir += usize::from(revoir);
    }
    let plans = etat.plans.par_id.values();
    let taches = taches_du(etat, projet);
    let siennes: HashSet<Uuid> = taches.iter().map(|t| t.id).collect();
    let etapes = etat.taches.etapes.values();
    let conversations = etat.projets.projet(projet).into_iter();
    let conversations = conversations.flat_map(|p| etat.chat.du_projet(&p.slug));
    let conversations: Vec<_> = conversations.collect();
    let dites = conversations
        .iter()
        .flat_map(|(_, n)| voisins(db, *n, Direction::Outgoing, DISCUTE));
    let dites: HashSet<NodeId> = dites.map(|(n, _)| n).collect();
    let couts = conversations.iter().filter_map(|(c, _)| c.total_cost_usd);
    ProjectCounts {
        files: fichiers.len(),
        functions: fonctions.sum(),
        notes,
        to_review: a_revoir,
        decisions: etat.decisions.siennes(etat, projet).count(),
        plans: plans.filter(|e| e.appartient_a(projet)).count(),
        tasks: TaskCounts::from_tasks(taches),
        steps: etapes.filter(|e| siennes.contains(&e.tache)).count(),
        milestones: etat.releases.jalons_du_projet(projet).len(),
        releases: etat.releases.versions_du_projet(projet).len(),
        conversations: conversations.len(),
        messages: conversations.iter().map(|(c, _)| c.message_count).sum(),
        cost_usd: crate::utils::total(couts),
        discussed: dites.len(),
    }
}

fn lacunes(db: &ObrainDB, etat: &Etat, projet: Uuid) -> AuditGapsReport {
    let seul = |n: NodeId, relation: &str| degre(db, n, Direction::Outgoing, relation) == 0;
    let notes = notes_du(etat, projet).into_iter();
    let notes = notes.filter(|(_, n)| seul(*n, LIEN));
    let decisions = etat.decisions.siennes(etat, projet);
    let decisions = decisions.filter(|(_, n)| seul(*n, AFFECTE));
    let plans = etat.plans.par_id.values();
    let plans = plans.filter(|e| e.appartient_a(projet)).map(|e| e.noeud);
    let taches = taches_du(etat, projet).into_iter();
    let taches = taches.filter_map(|t| Some(etat.taches.taches.get(&t.id)?.noeud));
    let commits = plans.chain(taches).filter_map(|n| etat.commits.de(n).ok());
    let sans_fichier = |hash: &str| {
        let noeud = etat.commits.noeud_de(hash).ok().flatten();
        noeud.is_some_and(|n| seul(n, TOUCHE))
    };
    // One commit may come of several tasks.
    let commits: BTreeMap<String, String> = commits
        .flatten()
        .filter(|c| sans_fichier(&c.hash))
        .map(|c| (c.hash, c.message))
        .collect();
    let skills = etat.skills.vides(projet);
    health::gaps([
        notes
            .map(|(n, _)| (n.id.to_string(), n.content.clone()))
            .collect(),
        decisions
            .map(|(d, _)| (d.id.to_string(), d.description.clone()))
            .collect(),
        commits.into_iter().collect(),
        skills.map(|s| (s.id.to_string(), s.name.clone())).collect(),
    ])
}

/// How well what a conversation discussed tells what the next one will: the files that change with it.
fn previsions(db: &ObrainDB, etat: &Etat, projet: Uuid) -> PredictionAccuracy {
    let conversations = etat.projets.projet(projet).into_iter();
    let conversations = conversations.flat_map(|p| etat.chat.du_projet(&p.slug));
    let dits = conversations
        .take(CONVERSATIONS)
        .map(|(_, n)| fichiers_dits(db, n));
    let dits: Vec<BTreeSet<NodeId>> = dits.collect();
    let (mut hits, mut total, mut suivies) = (0, 0, 0);
    // The last one first: each is foreseen from the one after it.
    for paire in dits.windows(2) {
        let (suivante, precedente) = (&paire[0], &paire[1]);
        if suivante.is_empty() || precedente.is_empty() {
            continue;
        }
        let changent = precedente
            .iter()
            .flat_map(|n| voisins(db, *n, Direction::Both, CO_CHANGE));
        let prevus: BTreeSet<NodeId> = changent.map(|(n, _)| n).collect();
        hits += suivante.intersection(&prevus).count() as i64;
        total += suivante.len() as i64;
        suivies += 1;
    }
    PredictionAccuracy {
        hits,
        total,
        accuracy: if total > 0 {
            hits as f64 / total as f64
        } else {
            0.0
        },
        sessions_analyzed: suivies,
    }
}

impl ObrainGraphStore {
    /// Reads one state of the base, the synapses included.
    async fn compter<R: Send + 'static>(
        &self,
        compter: impl Fn(&ObrainDB, &Etat) -> Result<R> + Send + 'static,
    ) -> Result<R> {
        self.lire_un_etat_du_graphe(0, move |interne| {
            compter(&interne.db, &*lire_l_etat(interne)?)
        })
        .await
    }

    /// The balance of a project, by sections: every message of a conversation asks for it, and all the
    /// synapses of a project take seconds to read when they are not in memory.
    async fn equilibre(&self, projet: Uuid) -> Result<Balance> {
        let (fichiers, notes, mut equilibre) = self.lire(|_, etat| {
            let (fichiers, notes) = (etat.code.fichiers_de(projet), notes_du(etat, projet));
            let taches = taches_du(etat, projet).into_iter().map(|t| t.id).collect();
            let decisions = etat.decisions.comptees(&taches);
            let cicatrices = notes.iter().map(|(n, _)| n.scar_intensity);
            let cicatrices = cicatrices.chain(decisions.iter().map(|d| d.scar_intensity));
            let equilibre = Balance {
                files: fichiers.len() as i64,
                notes: notes.iter().filter(|(n, _)| est_active(n)).count() as i64,
                files_with_decisions: 0,
                decisions: decisions.len() as i64,
                synapses: 0,
                hotspots: 0,
                covered_hotspots: 0,
                scarred: cicatrices.filter(|c| *c > 0.0).count() as i64,
            };
            let fichiers: Vec<NodeId> = fichiers.into_iter().map(|(_, n)| n).collect();
            let notes: Vec<NodeId> = notes.into_iter().map(|(_, n)| n).collect();
            Ok((fichiers, notes, equilibre))
        })?;
        let fichiers = self.lire_par_sections(fichiers, |db, etat, fichier| {
            let affecte = degre(db, *fichier, Direction::Incoming, AFFECTE) > 0;
            let changeant = nombre(db, *fichier, "churn_score") > Some(0.5);
            let couvert = changeant && etat.notes.lisibles(*fichier).any(est_active);
            Ok(vec![(affecte, changeant, couvert)])
        });
        for (affecte, changeant, couvert) in fichiers.await? {
            equilibre.files_with_decisions += i64::from(affecte);
            equilibre.hotspots += i64::from(changeant);
            equilibre.covered_hotspots += i64::from(couvert);
        }
        let synapses = self.lire_par_sections(notes, |db, etat, note| {
            let synapses = poids_des_synapses(db, etat, [*note])?;
            Ok(vec![
                synapses.iter().filter(|(_, poids)| *poids > 0.1).count() as i64,
            ])
        });
        equilibre.synapses = synapses.await?.into_iter().sum();
        Ok(equilibre)
    }

    pub(super) async fn equilibre_du_projet(
        &self,
        projet: Uuid,
        bornes: Option<&[(String, f64, f64)]>,
    ) -> Result<HomeostasisReport> {
        let equilibre = self.equilibre(projet).await?;
        Ok(health::homeostasis(&equilibre, bornes))
    }

    pub(super) async fn compte_du_projet(&self, projet: Uuid) -> Result<ProjectCounts> {
        self.lire_le_graphe_indexe(move |db, etat| Ok(compte(db, etat, projet)))
            .await
    }

    pub(super) async fn lacunes_du_projet(&self, projet: Uuid) -> Result<AuditGapsReport> {
        self.lire_le_graphe_indexe(move |db, etat| Ok(lacunes(db, etat, projet)))
            .await
    }

    pub(super) async fn derive_des_fichiers(
        &self,
        projet: Uuid,
        attention: Option<f64>,
        critique: Option<f64>,
    ) -> Result<StructuralDriftReport> {
        let lire = |db: &ObrainDB, path: String, noeud: NodeId| {
            let lu = Lu::de(db, noeud);
            Some(Identity {
                path,
                fingerprint: lu.nombres("structural_fingerprint")?,
                community_id: lu.entier("community_id")?,
                community_label: lu.texte("community_label"),
            })
        };
        let fichiers = self.des_fichiers_de(projet, lire).await?;
        Ok(health::drift(&fichiers, attention, critique))
    }

    pub(super) async fn reseau_des_notes(&self, projet: Uuid) -> Result<NeuralMetrics> {
        self.compter(move |db, etat| reseau(db, etat, projet)).await
    }

    pub(super) async fn sante_de_l_apprentissage(
        &self,
        projet: Uuid,
    ) -> Result<LearningHealthReport> {
        self.compter(move |db, etat| {
            let siens = etat.code.fichiers_de(projet);
            let siens: HashSet<NodeId> = siens.into_iter().map(|(_, n)| n).collect();
            let (mut poids, mut sus, mut paires) = (Vec::new(), HashSet::new(), HashSet::new());
            let (mut notes, mut vivantes) = (HashSet::new(), 0);
            for persona in etat.personas.du_projet(projet) {
                vivantes += usize::from(persona.persona.status != PersonaStatus::Archived);
                notes.extend(persona.notes(db));
                let fichiers: BTreeMap<_, _> = persona.fichiers(db).into_iter().collect();
                poids.extend(fichiers.values().flatten().copied());
                for fichier in fichiers.keys() {
                    let changent = voisins(db, *fichier, Direction::Both, CO_CHANGE).into_iter();
                    let changent = changent.map(|(n, _)| n).filter(|n| n > fichier);
                    let changent = changent.filter(|n| fichiers.contains_key(n));
                    paires.extend(changent.map(|n| (*fichier, n)));
                }
                sus.extend(fichiers.into_keys().filter(|n| siens.contains(n)));
            }
            let synapses = poids_des_synapses(db, etat, notes.iter().copied())?;
            let synapses = synapses
                .iter()
                .filter(|(vers, _)| notes.contains(vers))
                .count();
            let possibles = notes.len() * notes.len().saturating_sub(1) / 2;
            let part = |de: usize, parmi: usize| match parmi {
                0 => 0.0,
                n => de as f64 / n as f64,
            };
            Ok(LearningHealthReport {
                knows_convergence: health::variance(&poids),
                knows_coverage: part(sus.len(), siens.len()),
                decay_rate: 0.0,
                synapse_health: part(synapses, possibles),
                co_change_coverage: paires.len() as f64,
                persona_count: vivantes,
                total_knows: poids.len(),
            })
        })
        .await
    }

    pub(super) async fn sante_du_code(
        &self,
        projet: Uuid,
        appelants: usize,
    ) -> Result<CodeHealthReport> {
        self.lire_le_graphe_indexe(move |db, etat| {
            let fichiers = etat.code.fichiers_de(projet);
            let mut appelees = Vec::new();
            for (chemin, fichier) in &fichiers {
                for fonction in fonctions_de(db, *fichier) {
                    let par = degre(db, fonction, Direction::Incoming, APPELLE);
                    if par >= appelants {
                        let id = texte(db, fonction, "id");
                        appelees.push(((par, id), chemin, fonction));
                    }
                }
            }
            appelees.sort_by(|a, b| b.0.cmp(&a.0));
            let trop_appelees = appelees.len();
            appelees.truncate(FONCTIONS_MONTREES);
            let montrer =
                |((par, _), chemin, fonction): ((usize, _), &String, NodeId)| GodFunction {
                    name: texte(db, fonction, "name").unwrap_or_default(),
                    file: chemin.clone(),
                    in_degree: par,
                    out_degree: degre(db, fonction, Direction::Outgoing, APPELLE),
                };
            let orphelins = fichiers.iter().filter(|(_, n)| est_orphelin(db, *n));
            let orphelins: Vec<&String> = orphelins.map(|(chemin, _)| chemin).collect();
            // Of two files as closely knit, the least path: the files are in the order of their paths.
            let lies = fichiers.iter().filter_map(|(chemin, n)| {
                Some((nombre(db, *n, "clustering_coefficient")?, chemin))
            });
            let lies: Vec<(f64, &String)> = lies.collect();
            let plus_lie = lies.iter().rev().max_by(|a, b| a.0.total_cmp(&b.0));
            Ok(CodeHealthReport {
                god_functions: appelees.into_iter().map(montrer).collect(),
                god_function_count: trop_appelees,
                orphan_file_count: orphelins.len(),
                orphan_files: orphelins
                    .into_iter()
                    .take(ORPHELINS_MONTRES)
                    .cloned()
                    .collect(),
                coupling_metrics: plus_lie.map(|(plus, chemin)| CouplingMetrics {
                    avg_clustering_coefficient: moyenne(lies.iter().map(|(c, _)| *c))
                        .unwrap_or(0.0),
                    max_clustering_coefficient: *plus,
                    most_coupled_file: Some(chemin.to_string()),
                }),
                prediction_accuracy: Some(previsions(db, etat, projet)),
            })
        })
        .await
    }

    pub(super) async fn etat_avant_maintenance(&self, projet: Uuid) -> Result<MaintenanceSnapshot> {
        self.compter(move |db, etat| {
            let (mut longues, mut orphelins) = (0, 0);
            for (_, fichier) in etat.code.fichiers_de(projet) {
                let fonctions = fonctions_de(db, fichier);
                let lignes = |fonction: &NodeId| {
                    let lu = Lu::de(db, *fonction);
                    Some(lu.entier("line_end")? - lu.entier("line_start")?)
                };
                let longue = |f: &&NodeId| lignes(f) > Some(health::LONG_FUNCTION);
                longues += fonctions.iter().filter(longue).count() as i64;
                orphelins += i64::from(est_orphelin(db, fichier));
            }
            let notes = notes_du(etat, projet);
            let actives: Vec<f64> = notes
                .iter()
                .filter(|(n, _)| est_active(n))
                .map(|(n, _)| n.energy)
                .collect();
            let synapses = poids_des_synapses(db, etat, notes.iter().map(|(_, n)| *n))?;
            Ok(MaintenanceSnapshot {
                health_score: health::code_health(longues, orphelins),
                active_synapses: synapses.iter().filter(|(_, poids)| *poids > 0.0).count() as i64,
                mean_energy: moyenne(actives.iter().copied()).unwrap_or(0.5),
                skill_count: etat.skills.vivantes(projet) as i64,
                note_count: actives.len() as i64,
                captured_at: chrono::Utc::now().to_rfc3339(),
            })
        })
        .await
    }

    pub(super) async fn niveau_d_aide(
        &self,
        projet: Uuid,
        force: Option<u8>,
    ) -> Result<ScaffoldingLevel> {
        let equilibre = self.equilibre(projet).await?;
        let experience = self.lire(|_, etat| {
            let finie =
                |t: &&TaskNode| matches!(t.status, TaskStatus::Completed | TaskStatus::Failed);
            let mut finies: Vec<_> = taches_du(etat, projet).into_iter().filter(finie).collect();
            finies.sort_by_key(|t| std::cmp::Reverse((t.updated_at, t.id)));
            finies.truncate(DERNIERES_TACHES);
            let reussies = finies.iter().filter(|t| t.status == TaskStatus::Completed);
            let notes = notes_du(etat, projet).into_iter();
            let actives = notes.filter(|(n, _)| est_active(n));
            Ok(Experience {
                ended: finies.len() as i64,
                completed: reussies.count() as i64,
                frustration: moyenne(finies.iter().map(|t| t.frustration_score)).unwrap_or(0.0),
                scars: moyenne(actives.map(|(n, _)| n.scar_intensity)).unwrap_or(0.0),
                pain: health::homeostasis(&equilibre, None).pain_score,
            })
        })?;
        Ok(health::scaffolding(&experience, force))
    }

    /// What couples the projects of a workspace, two by two: the most coupled first.
    pub(super) async fn couplages(
        &self,
        espace: Uuid,
        projets: Vec<ProjectNode>,
    ) -> Result<CouplingMatrix> {
        let project_count = projets.len();
        let mut entries = self
            .lire_le_graphe_indexe(move |db, etat| {
                let mut liees: Vec<HashSet<Uuid>> = vec![HashSet::new(); projets.len()];
                let contenus: Vec<_> = projets
                    .iter()
                    .map(|p| etat.code.contenus_de(p.id))
                    .collect();
                for (note, fichiers) in etat.notes.du_code(db) {
                    for (liees, contenus) in liees.iter_mut().zip(&contenus) {
                        if fichiers.iter().any(|chemin| contenus.contains(chemin)) {
                            liees.insert(note);
                        }
                    }
                }
                let decrire = |(p, liees): (&ProjectNode, HashSet<Uuid>)| {
                    let mut formes: HashMap<i64, usize> = HashMap::new();
                    for (_, fichier) in etat.code.fichiers_de(p.id) {
                        if let Some(forme) = forme(db, fichier) {
                            *formes.entry(forme).or_default() += 1;
                        }
                    }
                    let notes = notes_du(etat, p.id).into_iter();
                    let notes = notes.filter(|(n, _)| est_active(n));
                    let mots: HashSet<&String> = notes.flat_map(|(n, _)| &n.tags).collect();
                    (formes, liees, mots)
                };
                let decrits: Vec<_> = projets.iter().zip(liees).map(decrire).collect();
                let mut entries = Vec::new();
                for (i, a) in projets.iter().enumerate() {
                    for (j, b) in projets.iter().enumerate().skip(i + 1) {
                        let ((formes, notes, mots), autre) = (&decrits[i], &decrits[j]);
                        let jumeaux = formes.iter().map(|(forme, compte)| {
                            compte * autre.0.get(forme).copied().unwrap_or(0)
                        });
                        let (communs, tous) = (
                            mots.intersection(&autre.2).count(),
                            mots.union(&autre.2).count(),
                        );
                        let signals = CouplingSignals {
                            structural_twins: jumeaux.sum(),
                            imported_skills: 0,
                            shared_notes: notes.intersection(&autre.1).count(),
                            tag_overlap: match tous {
                                0 => 0.0,
                                n => communs as f64 / n as f64,
                            },
                        };
                        entries.push(ProjectCoupling {
                            project_a_id: a.id,
                            project_a_name: a.name.clone(),
                            project_b_id: b.id,
                            project_b_name: b.name.clone(),
                            coupling_strength: health::coupling_strength(&signals),
                            signals,
                        });
                    }
                }
                Ok(entries)
            })
            .await?;
        entries.sort_by(|a, b| b.coupling_strength.total_cmp(&a.coupling_strength));
        Ok(CouplingMatrix {
            workspace_id: espace,
            entries,
            project_count,
        })
    }
}
