//! The deletion of a project, on obrain: its work and its code go, what it taught stays. The method belongs
//! to `ProjectStore` (`project.rs`), which delegates here. Reference: `src/neo4j/project.rs`.
//!
//! # What goes, what stays
//!
//! - **Its work goes**: its plans with their tasks, steps and constraints, its milestones, releases,
//!   environments and feature graphs. A plan that another project has too only leaves this one.
//! - **Its commits go**: those that its plans, its tasks, its releases and its files alone know. One that
//!   touched a file of another project as well stays.
//! - **Its code goes**: its files with their symbols, and the processes that an analysis found in it.
//! - **What it taught is archived**: its notes and its decisions, those of its tasks included, say where
//!   they come from and are no longer its own. A decision that another project has too only leaves this one.
//! - The rest stays without it, as on Neo4j: skills, personas, protocols, documents, conversations.
//!
//! # Rules
//!
//! - **By steps, each durable before the next, the project last**: what a stop leaves is a project that
//!   holds less, and the next call takes the rest. Once the project carries [`SUPPRESSION`], opening
//!   finishes the last step.
//! - **Nothing blind.** Something of the project that opening could not read makes the deletion refuse, by
//!   name, before its first write; and the project only goes once nothing of it is left.

use std::collections::{BTreeSet, HashSet};

use anyhow::{anyhow, bail, Result};
use obrain_common::types::{NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::code::TOUCHE;
use super::commit::{RESOUT, RESULTAT};
use super::liens::INCLUT_COMMIT;
use super::plan::SuppressionDePlan;
use super::task::{detacher, ecritures, SUPPRESSION};
use super::vues::{texte, voisins};
use super::{etiquettes, Ecriture, Etat, ObrainGraphStore};
use crate::neo4j::traits::{AnalyticsStore, CodeStore, FeatureGraphStore, PlanStore, ReleaseStore};

/// What knows a commit: the relation, and its direction from the commit.
const SAVENT: [(&str, Direction); 4] = [
    (RESULTAT, Direction::Incoming),
    (RESOUT, Direction::Incoming),
    (INCLUT_COMMIT, Direction::Incoming),
    (TOUCHE, Direction::Outgoing),
];

/// The commits that these nodes alone know.
fn commits_de(db: &ObrainDB, etat: &Etat, siens: &HashSet<NodeId>) -> Result<Vec<String>> {
    let mut commits = BTreeSet::new();
    for noeud in siens {
        for (relation, sens) in SAVENT {
            let sus = voisins(db, *noeud, sens.reverse(), relation).into_iter();
            commits.extend(sus.map(|(commit, _)| commit));
        }
    }
    commits.retain(|commit| {
        SAVENT.iter().all(|(relation, sens)| {
            let savent = voisins(db, *commit, *sens, relation);
            savent.iter().all(|(noeud, _)| siens.contains(noeud))
        })
    });
    let hash = |commit: NodeId| {
        let hash = etat.commits.hash_du_noeud(commit);
        hash.ok_or_else(|| {
            anyhow!("un commit du projet n'a pas pu être lu à l'ouverture : {commit:?}")
        })
    };
    commits.into_iter().map(hash).collect()
}

/// What a project holds that goes with it, or leaves it.
#[derive(Default)]
struct Contenu {
    plans: BTreeSet<Uuid>,
    /// The plans that another project has too.
    partages: BTreeSet<Uuid>,
    jalons: Vec<Uuid>,
    releases: Vec<Uuid>,
    environnements: Vec<Uuid>,
    graphes: Vec<Uuid>,
    commits: Vec<String>,
    decisions: usize,
    notes: usize,
    fichiers: usize,
}

impl Contenu {
    /// Reads it from the indexes. Refuses when the base holds more of the project than they do.
    fn du_projet(db: &ObrainDB, etat: &Etat, projet: Uuid) -> Result<Self> {
        let mut contenu = Self::default();
        for (id, plan) in &etat.plans.par_id {
            if plan.appartient_a(projet) {
                let autres = plan.projets().into_iter();
                let mut autres = autres.filter(|autre| *autre != projet);
                match autres.any(|autre| etat.projets.contient(autre)) {
                    true => contenu.partages.insert(*id),
                    false => contenu.plans.insert(*id),
                };
            }
        }
        let (releases, fichiers) = (
            etat.releases.versions_du_projet(projet),
            etat.code.fichiers_de(projet),
        );
        let ids = |siens: &[(Uuid, NodeId)]| siens.iter().map(|(id, _)| *id).collect();
        contenu.jalons = ids(&etat.releases.jalons_du_projet(projet));
        contenu.releases = ids(&releases);
        contenu.environnements = etat.releases.environnements_du_projet(projet);
        contenu.graphes = ids(&etat.graphes.du_projet(projet));
        contenu.decisions = etat.decisions.tenues_par(projet).len();
        contenu.notes = etat.notes.du_projet(projet).len();
        contenu.fichiers = fichiers.len();
        contenu.refuser_ce_qui_manque(db, etat, projet)?;
        etat.code.refuser_les_illisibles_de(projet)?;
        let mut siens: HashSet<NodeId> = releases.into_iter().map(|(_, noeud)| noeud).collect();
        siens.extend(fichiers.into_iter().map(|(_, noeud)| noeud));
        for plan in &contenu.plans {
            let plan = SuppressionDePlan::preparer(db, etat, *plan)?;
            siens.extend(plan.iter().flat_map(|plan| plan.noeuds()));
        }
        contenu.commits = commits_de(db, etat, &siens)?;
        Ok(contenu)
    }

    /// What opening could not read. The indexes of the plans, of the releases and of the decisions know
    /// it; for the others, the nodes that say they are of this project are counted against those known.
    fn refuser_ce_qui_manque(&self, db: &ObrainDB, etat: &Etat, projet: Uuid) -> Result<()> {
        let plans = etat.plans.quarantaine_du_projet(projet).into_iter();
        let releases = etat.releases.quarantaine_du_projet(projet).into_iter();
        let connus = plans.chain(releases).flatten().map(String::as_str);
        let decisions = etat.decisions.quarantaine_du_projet(etat, projet);
        if let Some(raison) = connus.chain(decisions).next() {
            bail!("le projet {projet} n'est pas supprimé, une partie n'a pas pu être lue à l'ouverture : {raison}");
        }
        let voulu = projet.to_string();
        for (etiquette, cle, connus) in [
            ("Project", "id", 1),
            ("Environment", "project_id", self.environnements.len()),
            ("FeatureGraph", "project_id", self.graphes.len()),
            ("Note", "project_id", self.notes),
        ] {
            let noeuds = etiquettes::noeuds(db, etiquette).into_iter();
            let siens = noeuds.filter(|n| texte(db, *n, cle).as_ref() == Some(&voulu));
            let siens = siens.count();
            if siens > connus {
                bail!(
                    "le projet {projet} n'est pas supprimé : {} nœud(s) {etiquette} de ce projet n'ont pas \
                     pu être lus à l'ouverture",
                    siens - connus
                );
            }
        }
        Ok(())
    }

    fn est_vide(&self) -> bool {
        let listes = [
            &self.jalons,
            &self.releases,
            &self.environnements,
            &self.graphes,
        ];
        self.plans.is_empty()
            && self.partages.is_empty()
            && listes.iter().all(|liste| liste.is_empty())
            && self.commits.is_empty()
            && self.decisions + self.notes + self.fichiers == 0
    }
}

impl ObrainGraphStore {
    pub(super) async fn supprimer_le_projet(&self, projet: Uuid, nom: &str) -> Result<()> {
        let contenu = self.lire(|db, etat| {
            let connu = etat.projets.contient(projet);
            connu
                .then(|| Contenu::du_projet(db, etat, projet))
                .transpose()
        })?;
        let Some(contenu) = contenu else {
            return Ok(());
        };
        for plan in contenu.partages {
            self.retirer_le_plan_du_projet(plan, projet).await?;
        }
        // While what knows them is there: a stop leaves none that nothing knows.
        self.supprimer_les_commits(contenu.commits).await?;
        // The decisions of its tasks are left to the project, that archives them below.
        for plan in contenu.plans {
            self.delete_plan(plan).await?;
        }
        for jalon in contenu.jalons {
            self.delete_milestone(jalon).await?;
        }
        for release in contenu.releases {
            self.delete_release(release).await?;
        }
        for environnement in contenu.environnements {
            self.delete_environment(environnement).await?;
        }
        for graphe in contenu.graphes {
            self.delete_feature_graph(graphe).await?;
        }
        self.archiver_les_decisions(projet, nom).await?;
        self.archiver_les_notes(projet, nom).await?;
        self.delete_project_processes(projet).await?;
        self.delete_stale_files(projet, &[]).await?;
        self.supprimer_le_projet_vide(projet).await
    }

    /// The last step: the project itself, once it holds nothing.
    async fn supprimer_le_projet_vide(&self, projet: Uuid) -> Result<()> {
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let noeud = {
                let etat = w.index()?;
                let Some(noeud) = etat.projets.noeud_de(projet) else {
                    return Ok(());
                };
                if !Contenu::du_projet(w.db, &etat, projet)?.est_vide() {
                    bail!(
                        "le projet {projet} a reçu quelque chose pendant sa suppression : il reste, avec \
                         cela seul. Le supprimer de nouveau"
                    );
                }
                noeud
            };
            ecritures(w, |w| {
                w.etape()?;
                w.poser(noeud, SUPPRESSION, Value::from(true));
                detacher(w, noeud)
            })?;
            #[cfg(any(test, feature = "mock-store"))]
            w.point(super::Interruption::ApresLaSuppression)?;
            // Gone for the readers once the deletion is durable, not before.
            w.rendre_durable()?;
            let mut etat = w.index_mut()?;
            etat.projets.oublier(projet);
            etat.espaces.oublier_le_projet(projet);
            etat.code.oublier_le_projet(projet);
            Ok(())
        })
        .await
    }
}
