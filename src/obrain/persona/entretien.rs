//! The upkeep of the personas of a project, on obrain, and what the analysis of the code says of them.
//! The methods belong to `PersonaStore` and `AnalyticsStore` (`persona.rs`, `analytics.rs`), which
//! delegate here. Reference: `src/neo4j/persona.rs`.
//!
//! # What an upkeep does
//!
//! 1. One persona at a time, in one write: what it knows and uses fades, the faintest links go; its
//!    cohesion, its history and its cap of energy are brought up to date.
//! 2. The personas that are nearly the same are merged.
//! 3. Each gets for scope the feature graph that includes the most of the community where it knows the
//!    most files; one is made for a community that has none.
//!
//! A stop between two writes leaves personas already kept up and others not yet: the next pass does them
//! all.
//!
//! # Communities
//!
//! They come from the analysis of the code. A base that was never analysed has none: no persona is
//! proposed, no scope is given.
//!
//! # Differences with the Neo4j adapter
//!
//! - A pass that fails says so. Neo4j goes on without the thresholds, the merges or the scopes.
//! - The personas to merge are looked for among those that know a same file: the others are too far
//!   apart, whatever their notes.
//! - A feature graph made here says nothing of where it comes from but its description.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use anyhow::{bail, Result};
use chrono::{DateTime, Duration, Utc};
use obrain_common::types::{NodeId, PropertyKey, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::liens::{poids, tracer, Lien, Poids};
use super::recherche::{fichiers_sus, notes_utilisees};
use super::{changer_une_persona, EntreePersona, PORTEE, SAIT, UTILISE};
use crate::neo4j::models::{FeatureGraphNode, PersonaStatus, StagnationReport, TaskStatus};
use crate::neo4j::persona::{AdaptivePersonaThresholds, PersonaProposal, MIN_SAMPLE};
use crate::neo4j::Missing;
use crate::notes::{EntityType, NoteStatus};
use crate::obrain::code::TOUCHE;
use crate::obrain::featuregraph::INCLUT;
use crate::obrain::synapse::{aretes_de, SYNAPSE};
use crate::obrain::vues::{aretes_de_type, texte, voisins};
use crate::obrain::{trace, Ecriture, Etat, ObrainGraphStore};

/// How long a link that nobody used is kept, when it is far below the others.
const JOURS_SANS_USAGE: i64 = 14;
/// How many personas a detection proposes.
const PROPOSITIONS: usize = 10;
/// How many files make a community worth a persona.
const FICHIERS_AU_MOINS: usize = 3;
/// How many energies a persona remembers, and the one under which all of them put it to sleep.
const HISTOIRE: usize = 5;
const SOMMEIL: f64 = 0.15;
/// From this affinity on, two personas are one.
const FUSION: f64 = 0.8;

/// What a pass applies to each persona.
#[derive(Clone)]
struct Passage {
    facteur: f64,
    seuils: AdaptivePersonaThresholds,
    /// The files touched by a recent commit, when the project stagnates: who knows one is woken up.
    reveil: Option<HashSet<NodeId>>,
}

/// A community of files, as the analysis of the code wrote it on them.
#[derive(Default)]
struct Communaute {
    etiquette: Option<String>,
    fichiers: Vec<(String, NodeId)>,
}

fn communaute(db: &ObrainDB, fichier: NodeId) -> Option<i64> {
    let lire = |cle| {
        let valeur = db
            .store()
            .get_node_property(fichier, &PropertyKey::new(cle));
        valeur.and_then(|v| v.as_int64())
    };
    lire("fabric_community_id").or_else(|| lire("community_id"))
}

fn etiquette_de_communaute(db: &ObrainDB, fichier: NodeId) -> Option<String> {
    let cles = ["fabric_community_label", "community_label"].into_iter();
    cles.filter_map(|cle| texte(db, fichier, cle)).next()
}

/// The communities of the files that a project contains, each with its files by path.
fn communautes(db: &ObrainDB, etat: &Etat, projet: Uuid) -> BTreeMap<i64, Communaute> {
    let mut communautes: BTreeMap<i64, Communaute> = BTreeMap::new();
    for (chemin, noeud) in etat.code.fichiers_de(projet) {
        if let Some(id) = communaute(db, noeud) {
            let c = communautes.entry(id).or_default();
            c.etiquette = c
                .etiquette
                .take()
                .or_else(|| etiquette_de_communaute(db, noeud));
            c.fichiers.push((chemin, noeud));
        }
    }
    communautes
}

/// The community where a persona knows the most files, then the best, then the greatest.
fn dominante(db: &ObrainDB, persona: NodeId) -> Option<i64> {
    let mut par_communaute: BTreeMap<i64, (usize, f64)> = BTreeMap::new();
    for (fichier, poids) in fichiers_sus(db, persona) {
        if let Some(id) = communaute(db, fichier) {
            let (compte, total) = par_communaute.entry(id).or_default();
            *compte += 1;
            *total += poids.unwrap_or(0.0);
        }
    }
    let plus_forte = par_communaute.into_iter().max_by(|(a, x), (b, y)| {
        let par_poids = x.0.cmp(&y.0).then_with(|| x.1.total_cmp(&y.1));
        par_poids.then_with(|| a.cmp(b))
    });
    plus_forte.map(|(id, _)| id)
}

/// The feature graph that includes the most files of each community, among these: of two, the greatest.
fn graphes_par_communaute(
    db: &ObrainDB,
    graphes: Vec<(Uuid, NodeId)>,
) -> BTreeMap<i64, (usize, Uuid, NodeId)> {
    let mut meilleurs: BTreeMap<i64, (usize, Uuid, NodeId)> = BTreeMap::new();
    for (id, noeud) in graphes {
        let mut comptes: BTreeMap<i64, usize> = BTreeMap::new();
        for (inclus, _) in voisins(db, noeud, Direction::Outgoing, INCLUT) {
            if let Some(communaute) = communaute(db, inclus) {
                *comptes.entry(communaute).or_default() += 1;
            }
        }
        for (communaute, compte) in comptes {
            let tenu = meilleurs.entry(communaute).or_insert((compte, id, noeud));
            *tenu = (*tenu).max((compte, id, noeud));
        }
    }
    meilleurs
}

/// Keeps a persona up: see the module header. How many links faded, and how many of them were too weak to
/// stay.
fn entretenir_une(
    w: &mut Ecriture<'_>,
    e: &EntreePersona,
    passage: &Passage,
) -> Result<(usize, usize)> {
    let db = w.db;
    let maintenant = Utc::now();
    let ancien = |arete| {
        let cle = PropertyKey::new("last_activated");
        let vue = db.store().get_edge_property(arete, &cle);
        let vue = vue.and_then(|v| crate::obrain::date_valeur(&v, "last_activated").ok()?);
        vue.is_none_or(|le: DateTime<Utc>| maintenant - le > Duration::days(JOURS_SANS_USAGE))
    };
    let sus: BTreeSet<NodeId> = fichiers_sus(db, e.noeud)
        .into_iter()
        .map(|(n, _)| n)
        .collect();

    // 1. What it knows and uses.
    let (mut attenues, mut elagues) = (Vec::new(), Vec::new());
    let mut faibles = 0;
    for relation in [SAIT, UTILISE] {
        for (cible, arete) in aretes_de_type(db, e.noeud, Direction::Outgoing, relation) {
            let Some(poids) = poids(db, arete).map(|p| p * passage.facteur) else {
                continue;
            };
            let est_faible = poids < passage.seuils.prune_cutoff;
            let est_a_part = passage.seuils.sample_size >= MIN_SAMPLE
                && poids < passage.seuils.lower_fence
                && sus.contains(&cible)
                && ancien(arete);
            faibles += usize::from(est_faible);
            match est_faible || est_a_part {
                true => elagues.push(arete),
                false => attenues.push((arete, poids)),
            }
        }
    }
    let total = attenues.len() + elagues.len();
    crate::obrain::task::ecritures(w, |w| {
        for (arete, poids) in attenues {
            w.etape()?;
            w.poser_arete(arete, "weight", Value::from(poids));
        }
        for arete in elagues {
            w.etape()?;
            w.db.delete_edge(arete);
        }
        Ok(())
    })?;

    // 2. What it is.
    let mut changements = vec![
        ("cohesion", Value::from(cohesion(db, e.noeud)?)),
        ("energy_boost_accumulated", Value::from(0.0)),
        ("updated_at", Value::from(maintenant.to_rfc3339())),
    ];
    let mut energie = e.persona.energy;
    let connait_du_recent = passage.reveil.as_ref().is_some_and(|recents| {
        let sus = fichiers_sus(db, e.noeud).into_iter();
        sus.map(|(n, _)| n).any(|n| recents.contains(&n))
    });
    if connait_du_recent {
        energie = (energie + 0.1).min(1.0);
        changements.push(("energy", Value::from(energie)));
    }
    if matches!(
        e.persona.status,
        PersonaStatus::Active | PersonaStatus::Emerging
    ) {
        let mut histoire = e.persona.energy_history.clone();
        histoire.push(energie);
        let histoire = histoire.split_off(histoire.len().saturating_sub(HISTOIRE));
        if histoire.len() == HISTOIRE && histoire.iter().all(|energie| *energie < SOMMEIL) {
            changements.push(("status", Value::from(PersonaStatus::Dormant.to_string())));
        }
        let histoire = serde_json::to_string(&histoire)?;
        changements.push(("energy_history", Value::from(histoire)));
    }
    changer_une_persona(w, e.persona.id, changements)?;
    Ok((total, faibles))
}

/// How much the notes that a persona uses are linked to one another: the synapses among them, against the
/// number of their pairs.
fn cohesion(db: &ObrainDB, persona: NodeId) -> Result<f64> {
    let notes = notes_utilisees(db, persona);
    let paires = notes.len() * notes.len().saturating_sub(1) / 2;
    if paires == 0 {
        return Ok(0.0);
    }
    let mut synapses = 0;
    for note in &notes {
        let siennes = aretes_de(db, *note, Direction::Outgoing, SYNAPSE)?;
        synapses += siennes.iter().filter(|s| notes.contains(&s.vers)).count();
    }
    Ok((synapses as f64 / paires as f64).min(1.0))
}

impl ObrainGraphStore {
    /// How a project goes, by its last two days: see [`StagnationReport::of`]. What opening could not read
    /// is not counted.
    pub(in crate::obrain) async fn stagnation_du_projet(
        &self,
        projet: Uuid,
    ) -> Result<StagnationReport> {
        self.lire_le_graphe_indexe(move |db, etat| {
            let depuis = Utc::now() - Duration::hours(48);
            let plans = etat.plans.par_id.values();
            let plans = plans.filter(|e| e.appartient_a(projet));
            let taches = plans.flat_map(|e| etat.taches.taches_du_plan(e.plan.id));
            let (mut finies, mut frustrations) = (0, Vec::new());
            for tache in taches {
                match tache.status {
                    TaskStatus::Completed => {
                        finies += i64::from(tache.completed_at.is_some_and(|le| le > depuis));
                    }
                    TaskStatus::InProgress => frustrations.push(tache.frustration_score),
                    _ => {}
                }
            }
            let notes = etat.notes.du_projet(projet).into_iter();
            let notes = notes.filter_map(|(id, _)| etat.notes.consulter(id));
            let actives = notes.filter(|(n, ..)| n.status == NoteStatus::Active);
            let energies: Vec<f64> = actives.map(|(n, ..)| n.energy).collect();
            let moyenne = |valeurs: &[f64], sans: f64| match valeurs.len() {
                0 => sans,
                n => valeurs.iter().sum::<f64>() / n as f64,
            };
            let contenus = etat.code.contenus_de(projet);
            let touche_le_projet = |commit: &NodeId| {
                let touches = voisins(db, *commit, Direction::Outgoing, TOUCHE).into_iter();
                let mut chemins = touches.filter_map(|(n, _)| texte(db, n, "path"));
                chemins.any(|chemin| contenus.contains(&chemin))
            };
            let commits = etat.commits.depuis(depuis).filter(touche_le_projet).count();
            Ok(StagnationReport::of(
                finies,
                moyenne(&frustrations, 0.0),
                moyenne(&energies, 1.0),
                commits as i64,
            ))
        })
        .await
    }

    pub(in crate::obrain) async fn seuils_des_personas(
        &self,
        projet: Uuid,
    ) -> Result<AdaptivePersonaThresholds> {
        self.lire_le_graphe_indexe(move |db, etat| {
            let personas = etat.personas.du_projet(projet);
            let aretes = personas.flat_map(|e| {
                let siennes = [SAIT, UTILISE].into_iter();
                siennes.flat_map(|par| aretes_de_type(db, e.noeud, Direction::Outgoing, par))
            });
            let poids: Vec<f64> = aretes.filter_map(|(_, arete)| poids(db, arete)).collect();
            let seuils = AdaptivePersonaThresholds::of_weights(&poids);
            if seuils.sample_size < MIN_SAMPLE {
                return Ok(seuils);
            }
            let comptes = communautes(db, etat, projet);
            let comptes = comptes.values().map(|c| c.fichiers.len());
            let comptes = comptes.filter(|compte| *compte >= FICHIERS_AU_MOINS);
            let comptes: Vec<f64> = comptes.map(|compte| compte as f64).collect();
            Ok(seuils.with_communities(&comptes))
        })
        .await
    }

    /// How many links faded, how many of them were too weak to stay, how many personas were kept up.
    pub(super) async fn entretenir_les_personas(
        &self,
        projet: Uuid,
    ) -> Result<(usize, usize, usize)> {
        let stagnation = self.stagnation_du_projet(projet).await?;
        let facteur = if stagnation.is_stagnating { 0.85 } else { 0.95 };
        let seuils = self.seuils_des_personas(projet).await?.decayed(facteur);
        let (personas, reveil) = self
            .lire_le_graphe_indexe(move |db, etat| {
                let personas = etat.personas.du_projet(projet);
                let personas: Vec<Uuid> = personas.map(|e| e.persona.id).collect();
                let recents = stagnation.is_stagnating.then(|| {
                    let commits = etat.commits.depuis(Utc::now() - Duration::days(7));
                    let touches = commits.flat_map(|c| voisins(db, c, Direction::Outgoing, TOUCHE));
                    touches.map(|(fichier, _)| fichier).collect()
                });
                Ok((personas, recents))
            })
            .await?;
        let passage = Passage {
            facteur,
            seuils,
            reveil,
        };
        let mut bilan = (0, 0, 0);
        for id in personas {
            let passage = passage.clone();
            let faite = self
                .ecrire_le_code(move |w: &mut Ecriture<'_>| {
                    let e = Self::entree_persona(w, id)?;
                    e.map(|e| entretenir_une(w, &e, &passage)).transpose()
                })
                .await?;
            if let Some((attenues, elagues)) = faite {
                bilan = (bilan.0 + attenues, bilan.1 + elagues, bilan.2 + 1);
            }
        }
        self.fusionner_les_proches(projet).await?;
        self.cadrer_par_les_communautes(projet).await?;
        Ok(bilan)
    }

    async fn fusionner_les_proches(&self, projet: Uuid) -> Result<()> {
        let paires = self
            .lire_le_graphe_indexe(move |db, etat| {
                let mut paires = BTreeSet::new();
                let presente = |e: &EntreePersona| {
                    e.persona.project_id == Some(projet)
                        && e.persona.status != PersonaStatus::Archived
                };
                for e in etat.personas.du_projet(projet).filter(|e| presente(e)) {
                    for (fichier, _) in fichiers_sus(db, e.noeud) {
                        for (autre, _) in voisins(db, fichier, Direction::Incoming, SAIT) {
                            let autre = etat.personas.du_noeud(db, autre)?;
                            if presente(autre) && e.persona.id < autre.persona.id {
                                paires.insert((e.persona.id, autre.persona.id));
                            }
                        }
                    }
                }
                Ok(paires)
            })
            .await?;
        for (a, b) in paires {
            let affinite = self.affinite_des_personas(a, b).await?;
            if affinite.combined >= FUSION {
                tracing::info!(?affinite, "deux personas presque identiques : fusion");
                self.fusionner_les_personas(a, b).await?;
            }
        }
        Ok(())
    }

    /// Gives the first persona all that the second knows and uses, by the greater of the two weights,
    /// then deletes the second. A stop leaves both, and the merge asked again ends the same.
    pub(super) async fn fusionner_les_personas(&self, garde: Uuid, fusionnee: Uuid) -> Result<()> {
        if garde == fusionnee {
            bail!("la persona {garde} ne peut pas être fusionnée avec elle-même");
        }
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let garde = Self::persona_a_fusionner(w, garde)?;
            let e = Self::persona_a_fusionner(w, fusionnee)?;
            for (relation, origine) in [(SAIT, Some("merged")), (UTILISE, None)] {
                for (cible, arete) in aretes_de_type(w.db, e.noeud, Direction::Outgoing, relation) {
                    // The kind and the name of the end are not looked at: it is known.
                    let lien = Lien {
                        poids: poids(w.db, arete).map(Poids::AuMoins),
                        origine,
                        ..Lien::vers(relation, EntityType::File, "")
                    };
                    tracer(w, garde.noeud, &[cible], &lien)?;
                }
            }
            Self::supprimer_la_persona(w, &e)
        })
        .await
    }

    fn persona_a_fusionner(w: &Ecriture<'_>, id: Uuid) -> Result<EntreePersona> {
        let e = Self::entree_persona(w, id)?;
        Ok(e.ok_or_else(|| Missing::new("Persona", id))?)
    }

    /// Gives each persona its scope: see the module header. How many got one.
    pub(in crate::obrain) async fn cadrer_par_les_communautes(
        &self,
        projet: Uuid,
    ) -> Result<usize> {
        let dominantes = self
            .lire_le_graphe_indexe(move |db, etat| {
                let personas = etat.personas.du_projet(projet);
                let presentes = personas.filter(|e| e.persona.status != PersonaStatus::Archived);
                let dominante = |e: &EntreePersona| Some((e.persona.id, dominante(db, e.noeud)?));
                Ok(presentes.filter_map(dominante).collect::<Vec<_>>())
            })
            .await?;
        let mut cadrees = 0;
        for (persona, communaute) in dominantes {
            cadrees += usize::from(
                self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
                    Self::cadrer_par_la_communaute(w, projet, persona, communaute)
                })
                .await?,
            );
        }
        Ok(cadrees)
    }

    /// Scopes a persona to the feature graph of its community. When none includes a file of it, one is
    /// made of all its files, or completed with them when there is one of its name; but only for a persona
    /// that has no scope yet.
    fn cadrer_par_la_communaute(
        w: &mut Ecriture<'_>,
        projet: Uuid,
        persona: Uuid,
        id: i64,
    ) -> Result<bool> {
        let (noeud, trouve, sans_portee) = {
            let etat = w.index()?;
            let Some(noeud) = etat.personas.noeud_de(persona) else {
                return Ok(false);
            };
            let meilleurs = graphes_par_communaute(w.db, etat.graphes.du_projet(projet));
            let portees = voisins(w.db, noeud, Direction::Outgoing, PORTEE);
            let trouve = meilleurs.get(&id).map(|(_, _, graphe)| *graphe);
            (noeud, trouve, portees.is_empty())
        };
        if trouve.is_none() && !sans_portee {
            return Ok(false);
        }
        let graphe = match trouve {
            Some(graphe) => graphe,
            None => match Self::graphe_de_la_communaute(w, projet, id)? {
                Some(graphe) => graphe,
                None => return Ok(false),
            },
        };
        trace::remplacer(w, noeud, graphe, PORTEE)?;
        Ok(true)
    }

    fn graphe_de_la_communaute(
        w: &mut Ecriture<'_>,
        projet: Uuid,
        id: i64,
    ) -> Result<Option<NodeId>> {
        let (nom, fichiers, homonyme) = {
            let etat = w.index()?;
            let Some(communaute) = communautes(w.db, &etat, projet).remove(&id) else {
                return Ok(None); // its files are of another project
            };
            let nom = communaute.etiquette;
            let nom = nom.unwrap_or_else(|| format!("community-{id}"));
            let fichiers: Vec<NodeId> = communaute.fichiers.into_iter().map(|(_, n)| n).collect();
            let homonyme = etat.graphes.de_ce_nom(projet, &nom);
            (nom, fichiers, homonyme)
        };
        if let Some(graphe) = homonyme {
            Self::completer_le_graphe(w, graphe, &fichiers)?;
            return Ok(Some(graphe));
        }
        let maintenant = Utc::now();
        let graphe = FeatureGraphNode {
            id: Uuid::new_v4(),
            name: nom,
            description: Some(format!("Auto-created from fabric community {id}")),
            project_id: projet,
            created_at: maintenant,
            updated_at: maintenant,
            entity_count: None,
            entry_function: None,
            build_depth: None,
            include_relations: None,
            filter_community: None,
        };
        Self::creer_un_graphe_de_fichiers(w, graphe, &fichiers).map(Some)
    }

    /// The communities of a project that no persona covers, the largest first, then the greatest.
    /// The files of a project that its analysis put together, by path.
    pub(super) async fn fichiers_de_la_communaute(
        &self,
        projet: Uuid,
        communaute: i64,
    ) -> Result<Vec<String>> {
        self.lire_le_graphe_indexe(move |db, etat| {
            let siens = communautes(db, etat, projet).remove(&communaute);
            let siens = siens.map(|c| c.fichiers).unwrap_or_default().into_iter();
            Ok(siens.map(|(chemin, _)| chemin).collect())
        })
        .await
    }

    pub(super) async fn proposer_des_personas(&self, projet: Uuid) -> Result<Vec<PersonaProposal>> {
        let seuils = self.seuils_des_personas(projet).await?;
        self.lire_le_graphe_indexe(move |db, etat| {
            let mut couvertes = HashSet::new();
            for e in etat.personas.du_projet(projet) {
                for (graphe, _) in voisins(db, e.noeud, Direction::Outgoing, PORTEE) {
                    let inclus = voisins(db, graphe, Direction::Outgoing, INCLUT).into_iter();
                    couvertes.extend(inclus.filter_map(|(n, _)| communaute(db, n)));
                }
            }
            let mut libres: Vec<(i64, Communaute)> = communautes(db, etat, projet)
                .into_iter()
                .filter(|(id, c)| c.fichiers.len() >= FICHIERS_AU_MOINS && !couvertes.contains(id))
                .collect();
            libres.sort_by_key(|(id, c)| std::cmp::Reverse((c.fichiers.len(), *id)));
            libres.truncate(PROPOSITIONS);
            let proposer = |(id, c): (i64, Communaute)| {
                let fichiers = c.fichiers.into_iter().map(|(chemin, _)| chemin).collect();
                PersonaProposal::of(id, c.etiquette.as_deref(), fichiers, &seuils)
            };
            Ok(libres.into_iter().map(proposer).collect())
        })
        .await
    }
}
