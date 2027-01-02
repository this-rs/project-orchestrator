//! `PersonaStore` on obrain: the personas, what they know, and who they concern. Reference:
//! `src/neo4j/persona.rs`.
//!
//! - this file: the node of a persona, its index, its life;
//! - `liens.rs`: what a persona is linked to;
//! - `recherche.rs`: the personas that something concerns;
//! - `entretien.rs`: the upkeep of the personas of a project.
//!
//! # Layout (the Neo4j one)
//!
//! One node labelled `Persona`: an absent option is an absent property, `energy_history` is a JSON
//! string, `status` and `origin` are their `Display` spellings. From it:
//!
//! - `BELONGS_TO` its project;
//! - `KNOWS {weight, source}` a file or a function, `USES {weight}` a note or a decision;
//! - `MASTERS` a skill, `FOLLOWS` a protocol, `SCOPED_TO` a feature graph, `EXTENDS` a persona.
//!
//! The edges are read from the engine, nothing of them is kept in memory: the index holds the nodes. As
//! in Neo4j, the creation writes neither `last_activated` nor `updated_at`, and the update writes neither
//! `origin`, `project_id`, `energy_boost_accumulated` nor `energy_history`.
//!
//! # Atomicity
//!
//! - A creation is a draft until its last write: cut, it is deleted at open.
//! - A deletion is marked first: cut, it is finished at open.
//! - A change of several properties that go together is written under the update marker of `analytics.rs`.
//!
//! # Differences with the Neo4j adapter
//!
//! - **What is not there refuses.** A persona created in a project that is not there (Neo4j makes it a
//!   global one), an update of an absent persona, a link that lacks one of its ends: there Neo4j does
//!   nothing, and says nothing.
//! - **A number that lists are sorted by is finite**: an energy, a weight. A `timeout_secs` above
//!   `i64::MAX` is refused, where Neo4j wraps it.
//! - An id already taken, or held by a node in quarantine, is refused.
//! - A node whose `id`, `name`, `created_at`, `status` or `energy` does not read, or whose `project_id`
//!   is no UUID, is quarantined at open. Neo4j reads it with defaults, but filters and sorts it by what is
//!   stored.
//! - `increment_persona_activation` returns a failure to store, that Neo4j keeps to itself, and writes
//!   dates that read back.

use std::collections::{BTreeSet, HashMap, HashSet};

use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use chrono::Utc;
use obrain_common::types::{NodeId, Value};
use obrain_engine::ObrainDB;
use uuid::Uuid;

use self::liens::{Lien, Poids};
use super::analytics::{achever_les_mises_a_jour, poser_par_marqueur, sans_marqueur};
use super::task::{detacher, ecritures, supprimer_a_l_ouverture};
use super::vues::texte;
use super::{etiquettes, trace, Ecriture, ObrainGraphStore, RapportOuverture};
use crate::neo4j::models::{Knows, PersonaNode, PersonaStatus, PersonaSubgraph, PersonasWanted};
use crate::neo4j::persona::{PersonaAffinityScore, PersonaProposal};
use crate::neo4j::traits::PersonaStore;
use crate::neo4j::Missing;
use crate::notes::EntityType;

mod entretien;
mod liens;
mod recherche;

const LABEL: &str = "Persona";
const BROUILLON: &str = "_brouillon";
/// The deletion marker: a node that still carries it at open has its deletion finished there.
const SUPPRESSION: &str = "_suppression";
const APPARTIENT: &str = "BELONGS_TO";
const SAIT: &str = "KNOWS";
const UTILISE: &str = "USES";
const MAITRISE: &str = "MASTERS";
const SUIT: &str = "FOLLOWS";
const ETEND: &str = "EXTENDS";
const PORTEE: &str = "SCOPED_TO";

/// The properties a creation writes, in the order it writes them: those of
/// Neo4j's `CREATE` (an absent option is not written).
fn proprietes_de_creation(p: &PersonaNode) -> Result<Vec<(&'static str, Value)>> {
    if !p.energy.is_finite() {
        bail!(
            "`energy` non fini ({}) refusé : c'est la clé de tri des listes. Neo4j l'accepterait ; \
             divergence assumée",
            p.energy
        );
    }
    let mut v: Vec<(&'static str, Value)> = vec![
        ("id", Value::from(p.id.to_string())),
        ("name", Value::from(p.name.clone())),
        ("description", Value::from(p.description.clone())),
        ("status", Value::from(p.status.to_string())),
    ];
    v.extend(
        proprietes_optionnelles(p)?
            .into_iter()
            .flat_map(|(k, x)| x.map(|x| (k, x))),
    );
    v.extend([
        ("energy", Value::from(p.energy)),
        ("cohesion", Value::from(p.cohesion)),
        ("activation_count", Value::from(p.activation_count)),
        ("success_rate", Value::from(p.success_rate)),
        ("avg_duration_secs", Value::from(p.avg_duration_secs)),
        ("origin", Value::from(p.origin.to_string())),
        (
            "energy_boost_accumulated",
            Value::from(p.energy_boost_accumulated),
        ),
        (
            "energy_history",
            Value::from(serde_json::to_string(&p.energy_history)?),
        ),
        ("created_at", Value::from(p.created_at.to_rfc3339())),
    ]);
    if let Some(pid) = p.project_id {
        v.push(("project_id", Value::from(pid.to_string())));
    }
    Ok(v)
}

/// The optional properties both the creation and the update write, `None` when
/// the field is absent (the update then removes the property, as Neo4j's
/// `SET p.x = null` does).
fn proprietes_optionnelles(p: &PersonaNode) -> Result<Vec<(&'static str, Option<Value>)>> {
    let timeout = match p.timeout_secs {
        Some(t) => Some(Value::from(i64::try_from(t).map_err(|_| {
            anyhow!(
                "`timeout_secs` = {t} dépasse i64::MAX : refusé (Neo4j l'enregistrerait négatif)"
            )
        })?)),
        None => None,
    };
    Ok(vec![
        (
            "complexity_default",
            p.complexity_default.clone().map(Value::from),
        ),
        ("timeout_secs", timeout),
        ("max_cost_usd", p.max_cost_usd.map(Value::from)),
        (
            "model_preference",
            p.model_preference.clone().map(Value::from),
        ),
        (
            "system_prompt_override",
            p.system_prompt_override.clone().map(Value::from),
        ),
    ])
}

/// The domain value of a `Persona` node: the counterpart of
/// `Neo4jClient::node_to_persona` (same defaults for the optional fields). `id`,
/// `name`, `created_at`, a known `status` and a numeric `energy` are REQUIRED, and
/// a present `project_id` must be a UUID: Neo4j decodes them with defaults but
/// filters, sorts and lists on the STORED value, so a default here would answer
/// differently. Such a node is quarantined.
fn lire_persona(get: &dyn Fn(&str) -> Option<Value>) -> Result<PersonaNode> {
    let chaine = |cle: &str| get(cle).and_then(|v| v.as_str().map(str::to_string));
    let non_vide = |cle: &str| chaine(cle).filter(|s| !s.is_empty());
    let reel = |cle: &str| get(cle).and_then(|v| v.as_float64());
    let id: Uuid = chaine("id")
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| anyhow!("nœud Persona sans propriété `id` lisible"))?;
    let name = chaine("name").ok_or_else(|| anyhow!("persona {id} sans propriété `name`"))?;
    // The three shapes a stored date can take, not only the string one: the
    // migrator wrote `ZonedDatetime`, and an `as_str()` read quarantined every
    // migrated persona as if it had no `created_at` at all.
    let created_at = super::date_propriete(get, "created_at")?
        .ok_or_else(|| anyhow!("persona {id} sans `created_at`"))?;
    let status_brut = chaine("status").ok_or_else(|| anyhow!("persona {id} sans `status`"))?;
    let status: PersonaStatus = status_brut
        .parse()
        .map_err(|_| anyhow!("persona {id} : `status` inconnu (« {status_brut} »)"))?;
    let energy = reel("energy").ok_or_else(|| anyhow!("persona {id} sans `energy` numérique"))?;
    let project_id = match chaine("project_id") {
        None => None,
        Some(s) => Some(
            s.parse::<Uuid>()
                .map_err(|_| anyhow!("persona {id} : `project_id` illisible (« {s} »)"))?,
        ),
    };
    Ok(PersonaNode {
        id,
        project_id,
        name,
        description: chaine("description").unwrap_or_default(),
        status,
        complexity_default: non_vide("complexity_default"),
        timeout_secs: get("timeout_secs")
            .and_then(|v| v.as_int64())
            .filter(|v| *v >= 0)
            .map(|v| v as u64),
        max_cost_usd: reel("max_cost_usd"),
        model_preference: non_vide("model_preference"),
        system_prompt_override: non_vide("system_prompt_override"),
        energy,
        cohesion: reel("cohesion").unwrap_or(0.0),
        activation_count: get("activation_count")
            .and_then(|v| v.as_int64())
            .unwrap_or(0),
        success_rate: reel("success_rate").unwrap_or(0.0),
        avg_duration_secs: reel("avg_duration_secs").unwrap_or(0.0),
        last_activated: super::date_optionnelle(get, "last_activated", &format!("persona {id}")),
        energy_boost_accumulated: reel("energy_boost_accumulated").unwrap_or(0.0),
        energy_history: chaine("energy_history")
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default(),
        origin: chaine("origin")
            .and_then(|s| s.parse().ok())
            .unwrap_or_default(),
        created_at,
        updated_at: super::date_optionnelle(get, "updated_at", &format!("persona {id}")),
    })
}

/// One persona: its node, and what the node says.
#[derive(Clone)]
pub(super) struct EntreePersona {
    noeud: NodeId,
    pub(super) persona: PersonaNode,
}

impl EntreePersona {
    /// The files that it knows, each with the weight of its link.
    pub(super) fn fichiers(&self, db: &ObrainDB) -> Vec<(NodeId, Option<f64>)> {
        recherche::fichiers_sus(db, self.noeud)
    }

    /// The notes that it uses.
    pub(super) fn notes(&self, db: &ObrainDB) -> BTreeSet<NodeId> {
        recherche::notes_utilisees(db, self.noeud)
    }

    fn decoder(db: &ObrainDB, noeud: NodeId) -> Result<Self> {
        let n = db
            .get_node(noeud)
            .ok_or_else(|| anyhow!("nœud Persona {noeud:?} indexé mais absent de la base"))?;
        let get = |cle: &str| {
            let valeur = n.get_property(cle);
            valeur.filter(|v| !matches!(v, Value::Null)).cloned()
        };
        Ok(Self {
            noeud,
            persona: sans_marqueur(&get, "persona", lire_persona)?,
        })
    }
}

/// The personas of the base, rebuilt at open.
#[derive(Default)]
pub(super) struct IndexPersonas {
    par_id: HashMap<Uuid, EntreePersona>,
    /// The personas of each project; those of none are global.
    par_projet: HashMap<Option<Uuid>, BTreeSet<Uuid>>,
    /// Ids of nodes on disk that could not be read at open: never reused.
    reserves: HashSet<Uuid>,
}

impl IndexPersonas {
    /// The node of a persona this backend serves.
    pub(super) fn noeud_de(&self, id: Uuid) -> Option<NodeId> {
        self.par_id.get(&id).map(|e| e.noeud)
    }

    /// The persona that a node is; `Err` for one that opening could not read.
    fn du_noeud(&self, db: &ObrainDB, noeud: NodeId) -> Result<&EntreePersona> {
        let id = texte(db, noeud, "id").and_then(|id| id.parse::<Uuid>().ok());
        let e = id.and_then(|id| self.par_id.get(&id));
        e.filter(|e| e.noeud == noeud).ok_or_else(|| {
            anyhow!(
                "le nœud Persona {noeud:?} est en quarantaine (illisible à l'ouverture) : la réponse \
                 serait partielle, elle est refusée"
            )
        })
    }

    /// The personas of a project, by identifier; the global ones for `None`.
    fn de(&self, projet: Option<Uuid>) -> impl Iterator<Item = &EntreePersona> {
        let siennes = self.par_projet.get(&projet).into_iter().flatten();
        siennes.filter_map(|id| self.par_id.get(id))
    }

    pub(super) fn du_projet(&self, projet: Uuid) -> impl Iterator<Item = &EntreePersona> {
        self.de(Some(projet))
    }

    fn inscrire(&mut self, e: EntreePersona) {
        let siennes = self.par_projet.entry(e.persona.project_id).or_default();
        siennes.insert(e.persona.id);
        self.par_id.insert(e.persona.id, e);
    }

    fn oublier(&mut self, id: Uuid) {
        let Some(e) = self.par_id.remove(&id) else {
            return;
        };
        if let Some(siennes) = self.par_projet.get_mut(&e.persona.project_id) {
            siennes.remove(&id);
        }
    }

    /// Rebuilds the index: drafts and marked deletions go, what was cut is finished, what does not read
    /// is quarantined (named in the report, left untouched, its id reserved).
    pub(super) fn reconstruire(db: &ObrainDB, rapport: &mut RapportOuverture) -> Self {
        rapport.mises_a_jour_achevees += achever_les_mises_a_jour(db, LABEL);
        let store = db.store();
        let mut index = Self::default();
        for noeud in etiquettes::noeuds(db, LABEL) {
            let n = db.get_node(noeud);
            let porte = |cle| n.as_ref().is_some_and(|n| n.get_property(cle).is_some());
            if porte(SUPPRESSION) {
                supprimer_a_l_ouverture(db, noeud);
                rapport.suppressions_achevees += 1;
                continue;
            }
            let vide = n.as_ref().is_some_and(|n| n.properties.is_empty());
            if porte(BROUILLON) || (vide && store.out_degree(noeud) == 0) {
                supprimer_a_l_ouverture(db, noeud);
                rapport.brouillons_supprimes += 1;
                continue;
            }
            trace::achever(db, noeud, rapport);
            let lue = EntreePersona::decoder(db, noeud).and_then(|e| {
                match index.par_id.contains_key(&e.persona.id) {
                    true => bail!("id {} déjà pris", e.persona.id),
                    false => Ok(e),
                }
            });
            match lue {
                Ok(e) => index.inscrire(e),
                Err(e) => {
                    let id = texte(db, noeud, "id").and_then(|id| id.parse::<Uuid>().ok());
                    index.reserves.extend(id);
                    rapport
                        .en_quarantaine
                        .push(format!("nœud Persona {noeud:?} : {e}"));
                }
            }
        }
        index
    }
}

/// Set properties on a persona node (one engine write each, in order), re-decode it, make
/// the write durable and publish it. `Ok(false)`: no such persona, nothing written.
pub(super) fn ecrire_proprietes_de_persona(
    w: &mut Ecriture<'_>,
    id: Uuid,
    proprietes: Vec<(&'static str, Value)>,
) -> Result<bool> {
    let Some(noeud) = w.index()?.personas.noeud_de(id) else {
        return Ok(false);
    };
    for (cle, valeur) in proprietes {
        w.etape()?;
        w.poser(noeud, cle, valeur);
    }
    publier_persona(w, noeud)?;
    Ok(true)
}

/// The same as ONE change, under the update marker of `analytics.rs`: a cut leaves the persona as
/// it was, or, once the marker is there, as opening finishes it.
pub(super) fn changer_une_persona(
    w: &mut Ecriture<'_>,
    id: Uuid,
    proprietes: Vec<(&'static str, Value)>,
) -> Result<bool> {
    let Some(noeud) = w.index()?.personas.noeud_de(id) else {
        return Ok(false);
    };
    ecritures(w, |w| poser_par_marqueur(w, noeud, proprietes))?;
    publier_persona(w, noeud)?;
    Ok(true)
}

/// Decodes back a persona just written, makes the write durable, publishes it.
fn publier_persona(w: &mut Ecriture<'_>, noeud: NodeId) -> Result<()> {
    let e = w.apres_ecriture(EntreePersona::decoder(w.db, noeud))?;
    w.rendre_durable()?;
    w.index_mut()?.personas.inscrire(e);
    Ok(())
}

impl ObrainGraphStore {
    /// The persona entry of `id`, cloned (a write publishes a new state).
    pub(super) fn entree_persona(w: &Ecriture<'_>, id: Uuid) -> Result<Option<EntreePersona>> {
        Ok(w.index()?.personas.par_id.get(&id).cloned())
    }

    /// Deletes a persona with all its links, its children's to it included.
    fn supprimer_la_persona(w: &mut Ecriture<'_>, e: &EntreePersona) -> Result<()> {
        let (noeud, id) = (e.noeud, e.persona.id);
        w.verifier_vivants(&[noeud], &format!("suppression de la persona {id}"))?;
        ecritures(w, |w| {
            w.etape()?;
            w.poser(noeud, SUPPRESSION, Value::from(true));
            detacher(w, noeud)
        })?;
        w.rendre_durable()?;
        w.index_mut()?.personas.oublier(id);
        Ok(())
    }
}

#[async_trait]
impl PersonaStore for ObrainGraphStore {
    async fn create_persona(&self, persona: &PersonaNode) -> Result<()> {
        let p = persona.clone();
        let proprietes = proprietes_de_creation(&p)?;
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let projet = {
                let etat = w.index()?;
                if etat.personas.par_id.contains_key(&p.id) {
                    bail!(
                        "une persona d'id {} existe déjà (unicité de Persona.id)",
                        p.id
                    );
                }
                if etat.personas.reserves.contains(&p.id) {
                    bail!(
                        "l'id {} est réservé : un nœud Persona de cet id est sur disque, illisible à \
                         l'ouverture (quarantaine)",
                        p.id
                    );
                }
                let projet = p.project_id.map(|projet| {
                    let noeud = etat.projets.noeud_de(projet);
                    noeud.ok_or_else(|| Missing::new("Project", projet))
                });
                projet.transpose()?
            };
            let noeud = ecritures(w, |w| {
                w.etape()?;
                let noeud = etiquettes::nouveau(w, LABEL);
                w.etape()?;
                w.poser(noeud, BROUILLON, Value::from(true));
                for (cle, valeur) in proprietes {
                    w.etape()?;
                    w.poser(noeud, cle, valeur);
                }
                if let Some(projet) = projet {
                    w.etape()?;
                    w.db.create_edge(noeud, projet, APPARTIENT);
                }
                w.etape()?;
                w.db.remove_node_property(noeud, BROUILLON);
                Ok(noeud)
            })?;
            publier_persona(w, noeud)
        })
        .await
    }

    async fn get_persona(&self, id: Uuid) -> Result<Option<PersonaNode>> {
        self.lire(|_, etat| Ok(etat.personas.par_id.get(&id).map(|e| e.persona.clone())))
    }

    async fn update_persona(&self, persona: &PersonaNode) -> Result<()> {
        if !persona.energy.is_finite() {
            bail!(
                "`energy` non fini ({}) refusé : c'est la clé de tri des listes",
                persona.energy
            );
        }
        let p = persona.clone();
        let optionnelles = proprietes_optionnelles(&p)?;
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let noeud = w.index()?.personas.noeud_de(p.id);
                let noeud = noeud.ok_or_else(|| Missing::new("Persona", p.id))?;
                let mut fixes: Vec<(&str, Value)> = vec![
                    ("name", Value::from(p.name.clone())),
                    ("description", Value::from(p.description.clone())),
                    ("status", Value::from(p.status.to_string())),
                    ("energy", Value::from(p.energy)),
                    ("cohesion", Value::from(p.cohesion)),
                    ("activation_count", Value::from(p.activation_count)),
                    ("success_rate", Value::from(p.success_rate)),
                    ("avg_duration_secs", Value::from(p.avg_duration_secs)),
                ];
                let mut a_retirer: Vec<&str> = Vec::new();
                for (cle, valeur) in optionnelles {
                    match valeur {
                        Some(v) => fixes.push((cle, v)),
                        None => a_retirer.push(cle),
                    }
                }
                match p.last_activated {
                    Some(d) => fixes.push(("last_activated", Value::from(d.to_rfc3339()))),
                    // Read as absent because it is UNREADABLE: the raw value is
                    // kept, an update never removes what it did not read as absent.
                    None if super::date_brute_illisible(w.db, noeud, "last_activated") => {}
                    None => a_retirer.push("last_activated"),
                }
                fixes.push(("updated_at", Value::from(Utc::now().to_rfc3339())));
                for (cle, valeur) in fixes {
                    w.etape()?;
                    w.poser(noeud, cle, valeur);
                }
                for cle in a_retirer {
                    w.etape()?;
                    w.db.remove_node_property(noeud, cle);
                }
                publier_persona(w, noeud)
            },
        )
        .await
    }

    async fn delete_persona(&self, id: Uuid) -> Result<bool> {
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let Some(e) = Self::entree_persona(w, id)? else {
                return Ok(false);
            };
            Self::supprimer_la_persona(w, &e)?;
            Ok(true)
        })
        .await
    }

    async fn list_personas_among(
        &self,
        wanted: &PersonasWanted<'_>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<PersonaNode>, usize)> {
        self.lire(|_, etat| {
            let siennes = wanted.projects.iter().copied().collect::<BTreeSet<Uuid>>();
            let de = siennes.into_iter().map(Some);
            let de = de.chain(wanted.global.then_some(None));
            let personas = de.flat_map(|projet| etat.personas.de(projet));
            let personas = personas.map(|e| &e.persona).filter(|p| wanted.holds(p));
            let mut personas: Vec<&PersonaNode> = personas.collect();
            personas.sort_by(|a, b| wanted.order(a, b));
            let total = personas.len();
            let page = personas.into_iter().skip(offset).take(limit);
            Ok((page.cloned().collect(), total))
        })
    }

    async fn list_personas(
        &self,
        project_id: Uuid,
        status: Option<PersonaStatus>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<PersonaNode>, usize)> {
        let wanted = PersonasWanted {
            projects: &[project_id],
            status,
            ..Default::default()
        };
        self.list_personas_among(&wanted, limit, offset).await
    }

    async fn list_global_personas(&self) -> Result<Vec<PersonaNode>> {
        let wanted = PersonasWanted {
            global: true,
            ..Default::default()
        };
        let (all, _) = self.list_personas_among(&wanted, usize::MAX, 0).await?;
        Ok(all)
    }

    async fn what_personas_know(&self, personas: &[Uuid]) -> Result<HashMap<Uuid, Knows>> {
        self.ce_que_les_personas_savent(personas).await
    }

    async fn get_community_files(
        &self,
        project_id: Uuid,
        community_id: i64,
    ) -> Result<Vec<String>> {
        self.fichiers_de_la_communaute(project_id, community_id)
            .await
    }

    async fn increment_persona_activation(&self, persona_id: Uuid) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                // An absent persona is a no-op, as Neo4j's MATCH.
                let Some(e) = Self::entree_persona(w, persona_id)? else {
                    return Ok(());
                };
                let maintenant = Value::from(Utc::now().to_rfc3339());
                let compte = Value::from(e.persona.activation_count + 1);
                let changements = vec![
                    ("activation_count", compte),
                    ("last_activated", maintenant.clone()),
                    ("updated_at", maintenant),
                ];
                ecrire_proprietes_de_persona(w, persona_id, changements).map(|_| ())
            },
        )
        .await
    }

    // ---- its links ----------------------------------------------------------

    async fn add_persona_skill(&self, persona_id: Uuid, skill_id: Uuid) -> Result<()> {
        let lien = Lien::vers(MAITRISE, EntityType::Skill, skill_id);
        self.lier_la_persona(persona_id, lien).await
    }

    async fn remove_persona_skill(&self, persona_id: Uuid, skill_id: Uuid) -> Result<()> {
        let lien = Lien::vers(MAITRISE, EntityType::Skill, skill_id);
        self.delier_la_persona(persona_id, lien).await
    }

    async fn add_persona_protocol(&self, persona_id: Uuid, protocol_id: Uuid) -> Result<()> {
        let lien = Lien::vers(SUIT, EntityType::Protocol, protocol_id);
        self.lier_la_persona(persona_id, lien).await
    }

    async fn remove_persona_protocol(&self, persona_id: Uuid, protocol_id: Uuid) -> Result<()> {
        let lien = Lien::vers(SUIT, EntityType::Protocol, protocol_id);
        self.delier_la_persona(persona_id, lien).await
    }

    async fn set_persona_feature_graph(
        &self,
        persona_id: Uuid,
        feature_graph_id: Uuid,
    ) -> Result<()> {
        self.cadrer_la_persona(persona_id, Some(feature_graph_id))
            .await
    }

    async fn remove_persona_feature_graph(&self, persona_id: Uuid) -> Result<()> {
        self.cadrer_la_persona(persona_id, None).await
    }

    async fn add_persona_file(&self, persona_id: Uuid, file_path: &str, weight: f64) -> Result<()> {
        let lien = Lien::vers(SAIT, EntityType::File, file_path).de_poids(Poids::Vaut(weight));
        self.lier_la_persona(persona_id, lien).await
    }

    async fn remove_persona_file(&self, persona_id: Uuid, file_path: &str) -> Result<()> {
        let lien = Lien::vers(SAIT, EntityType::File, file_path);
        self.delier_la_persona(persona_id, lien).await
    }

    async fn add_persona_function(
        &self,
        persona_id: Uuid,
        function_id: &str,
        weight: f64,
    ) -> Result<()> {
        let lien =
            Lien::vers(SAIT, EntityType::Function, function_id).de_poids(Poids::Vaut(weight));
        self.lier_la_persona(persona_id, lien).await
    }

    async fn remove_persona_function(&self, persona_id: Uuid, function_id: &str) -> Result<()> {
        let lien = Lien::vers(SAIT, EntityType::Function, function_id);
        self.delier_la_persona(persona_id, lien).await
    }

    async fn add_persona_note(&self, persona_id: Uuid, note_id: Uuid, weight: f64) -> Result<()> {
        let lien = Lien::vers(UTILISE, EntityType::Note, note_id).de_poids(Poids::Vaut(weight));
        self.lier_la_persona(persona_id, lien).await
    }

    async fn remove_persona_note(&self, persona_id: Uuid, note_id: Uuid) -> Result<()> {
        let lien = Lien::vers(UTILISE, EntityType::Note, note_id);
        self.delier_la_persona(persona_id, lien).await
    }

    async fn add_persona_decision(
        &self,
        persona_id: Uuid,
        decision_id: Uuid,
        weight: f64,
    ) -> Result<()> {
        let lien =
            Lien::vers(UTILISE, EntityType::Decision, decision_id).de_poids(Poids::Vaut(weight));
        self.lier_la_persona(persona_id, lien).await
    }

    async fn remove_persona_decision(&self, persona_id: Uuid, decision_id: Uuid) -> Result<()> {
        let lien = Lien::vers(UTILISE, EntityType::Decision, decision_id);
        self.delier_la_persona(persona_id, lien).await
    }

    async fn add_persona_extends(&self, child_id: Uuid, parent_id: Uuid) -> Result<()> {
        self.etendre_une_persona(child_id, parent_id).await
    }

    async fn remove_persona_extends(&self, child_id: Uuid, parent_id: Uuid) -> Result<()> {
        self.ne_plus_etendre(child_id, parent_id).await
    }

    async fn auto_link_note_to_persona(
        &self,
        persona_id: Uuid,
        note_id: Uuid,
        weight: f64,
    ) -> Result<()> {
        let lien = Lien::vers(UTILISE, EntityType::Note, note_id).de_poids(Poids::AuMoins(weight));
        self.lier_la_persona(persona_id, lien).await
    }

    async fn auto_link_decision_to_persona(
        &self,
        persona_id: Uuid,
        decision_id: Uuid,
        weight: f64,
    ) -> Result<()> {
        let lien =
            Lien::vers(UTILISE, EntityType::Decision, decision_id).de_poids(Poids::AuMoins(weight));
        self.lier_la_persona(persona_id, lien).await
    }

    async fn auto_link_file_to_persona(
        &self,
        persona_id: Uuid,
        file_path: &str,
        weight: f64,
    ) -> Result<()> {
        let lien = Lien::vers(SAIT, EntityType::File, file_path).de_poids(Poids::AuMoins(weight));
        self.lier_la_persona(persona_id, lien).await
    }

    async fn get_persona_subgraph(&self, persona_id: Uuid) -> Result<PersonaSubgraph> {
        self.sous_graphe_de_la_persona(persona_id).await
    }

    // ---- who something concerns ---------------------------------------------

    async fn find_personas_for_file(
        &self,
        file_path: &str,
        project_id: Uuid,
    ) -> Result<Vec<(PersonaNode, f64)>> {
        self.personas_du_fichier(file_path, project_id).await
    }

    async fn get_all_persona_knows(
        &self,
        project_id: Uuid,
    ) -> Result<Vec<(PersonaNode, String, f64)>> {
        self.tout_ce_qui_est_su(project_id).await
    }

    async fn find_adjacent_personas(
        &self,
        file_path: &str,
        project_id: Uuid,
    ) -> Result<Vec<(Uuid, String)>> {
        self.personas_voisines(file_path, project_id).await
    }

    async fn find_relevant_personas_for_note(
        &self,
        file_paths: &[String],
        project_id: Uuid,
    ) -> Result<Vec<(Uuid, f64)>> {
        self.personas_de_la_note(file_paths, project_id).await
    }

    async fn find_relevant_personas_for_decision(
        &self,
        decision_id: Uuid,
        project_id: Uuid,
    ) -> Result<Vec<(Uuid, f64)>> {
        self.personas_de_la_decision(decision_id, project_id).await
    }

    async fn find_synapse_linked_personas(
        &self,
        persona_id: Uuid,
    ) -> Result<Vec<(Uuid, String, f64)>> {
        self.personas_reliees_par_les_notes(persona_id).await
    }

    async fn compute_persona_affinity(
        &self,
        persona_a: Uuid,
        persona_b: Uuid,
    ) -> Result<PersonaAffinityScore> {
        self.affinite_des_personas(persona_a, persona_b).await
    }

    // ---- their upkeep -------------------------------------------------------

    async fn maintain_personas(&self, project_id: Uuid) -> Result<(usize, usize, usize)> {
        self.entretenir_les_personas(project_id).await
    }

    async fn detect_personas(&self, project_id: Uuid) -> Result<Vec<PersonaProposal>> {
        self.proposer_des_personas(project_id).await
    }

    async fn merge_personas(&self, keep_id: Uuid, merge_id: Uuid) -> Result<()> {
        self.fusionner_les_personas(keep_id, merge_id).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neo4j::models::{PersonaOrigin, ProjectNode, ProjectProfile};
    use crate::neo4j::traits::{NoteStore, ProjectStore};
    use crate::notes::{Note, NoteType};
    use crate::obrain::Creation;
    use chrono::TimeZone;

    fn projet() -> ProjectNode {
        let id = Uuid::new_v4();
        ProjectNode {
            id,
            name: "persona".into(),
            slug: format!("persona-{id}"),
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

    pub(crate) fn persona(projet: Option<Uuid>, nom: &str, energie: f64) -> PersonaNode {
        PersonaNode {
            id: Uuid::new_v4(),
            project_id: projet,
            name: nom.into(),
            description: format!("{nom} desc"),
            status: PersonaStatus::Active,
            complexity_default: Some("complex".into()),
            timeout_secs: Some(600),
            max_cost_usd: Some(1.5),
            model_preference: None,
            system_prompt_override: None,
            energy: energie,
            cohesion: 0.2,
            activation_count: 3,
            success_rate: 0.9,
            avg_duration_secs: 12.0,
            last_activated: None,
            energy_boost_accumulated: 0.1,
            energy_history: vec![0.4, 0.5],
            origin: PersonaOrigin::AutoBuild,
            created_at: Utc.timestamp_opt(1_700_000_000, 0).unwrap(),
            updated_at: None,
        }
    }

    #[tokio::test]
    async fn cycle_de_vie_ordre_et_aretes() {
        let store = ObrainGraphStore::open_temporary().unwrap();
        let p = projet();
        store.create_project(&p).await.unwrap();
        let a = persona(Some(p.id), "a", 0.3);
        let b = persona(Some(p.id), "b", 0.9);
        let g = persona(None, "globale", 0.5);
        for x in [&a, &b, &g] {
            store.create_persona(x).await.unwrap();
        }
        assert!(store.create_persona(&a).await.is_err(), "id unique");
        let mut orpheline = persona(Some(Uuid::new_v4()), "orpheline", 0.1);
        assert!(store.create_persona(&orpheline).await.is_err());
        orpheline.project_id = None;
        orpheline.energy = f64::NAN;
        assert!(store.create_persona(&orpheline).await.is_err());

        let relue = store.get_persona(a.id).await.unwrap().unwrap();
        assert_eq!(relue.energy_history, vec![0.4, 0.5]);
        assert_eq!(relue.origin, PersonaOrigin::AutoBuild);
        assert_eq!(relue.timeout_secs, Some(600));
        let (liste, total) = store.list_personas(p.id, None, 10, 0).await.unwrap();
        assert_eq!(total, 2);
        assert_eq!(
            liste.iter().map(|x| x.id).collect::<Vec<_>>(),
            vec![b.id, a.id]
        );
        assert_eq!(store.list_global_personas().await.unwrap()[0].id, g.id);

        // Arêtes : note, héritage.
        let n = Note::new(Some(p.id), NoteType::Tip, "astuce".into(), "alice".into());
        store.create_note(&n).await.unwrap();
        store.add_persona_note(a.id, n.id, 0.4).await.unwrap();
        store
            .auto_link_note_to_persona(a.id, n.id, 0.2)
            .await
            .unwrap();
        store.add_persona_extends(a.id, b.id).await.unwrap();
        store.add_persona_extends(b.id, g.id).await.unwrap();
        let sg = store.get_persona_subgraph(a.id).await.unwrap();
        assert_eq!(sg.notes.len(), 1);
        assert_eq!(sg.notes[0].weight, 0.4, "auto-link garde le maximum");
        assert_eq!(
            sg.parents
                .iter()
                .map(|r| r.entity_id.clone())
                .collect::<Vec<_>>(),
            vec![b.id.to_string(), g.id.to_string()]
        );
        assert_eq!(
            store.get_persona_subgraph(b.id).await.unwrap().children[0].entity_id,
            a.id.to_string()
        );
        // La note supprimée emporte l'arête.
        store.delete_note(n.id).await.unwrap();
        assert!(store
            .get_persona_subgraph(a.id)
            .await
            .unwrap()
            .notes
            .is_empty());
        // La parente supprimée emporte l'héritage.
        assert!(store.delete_persona(b.id).await.unwrap());
        assert!(!store.delete_persona(b.id).await.unwrap());
        assert!(store
            .get_persona_subgraph(a.id)
            .await
            .unwrap()
            .parents
            .is_empty());

        store.increment_persona_activation(a.id).await.unwrap();
        let relue = store.get_persona(a.id).await.unwrap().unwrap();
        assert_eq!(relue.activation_count, 4);
        assert!(relue.last_activated.is_some());
    }

    #[tokio::test]
    async fn persona_et_aretes_survivent_a_la_reouverture() {
        use crate::neo4j::models::FeatureGraphNode;
        use crate::neo4j::traits::FeatureGraphStore;
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("base");
        let p = projet();
        let a = persona(Some(p.id), "a", 0.3);
        let b = persona(None, "b", 0.3);
        let n = Note::new(Some(p.id), NoteType::Tip, "astuce".into(), "alice".into());
        let fg = FeatureGraphNode {
            id: Uuid::new_v4(),
            name: "fg".into(),
            description: None,
            project_id: p.id,
            created_at: Utc::now(),
            updated_at: Utc::now(),
            entity_count: None,
            entry_function: None,
            build_depth: None,
            include_relations: None,
            filter_community: None,
        };
        {
            let store = ObrainGraphStore::open(&chemin, Creation::Permise).unwrap();
            store.create_project(&p).await.unwrap();
            store.create_note(&n).await.unwrap();
            store.create_feature_graph(&fg).await.unwrap();
            store.create_persona(&a).await.unwrap();
            store.create_persona(&b).await.unwrap();
            store.add_persona_note(a.id, n.id, 0.7).await.unwrap();
            store.add_persona_extends(a.id, b.id).await.unwrap();
            store.set_persona_feature_graph(a.id, fg.id).await.unwrap();
            store.close().await.unwrap();
        }
        let store = ObrainGraphStore::open(&chemin, Creation::Interdite).unwrap();
        assert!(store.rapport_d_ouverture().en_quarantaine.is_empty());
        let sg = store.get_persona_subgraph(a.id).await.unwrap();
        assert_eq!(sg.notes[0].weight, 0.7);
        assert_eq!(sg.parents[0].entity_id, b.id.to_string());
        assert_eq!(sg.feature_graph_id, Some(fg.id));
        assert_eq!(sg.stats.total_entities, 2);
        // Le graphe supprimé emporte la portée.
        store.delete_feature_graph(fg.id).await.unwrap();
        assert_eq!(
            store
                .get_persona_subgraph(a.id)
                .await
                .unwrap()
                .feature_graph_id,
            None
        );
    }
}
