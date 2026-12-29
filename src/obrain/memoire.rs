//! `AnalyticsStore` on obrain, the memory layer of the notes: the forgetting passes over the
//! `SYNAPSE` edges, the lifecycle sweep of the notes, the notes the heuristic authored, and the
//! knowledge-gap audit. The methods are declared in `analytics.rs`, which delegates here. In Rust
//! over the indexes and the edges of the engine, no query language.
//!
//! # What serves (8)
//!
//! `decay_synapses`, `decay_project_synapses`, `count_inactive_synapses`,
//! `archive_inactive_synapses`, `consolidate_memory`, `auto_observed_report`,
//! `archive_unconfirmed_auto_observed`, `audit_knowledge_gaps`.
//!
//! # The forgetting passes (`decay_synapses`, `decay_project_synapses`)
//!
//! The model is `crate::neurons::forgetting`; the four steps are those of
//! `Neo4jClient::forgetting_pass`:
//!
//! 1. proportional decay of every `SYNAPSE` edge in scope (`DecayPolicy::decayed_in_pass`),
//!    `w · 2^(−Δt / h)`, `Δt` read from the edge's own `decayed_at` (an edge with none is stamped,
//!    not decayed), `h` by provenance, held at the protection floor when it was reinforced
//!    `protected_after` times. An edge with a DEAD END keeps its weight: it waits for step 2 as it
//!    was. Its stamp moves like the others, so a note that comes back is not charged for that time;
//! 2. the dead ends are archived, with `forgotten_reason = 'endpoint_inactive'` and no condition of
//!    weight, age, reinforcement or degree. A dead end is a `Note` with a status outside
//!    `crate::notes::LINK_KEEPING_NOTE_STATUSES` (`obsolete`, `archived`); a decision and a note
//!    with no status are never judged;
//! 3. archive, never destroy: an edge below the forget threshold, never proven by use, untouched
//!    for `forget_after_days`, becomes a `FORGOTTEN` edge carrying all its properties, with
//!    `forgotten_at` and `forgotten_reason = 'decay'`. Steps 2 and 3 share ONE cap, step 2 first;
//! 4. the scars of EVERY note and decision heal by `0.02 · 0.05`, whatever the scope (Neo4j's
//!    query has no scope on this step: a project pass heals the scars of all projects; reproduced).
//!
//! A project pass of a dormant project does nothing (not even step 4). The global pass leaves the
//! edges leaving a note of a dormant project alone.
//!
//! ## A pass is made of short writes
//!
//! A base in production has 700,000 synapses, and PO forgets by itself every two hours. As one write,
//! the pass held the base for half a minute, and everybody who wrote waited. It reads the nodes by
//! batches of [`PORTEURS_PAR_LOT`], writes the edges by batches of [`OUBLI_PAR_LOT`], and leaves the
//! others as long as each batch took ([`REPIT`] at most). A batch is durable on its own, and reads
//! again what it changes: an edge that went meanwhile is left, one that was reinforced is judged on
//! what it holds then. A pass that is cut has done its first batches. The next one takes the rest up:
//! the weight of an edge is valid as of its own `decayed_at`, so nothing is charged twice, nor lost.
//! The archives (steps 2 and 3) go before the weights of the others (step 1).
//!
//! ## One archive per direction, never poorer
//!
//! A direction that already has `FORGOTTEN` edges when it is archived again (archived, recreated by
//! the backfill, archived) ends with ONE, merged as `ARCHIVE_SYNAPSE_TAIL` does: the highest weight
//! and the highest reinforcement count, the date and the reason of this archiving, and the first
//! date the direction was archived in `first_forgotten_at`. SEVERAL old ones merge the same way: a
//! migrated base can hold them (Neo4j used to stack them) and so can a cut between the creation of
//! the new one and the deletion of the old one. Parallel synapses in one direction (no writer here
//! makes them, a migrated base can hold them) end in the same ONE: the strongest gives its
//! properties, the others what they have of higher. Each is counted, and counts in the cap.
//!
//! # The stock of dead ends (`count_inactive_synapses`, `archive_inactive_synapses`)
//!
//! The directed edges with a dead end, those with an end in the project when one is given (the raw
//! `project_id` of a node: a decision has none). The archive is the merge above, in calls to the
//! writer of at most `INACTIVE_ARCHIVE_BATCH` edges, each durable on its own, the sources taken in
//! the order of their ids: a call cut between two of them has archived the first ones, and the next
//! call finds what is left. An operator action: unlike the pass, it does not skip a dormant project.
//!
//! ## The ORDER of the archive, named
//!
//! Neo4j's archive is `… WITH a, b, s LIMIT $cap` with no `ORDER BY`: WHICH edges the cap lets
//! through is whatever the engine produces first, and the degree floor is evaluated on the state
//! BEFORE the pass (so a node of degree 4 could lose three edges in one pass, below
//! `min_degree`). Neither can be reproduced, and neither is a reference. This backend defines a
//! TOTAL order and a stricter floor, both named:
//!
//! - the candidates are ranked by weight ascending (the weakest first), then by the id of the
//!   source note, then by the id of the target (`f64::total_cmp`, then the string order of the
//!   ids);
//! - the degree floor is checked on the LIVE degrees: an edge is archived only while both its ends
//!   keep strictly more than `min_degree` outgoing `SYNAPSE` edges after the edges the pass has
//!   already archived. A node is therefore never taken below `min_degree` by step 3 of one pass,
//!   which is what the documentation of the policy promises. The dead ends of step 2 ignore that
//!   floor (as in Neo4j), and what they took counts in the degrees step 3 reads.
//!
//! ## Other differences with the Neo4j adapter
//!
//! - **A weight that is absent or not a number refuses the pass** (Neo4j writes a null weight,
//!   i.e. removes it), as `synapse.rs`. Non-finite policy values refuse.
//! - **A scan refuses when a note or a decision was quarantined at open.**
//! - **Elapsed time is a whole number of seconds** truncated toward zero, as
//!   `duration.inSeconds(…).seconds`.
//! - **A status that is not a string refuses**, as an unreadable date of an old archive does:
//!   Neo4j would read the first as a dead end and the second as a value it cannot compare.
//! - **Nothing is swallowed**: the scar step and the counts, which Neo4j wraps in `if let Ok`,
//!   propagate their errors.
//!
//! ## Atomicity
//!
//! An archived edge is created (`FORGOTTEN`) BEFORE the `SYNAPSE` edge is deleted: a cut leaves
//! both, readable, never a lost edge; the next pass finds the `FORGOTTEN` edges of the direction and
//! merges them, and so does a revival (`synapse.rs`). The engine journals the archive one property
//! at a time (by name, so its weight last): a process killed inside that write leaves an archive
//! with some of them only. The synapse and the older archives are still there and hold what it was
//! to say, and what it lacks is nothing to keep: the next pass writes the whole one and deletes it.
//! Step 1 writes `decayed_at` BEFORE `weight`: a
//! cut loses the decay of one interval, it never charges it twice. Every multi-write is under
//! `ecritures`: a cut makes the store refuse everything until reopened (`indetermine`).
//!
//! # The lifecycle sweep (`consolidate_memory`)
//!
//! The notes whose `status` is `active`, in the order `(energy, id)`, each judged by
//! `NoteLifecycleManager` exactly as `Neo4jClient::consolidate_memory` does (auto-archive,
//! ephemeral expiry, promotion). The usage signal is the greatest of `activation_count`,
//! `reactivation_count` and the number of `SYNAPSE` edges touching the note. It REFUSES when a
//! note was quarantined at open (the sweep would skip it; Neo4j logs and skips it, here that is
//! a refusal, as `synapse.rs`), and when the history of a note to change (`changes_json`) is
//! present and unreadable (Neo4j would overwrite it with an empty one plus the new entry). The
//! two properties of a change are written history FIRST, meaning (`status`, `memory_horizon`)
//! LAST: a cut leaves a history entry without its effect, never an effect without its trace.
//!
//! # The auto-observed notes
//!
//! `auto_observed_report` groups by the RAW `(status, note_type, importance)`, ordered by count
//! descending then the three strings; `archive_unconfirmed_auto_observed` sets `status` to
//! `archived`, one property per note (each is atomic), for the active notes of the scope that no
//! person confirmed. Both refuse when a note was quarantined.
//!
//! # The census (`count_relationships`)
//!
//! Every relationship type of the base, by name, with how many there are. What nothing is linked to in a project
//! (`audit_knowledge_gaps`) is counted from the indexes (`bilans.rs`).

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use chrono::{DateTime, Duration, Utc};
use obrain_common::types::{EdgeId, NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::synapse::{
    aretes_de, fini, genre_de, id_du_noeud, instant, lire_arete, nombre_du_noeud, projet_du_noeud,
    projets_endormis, propriete, refus_si_notes_en_quarantaine, statut_brut_actif, supprimer_arete,
    synapses_autour, synapses_de, Arete, Genre, OUBLIE, SYNAPSE,
};
use super::task::ecritures;
use super::{decision, note, Ecriture, Etat, ObrainGraphStore};
use crate::neo4j::models::RelTypeCount;
use crate::neurons::forgetting::{
    DecayPolicy, PassReport, FORGOTTEN_BY_DECAY, FORGOTTEN_ENDPOINT_INACTIVE,
    INACTIVE_ARCHIVE_BATCH, INACTIVE_ARCHIVE_MAX_BATCHES,
};
use crate::notes::lifecycle::NoteLifecycleManager;
use crate::notes::{ChangeType, MemoryHorizon, NoteChange, LINK_KEEPING_NOTE_STATUSES};

/// What a pass heals of a scar: `0.02 · 0.05` (`SCAR_DECAY_PER_PASS` in `neo4j/note.rs`).
const CICATRISATION_PAR_PASSE: f64 = 0.02 * 0.05;

// ============================================================================
// The forgetting passes
// ============================================================================

/// How many nodes are read at a time, and how many edges are written: the longest that anybody else
/// waits for a pass.
const PORTEURS_PAR_LOT: usize = 256;
const OUBLI_PAR_LOT: usize = 256;
/// The longest that a pass leaves to the others between two batches.
const REPIT: std::time::Duration = std::time::Duration::from_millis(100);

/// The policy of a pass and its instant, the same for all its batches.
#[derive(Clone)]
struct Passe {
    p: DecayPolicy,
    now: DateTime<Utc>,
    methode: &'static str,
}

/// A node that carries `SYNAPSE` edges: a note or a decision.
#[derive(Clone)]
struct Porteur {
    noeud: NodeId,
    id: Uuid,
    /// Whether the pass decays the synapses that leave it.
    dedans: bool,
}

/// What a pass says of one edge, from what the edge holds now.
struct Jugement {
    nouveau: f64,
    /// Why it may be archived.
    raison: Option<&'static str>,
    protegee: bool,
    /// False when what it holds already says all that the pass would write.
    a_ecrire: bool,
}

impl Passe {
    fn juger(&self, a: &Arete, morte: bool) -> Result<Jugement> {
        let (p, id) = (&self.p, a.id);
        let date = |cle: &str| {
            let Some(v) = a.get(cle) else { return Ok(None) };
            super::date_valeur(v, cle).map_err(|e| anyhow!("{} : arête {id:?} : {e}", self.methode))
        };
        let poids = a.poids()?;
        let renforts = a.nombre("reinforcement_count")?.unwrap_or(0.0);
        // The weight is valid AS OF its own `decayed_at`; none: stamped now.
        let depuis = date("decayed_at")?;
        let ecoule = depuis.map_or(0, |d| (self.now - d).num_seconds().max(0));
        let source = a.texte("source").unwrap_or("");
        // `as` saturates, and drops the fraction no counter has.
        let nouveau = p.decayed_in_pass(poids, ecoule as f64, source, renforts as u32, !morte);
        let raison = if morte {
            Some(FORGOTTEN_ENDPOINT_INACTIVE)
        } else if nouveau < p.forget_threshold && renforts < f64::from(p.protected_after) {
            // `coalesce(last_reinforced_at, created_at) < now - forget_after_days`: no date at all is
            // NULL, so the edge is left alone.
            let touchee = match a.get("last_reinforced_at") {
                Some(_) => date("last_reinforced_at")?,
                None => date("created_at")?,
            };
            let limite = self.now - Duration::days(p.forget_after_days);
            (touchee.is_some_and(|t| t < limite)).then_some(FORGOTTEN_BY_DECAY)
        } else {
            None
        };
        Ok(Jugement {
            nouveau,
            raison,
            protegee: renforts as u32 >= p.protected_after,
            a_ecrire: depuis.is_none() || ecoule > 0 || nouveau != poids,
        })
    }

    /// Steps 2 and 3 for these edges, in this order and at most `reste` of them: those that went, or
    /// that changed since they were chosen, are left. Answers which are archived.
    fn archiver_un_lot(
        &self,
        w: &mut Ecriture<'_>,
        lot: &[EdgeId],
        raison: &'static str,
        reste: usize,
    ) -> Result<Vec<EdgeId>> {
        let maintenant = instant(self.now);
        let mut bouts = BoutsMorts::default();
        // The outgoing degrees, as this batch leaves them.
        let mut degre: HashMap<NodeId, usize> = HashMap::new();
        let mut a_archiver = AArchiver::default();
        let mut prises = Vec::new();
        for id in lot {
            if prises.len() >= reste {
                break;
            }
            let Some(mut synapse) = synapse_si_la(w.db, *id)? else {
                continue;
            };
            let morte = bouts.touche(w.db, &synapse)?;
            let j = self.juger(&synapse, morte)?;
            if j.raison != Some(raison) {
                continue;
            }
            for noeud in [synapse.de, synapse.vers] {
                if let Entry::Vacant(a_lire) = degre.entry(noeud) {
                    a_lire.insert(synapses_de(w.db, noeud, Direction::Outgoing)?.len());
                }
            }
            // The live floor of step 3: this edge leaves its source.
            let au_plancher = |noeud| degre[&noeud] <= self.p.min_degree;
            if raison == FORGOTTEN_BY_DECAY
                && (au_plancher(synapse.de) || au_plancher(synapse.vers))
            {
                continue;
            }
            *degre.entry(synapse.de).or_insert(1) -= 1;
            // An edge goes with the weight and the stamp of step 1.
            synapse.p.insert("weight".into(), Value::from(j.nouveau));
            synapse.p.insert("decayed_at".into(), maintenant.clone());
            a_archiver.ajouter(synapse, raison);
            prises.push(*id);
        }
        let archives = a_archiver.preparer(w.db, &maintenant, self.methode)?;
        ecritures(w, |w| {
            for a in archives {
                archiver(w, a, self.methode)?;
            }
            Ok(())
        })?;
        w.rendre_durable()?;
        Ok(prises)
    }

    /// Step 1 for these edges, from what each holds now.
    fn affaiblir_un_lot(&self, w: &mut Ecriture<'_>, lot: &[EdgeId]) -> Result<()> {
        let maintenant = instant(self.now);
        let mut bouts = BoutsMorts::default();
        let mut poids = Vec::with_capacity(lot.len());
        for id in lot {
            let Some(synapse) = synapse_si_la(w.db, *id)? else {
                continue;
            };
            let j = self.juger(&synapse, bouts.touche(w.db, &synapse)?)?;
            if j.a_ecrire {
                poids.push((*id, j.nouveau));
            }
        }
        ecritures(w, |w| {
            for (id, nouveau) in poids {
                // `decayed_at` first: a cut then loses an interval of decay, never charges it twice.
                w.etape()?;
                w.poser_arete(id, "decayed_at", maintenant.clone());
                w.etape()?;
                w.poser_arete(id, "weight", Value::from(nouveau));
            }
            Ok(())
        })?;
        w.rendre_durable()
    }
}

/// Step 4 for these notes and decisions.
fn cicatriser_un_lot(w: &mut Ecriture<'_>, lot: &[Uuid], methode: &str) -> Result<()> {
    let mut notes = Vec::new();
    let mut decisions = Vec::new();
    for id in lot {
        let (note, decision) = {
            let etat = w.index()?;
            (etat.notes.noeud_de(*id), etat.decisions.noeud_de(*id))
        };
        for (noeud, cible) in [(note, &mut notes), (decision, &mut decisions)] {
            let Some(noeud) = noeud else { continue };
            let s = nombre_du_noeud(w.db, noeud, "scar_intensity")?.unwrap_or(0.0);
            if s > 0.0 {
                let n = s - CICATRISATION_PAR_PASSE;
                cible.push((*id, if n < 0.001 { 0.0 } else { n }));
            }
        }
    }
    let mut pub_notes = Vec::new();
    let mut pub_decisions = Vec::new();
    ecritures(w, |w| {
        for (id, n) in notes {
            let cicatrice = vec![("scar_intensity", Value::from(n))];
            pub_notes.extend(note::poser_proprietes_de_note(w, id, cicatrice)?);
        }
        for (id, n) in decisions {
            let cicatrice = vec![("scar_intensity", Value::from(n))];
            pub_decisions.extend(decision::poser_proprietes_de_decision(w, id, cicatrice)?);
        }
        Ok(())
    })
    .map_err(|e| e.context(methode.to_string()))?;
    w.rendre_durable()?;
    let mut etat = w.index_mut()?;
    for e in pub_notes {
        etat.notes.publier_entree(e);
    }
    for e in pub_decisions {
        etat.decisions.publier_entree(e);
    }
    Ok(())
}

/// One edge that the pass found: a project has a hundred thousand of them, so only what chooses.
struct Ligne {
    arete: EdgeId,
    a_ecrire: bool,
    candidate: Option<Box<Candidate>>,
}

/// An edge that may be archived.
struct Candidate {
    raison: &'static str,
    nouveau: f64,
    de: Uuid,
    vers: Uuid,
}

impl Ligne {
    /// The total order of the archives, named in the module doc: weakest first, then the ids. Without
    /// its sign a number is in the order of its bits.
    fn rang(&self) -> (i64, String, String, EdgeId) {
        let Some(c) = &self.candidate else {
            return (0, String::new(), String::new(), self.arete);
        };
        let bits = c.nouveau.to_bits() as i64;
        let ordre = bits ^ (((bits >> 63) as u64) >> 1) as i64;
        (ordre, c.de.to_string(), c.vers.to_string(), self.arete)
    }
}

/// What the pass found in one batch of nodes.
#[derive(Default)]
struct Lu {
    lignes: Vec<Ligne>,
    endormies: usize,
    protegees: usize,
    cicatrises: Vec<Uuid>,
}

impl Lu {
    fn lire(
        &mut self,
        db: &ObrainDB,
        porteur: &Porteur,
        passe: &Passe,
        bouts: &mut BoutsMorts,
    ) -> Result<()> {
        if nombre_du_noeud(db, porteur.noeud, "scar_intensity")?.is_some_and(|s| s > 0.0) {
            self.cicatrises.push(porteur.id);
        }
        if !porteur.dedans {
            return Ok(());
        }
        for a in aretes_de(db, porteur.noeud, Direction::Outgoing, SYNAPSE)? {
            let j = passe.juger(&a, bouts.touche(db, &a)?)?;
            self.endormies += usize::from(j.nouveau < passe.p.dormancy_threshold);
            self.protegees += usize::from(j.protegee);
            let candidate = match j.raison {
                None => None,
                Some(raison) => Some(Box::new(Candidate {
                    raison,
                    nouveau: j.nouveau,
                    de: porteur.id,
                    vers: id_du_noeud(db, a.vers)?,
                })),
            };
            self.lignes.push(Ligne {
                arete: a.id,
                a_ecrire: j.a_ecrire,
                candidate,
            });
        }
        Ok(())
    }
}

/// The synapse `id`, or nothing if it went since somebody found it.
fn synapse_si_la(db: &ObrainDB, id: EdgeId) -> Result<Option<Arete>> {
    match db.store().edge_type(id) {
        Some(t) if &*t == SYNAPSE => lire_arete(db, id).map(Some),
        _ => Ok(None),
    }
}

/// Which nodes are dead ends, each judged once.
#[derive(Default)]
struct BoutsMorts(HashMap<NodeId, bool>);

impl BoutsMorts {
    /// `inactive_note` of `neo4j/note.rs`: a `Note` with a KNOWN status outside
    /// [`LINK_KEEPING_NOTE_STATUSES`]. Unknown is not a reason to archive.
    fn mort(&mut self, db: &ObrainDB, noeud: NodeId) -> Result<bool> {
        if let Some(m) = self.0.get(&noeud) {
            return Ok(*m);
        }
        let mort = match propriete(db, noeud, "status")? {
            Some(v) if genre_de(db, noeud)? == Some(Genre::Note) => {
                let s = v.as_str().ok_or_else(|| {
                    anyhow!("nœud {noeud:?} : `status` n'est pas une chaîne ({v:?})")
                })?;
                !LINK_KEEPING_NOTE_STATUSES.contains(&s)
            }
            _ => false,
        };
        self.0.insert(noeud, mort);
        Ok(mort)
    }

    /// Whether `a` has a dead end.
    fn touche(&mut self, db: &ObrainDB, a: &Arete) -> Result<bool> {
        Ok(self.mort(db, a.de)? || self.mort(db, a.vers)?)
    }
}

/// The `FORGOTTEN` edges of the directions to archive, read once per source.
#[derive(Default)]
struct Anciennes(HashMap<NodeId, HashMap<NodeId, Vec<Arete>>>);

impl Anciennes {
    fn prendre(&mut self, db: &ObrainDB, de: NodeId, vers: NodeId) -> Result<Vec<Arete>> {
        let par_cible = match self.0.entry(de) {
            Entry::Occupied(lues) => lues.into_mut(),
            Entry::Vacant(a_lire) => {
                let mut par_cible: HashMap<NodeId, Vec<Arete>> = HashMap::new();
                for a in aretes_de(db, de, Direction::Outgoing, OUBLIE)? {
                    par_cible.entry(a.vers).or_default().push(a);
                }
                a_lire.insert(par_cible)
            }
        };
        Ok(par_cible.remove(&vers).unwrap_or_default())
    }
}

/// The synapses one call archives, by direction, in the order they were taken: a direction is
/// archived ONCE, whatever the number of its synapses (module doc).
#[derive(Default)]
struct AArchiver {
    rangs: HashMap<(NodeId, NodeId), usize>,
    directions: Vec<(Vec<Arete>, &'static str)>,
    /// How many synapses: what the call answers, and what its cap counts.
    synapses: usize,
}

impl AArchiver {
    fn ajouter(&mut self, synapse: Arete, raison: &'static str) {
        self.synapses += 1;
        match self.rangs.entry((synapse.de, synapse.vers)) {
            Entry::Occupied(rang) => self.directions[*rang.get()].0.push(synapse),
            Entry::Vacant(neuf) => {
                neuf.insert(self.directions.len());
                self.directions.push((vec![synapse], raison));
            }
        }
    }

    /// Everything the archives read, the archives the directions already have included, before the
    /// first engine write.
    fn preparer(self, db: &ObrainDB, maintenant: &Value, methode: &str) -> Result<Vec<Archivage>> {
        let mut anciennes = Anciennes::default();
        let mut v = Vec::with_capacity(self.directions.len());
        for (mut synapses, raison) in self.directions {
            // The strongest gives its properties; of two equal ones, the first taken.
            let mut plus_forte = 0;
            for i in 1..synapses.len() {
                if synapses[i].poids()? > synapses[plus_forte].poids()? {
                    plus_forte = i;
                }
            }
            let synapse = synapses.remove(plus_forte);
            let deja = anciennes.prendre(db, synapse.de, synapse.vers)?;
            v.push(preparer_archivage(
                synapse, synapses, deja, maintenant, raison, methode,
            )?);
        }
        Ok(v)
    }
}

/// The archive of one direction, ready to be written.
struct Archivage {
    de: NodeId,
    vers: NodeId,
    props: BTreeMap<String, Value>,
    /// What it replaces, in the order it goes: the archives the direction already had, then its
    /// synapses.
    remplacees: Vec<EdgeId>,
}

/// Prepare the archive of `synapse` as `ARCHIVE_SYNAPSE_TAIL` writes it: all its properties, plus
/// `forgotten_at` and `forgotten_reason`, merged with the archives its direction already has (the
/// highest weight, the highest reinforcement count, the first date) and with its parallel
/// synapses, if any (the same two).
fn preparer_archivage(
    synapse: Arete,
    paralleles: Vec<Arete>,
    anciennes: Vec<Arete>,
    maintenant: &Value,
    raison: &str,
    methode: &str,
) -> Result<Archivage> {
    let mut props: BTreeMap<String, Value> = synapse
        .p
        .iter()
        .filter(|(_, v)| !matches!(v, Value::Null))
        .map(|(c, v)| (c.clone(), v.clone()))
        .collect();
    let mut poids = synapse.poids()?;
    let mut compte = synapse.nombre("reinforcement_count")?.unwrap_or(0.0);
    let mut premiere = None;
    for a in anciennes.iter().chain(&paralleles) {
        // An edge with no weight, no counter or no date has nothing to add.
        if let Some(p) = a.nombre("weight")?.filter(|p| *p > poids) {
            poids = p;
            props.insert("weight".into(), Value::from(p));
        }
        if let Some(c) = a.nombre("reinforcement_count")?.filter(|c| *c > compte) {
            compte = c;
            props.insert("reinforcement_count".into(), Value::from(c as i64));
        }
        for cle in ["first_forgotten_at", "forgotten_at"] {
            let Some(v) = a.get(cle) else { continue };
            let date = super::date_valeur(v, cle)
                .map_err(|e| anyhow!("{methode} : archive {OUBLIE} {:?} : {e}", a.id))?;
            if let Some(d) = date {
                premiere = Some(premiere.map_or(d, |p: chrono::DateTime<Utc>| p.min(d)));
                break;
            }
        }
    }
    props.insert("forgotten_at".into(), maintenant.clone());
    props.insert("forgotten_reason".into(), Value::from(raison));
    props.insert(
        "first_forgotten_at".into(),
        premiere.map_or_else(|| maintenant.clone(), instant),
    );
    let synapses = std::iter::once(&synapse).chain(&paralleles);
    let remplacees = anciennes.iter().chain(synapses).map(|a| a.id).collect();
    Ok(Archivage {
        de: synapse.de,
        vers: synapse.vers,
        props,
        remplacees,
    })
}

/// The writes of one archive, in the order a cut survives: the merged archive whole, then the old
/// ones, then the synapses.
fn archiver(w: &mut Ecriture<'_>, a: Archivage, methode: &str) -> Result<()> {
    w.etape()?;
    w.creer_arete(a.de, a.vers, OUBLIE, a.props);
    for remplacee in a.remplacees {
        supprimer_arete(w, remplacee, methode)?;
    }
    Ok(())
}

/// Every note and decision this backend holds, in the order of the ids: refused when one was
/// quarantined at open, since the scan would miss its edges.
fn porteurs(etat: &Etat, methode: &str) -> Result<Vec<(Uuid, NodeId)>> {
    refus_si_quarantaine(etat, methode)?;
    let notes = etat.notes.toutes_avec_noeud().map(|(n, x)| (n.id, x));
    let decisions = etat.decisions.toutes_avec_noeud().map(|(d, x)| (d.id, x));
    let mut v: Vec<(Uuid, NodeId)> = notes.chain(decisions).collect();
    v.sort_unstable_by_key(|(id, _)| *id);
    Ok(v)
}

fn refus_si_quarantaine(etat: &Etat, methode: &str) -> Result<()> {
    refus_si_notes_en_quarantaine(etat, methode)?;
    let n = etat.decisions.en_quarantaine();
    if n > 0 {
        bail!(
            "{methode} : {n} nœud(s) Decision en quarantaine (illisibles à l'ouverture) : la \
             passe les manquerait"
        );
    }
    Ok(())
}

/// The scope of the stock: `$scope IS NULL OR a.project_id = $scope OR b.project_id = $scope`.
struct Portee {
    projet: Option<String>,
    vus: HashMap<NodeId, bool>,
}

impl Portee {
    fn new(projet: Option<Uuid>) -> Self {
        Self {
            projet: projet.map(|p| p.to_string()),
            vus: HashMap::new(),
        }
    }

    fn du_projet(&mut self, db: &ObrainDB, noeud: NodeId, projet: &str) -> Result<bool> {
        if let Some(d) = self.vus.get(&noeud) {
            return Ok(*d);
        }
        let dedans = projet_du_noeud(db, noeud)?.as_deref() == Some(projet);
        self.vus.insert(noeud, dedans);
        Ok(dedans)
    }

    fn contient(&mut self, db: &ObrainDB, a: &Arete) -> Result<bool> {
        let Some(projet) = self.projet.clone() else {
            return Ok(true);
        };
        Ok(self.du_projet(db, a.de, &projet)? || self.du_projet(db, a.vers, &projet)?)
    }
}

fn politique_finie(p: &DecayPolicy) -> Result<()> {
    for (nom, v) in [
        ("half_life_days", p.half_life_days),
        ("similarity_half_life_days", p.similarity_half_life_days),
    ] {
        if !(v.is_finite() && v > 0.0) {
            bail!("DecayPolicy : `{nom}` doit être un nombre strictement positif (reçu {v})");
        }
    }
    for (nom, v) in [
        ("dormancy_threshold", p.dormancy_threshold),
        ("forget_threshold", p.forget_threshold),
        ("protection_floor", p.protection_floor),
        ("max_archive_fraction", p.max_archive_fraction),
    ] {
        fini(v, nom)?;
    }
    Ok(())
}

impl ObrainGraphStore {
    /// `decay_synapses` (`portee: None`) and `decay_project_synapses` (`Some(projet)`).
    pub(super) async fn synapses_oublier(
        &self,
        politique: &DecayPolicy,
        portee: Option<Uuid>,
    ) -> Result<PassReport> {
        politique_finie(politique)?;
        let methode = match portee {
            Some(_) => "decay_project_synapses",
            None => "decay_synapses",
        };
        let passe = Passe {
            p: politique.clone(),
            now: Utc::now(),
            methode,
        };
        let mut rapport = PassReport::default();
        let Some(porteurs) = self.porteurs_de_la_passe(&passe, portee).await? else {
            // A dormant project is frozen: its knowledge does not decay.
            return Ok(rapport);
        };

        // ---- What the pass finds. The weights of step 1 are only counted here. ------------------
        let mut lignes: Vec<Ligne> = Vec::new();
        let mut cicatrises: Vec<Uuid> = Vec::new();
        for lot in porteurs.chunks(PORTEURS_PAR_LOT) {
            let (lot, passe) = (lot.to_vec(), passe.clone());
            let lu = self.un_lot(move |s| {
                s.lire_instantane(move |db, _| {
                    let mut bouts = BoutsMorts::default();
                    let mut vu = Lu::default();
                    for porteur in lot {
                        vu.lire(db, &porteur, &passe, &mut bouts)?;
                    }
                    Ok(vu)
                })
            });
            let vu = lu.await?;
            rapport.decayed += vu.lignes.len();
            rapport.dormant += vu.endormies;
            rapport.protected += vu.protegees;
            lignes.extend(vu.lignes);
            cicatrises.extend(vu.cicatrises);
        }

        // ---- 2 and 3. What is archived: one cap for the whole pass, the dead ends first. --------
        let cap = passe.p.archive_cap(rapport.decayed);
        let mut archivees: HashSet<EdgeId> = HashSet::new();
        for raison in [FORGOTTEN_ENDPOINT_INACTIVE, FORGOTTEN_BY_DECAY] {
            let mut candidates: Vec<&Ligne> = lignes
                .iter()
                .filter(|l| l.candidate.as_ref().is_some_and(|c| c.raison == raison))
                .collect();
            candidates.sort_by_cached_key(|l| l.rang());
            for lot in candidates.chunks(OUBLI_PAR_LOT) {
                let reste = cap.saturating_sub(archivees.len());
                if reste == 0 {
                    break;
                }
                let lot: Vec<EdgeId> = lot.iter().map(|l| l.arete).collect();
                let passe = passe.clone();
                let lot = self.un_lot(move |s| {
                    s.ecrire(
                        || (),
                        move |(), w: &mut Ecriture<'_>| {
                            passe.archiver_un_lot(w, &lot, raison, reste)
                        },
                    )
                });
                archivees.extend(lot.await?);
            }
            if raison == FORGOTTEN_ENDPOINT_INACTIVE {
                rapport.archived_inactive = archivees.len();
            }
        }
        rapport.archived = archivees.len();
        rapport.capped = rapport.archived >= cap && rapport.archived > 0;

        // ---- 1. The weights of the others. ------------------------------------------------------
        let restent: Vec<EdgeId> = lignes
            .iter()
            .filter(|l| l.a_ecrire && !archivees.contains(&l.arete))
            .map(|l| l.arete)
            .collect();
        drop(lignes);
        for lot in restent.chunks(OUBLI_PAR_LOT) {
            let (lot, passe) = (lot.to_vec(), passe.clone());
            let lot = self.un_lot(move |s| {
                s.ecrire(
                    || (),
                    move |(), w: &mut Ecriture<'_>| passe.affaiblir_un_lot(w, &lot),
                )
            });
            lot.await?;
        }

        // ---- 4. The scars heal, every note and decision. ----------------------------------------
        for lot in cicatrises.chunks(OUBLI_PAR_LOT) {
            let lot = lot.to_vec();
            let lot = self.un_lot(move |s| {
                s.ecrire(
                    || (),
                    move |(), w: &mut Ecriture<'_>| cicatriser_un_lot(w, &lot, methode),
                )
            });
            lot.await?;
        }
        Ok(rapport)
    }

    /// Whose synapses the pass reads, and whose scars. None when `portee` is a dormant project.
    async fn porteurs_de_la_passe(
        &self,
        passe: &Passe,
        portee: Option<Uuid>,
    ) -> Result<Option<Vec<Porteur>>> {
        let (now, methode) = (passe.now, passe.methode);
        self.lire_instantane(move |db, etat| {
            let endormis = projets_endormis(etat, now)?;
            if portee.is_some_and(|p| endormis.contains(&p)) {
                return Ok(None);
            }
            let endormis: HashSet<String> = endormis.iter().map(Uuid::to_string).collect();
            let portee = portee.map(|p| p.to_string());
            let porteurs = porteurs(etat, methode)?.into_iter();
            let porteur = |(id, noeud)| {
                let projet = projet_du_noeud(db, noeud)?;
                let dedans = match &portee {
                    Some(_) => projet == portee,
                    None => projet.is_none_or(|p| !endormis.contains(&p)),
                };
                Ok(Porteur { noeud, id, dedans })
            };
            porteurs.map(porteur).collect::<Result<_>>().map(Some)
        })
        .await
    }

    /// One batch of a long work, and then as long left to the others: they wait for a batch, never for
    /// the whole.
    pub(super) async fn un_lot<'a, R, F: std::future::Future<Output = Result<R>> + 'a>(
        &'a self,
        lot: impl FnOnce(&'a Self) -> F,
    ) -> Result<R> {
        let debut = Instant::now();
        let rendu = lot(self).await?;
        tokio::time::sleep(debut.elapsed().min(REPIT)).await;
        Ok(rendu)
    }

    /// `count_inactive_synapses`: the edges with a dead end, and of those the ones reinforced
    /// `protected_after` times. ONE snapshot: an archive deletes its edges in the engine before
    /// its fsync, and a count taken in between would answer "none left" for a write that may
    /// still fail.
    pub(super) async fn synapses_mortes_compter(
        &self,
        projet: Option<Uuid>,
    ) -> Result<(usize, usize)> {
        let prouvee = f64::from(DecayPolicy::default().protected_after);
        self.lire_instantane(move |db, etat| {
            let mut bouts = BoutsMorts::default();
            let mut portee = Portee::new(projet);
            let (mut total, mut prouvees) = (0, 0);
            for (_, noeud) in porteurs(etat, "count_inactive_synapses")? {
                for a in aretes_de(db, noeud, Direction::Outgoing, SYNAPSE)? {
                    if !(bouts.touche(db, &a)? && portee.contient(db, &a)?) {
                        continue;
                    }
                    total += 1;
                    if a.nombre("reinforcement_count")?.unwrap_or(0.0) >= prouvee {
                        prouvees += 1;
                    }
                }
            }
            Ok((total, prouvees))
        })
        .await
    }

    /// `archive_inactive_synapses`: archive that stock, one durable write per batch.
    pub(super) async fn synapses_mortes_archiver(&self, projet: Option<Uuid>) -> Result<usize> {
        let mut total = 0;
        let mut reprise = None;
        for _ in 0..INACTIVE_ARCHIVE_MAX_BATCHES {
            let (archivees, suite) = self
                .synapses_mortes_archiver_un_lot(projet, reprise, INACTIVE_ARCHIVE_BATCH)
                .await?;
            total += archivees;
            if suite.is_none() {
                break;
            }
            reprise = suite;
        }
        Ok(total)
    }

    /// Archive at most `lot` edges with a dead end, from the source `reprise` on (in the order of
    /// the ids). Answers how many moved, and the source to resume at when the batch is full.
    async fn synapses_mortes_archiver_un_lot(
        &self,
        projet: Option<Uuid>,
        reprise: Option<Uuid>,
        lot: usize,
    ) -> Result<(usize, Option<Uuid>)> {
        const METHODE: &str = "archive_inactive_synapses";
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let sources = porteurs(&*w.index()?, METHODE)?;
                let maintenant = instant(Utc::now());
                let mut bouts = BoutsMorts::default();
                let mut portee = Portee::new(projet);
                let mut a_archiver = AArchiver::default();
                let mut suite = None;
                'sources: for (id, noeud) in sources {
                    if reprise.is_some_and(|r| id < r) {
                        continue;
                    }
                    for a in aretes_de(w.db, noeud, Direction::Outgoing, SYNAPSE)? {
                        if !(bouts.touche(w.db, &a)? && portee.contient(w.db, &a)?) {
                            continue;
                        }
                        if a_archiver.synapses >= lot {
                            // This source has more: the next batch starts at it again.
                            suite = Some(id);
                            break 'sources;
                        }
                        a_archiver.ajouter(a, FORGOTTEN_ENDPOINT_INACTIVE);
                    }
                }
                let n = a_archiver.synapses;
                let a_archiver = a_archiver.preparer(w.db, &maintenant, METHODE)?;
                ecritures(w, |w| {
                    for a in a_archiver {
                        archiver(w, a, METHODE)?;
                    }
                    Ok(())
                })?;
                w.rendre_durable()?;
                Ok((n, suite))
            },
        )
        .await
    }
}

// ============================================================================
// The lifecycle sweep, and the notes the heuristic wrote
// ============================================================================

/// `(status, note_type, importance)` as the base holds them.
type Forme = (String, String, String);

/// The authors the heuristic detectors sign with.
const DETECTEURS: [&str; 2] = ["system/observation-detector", "system/rfc-detector"];

fn auto_observee(n: &crate::notes::Note) -> bool {
    DETECTEURS.contains(&n.created_by.as_str()) || n.tags.iter().any(|t| t == "auto-observed")
}

/// The history of a note as the base holds it: an absent `changes_json` is empty, a present one
/// that does not read is an error (never overwritten by an empty history).
fn historique_brut(db: &ObrainDB, noeud: NodeId, id: Uuid) -> Result<Vec<NoteChange>> {
    match propriete(db, noeud, "changes_json")? {
        None => Ok(Vec::new()),
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| anyhow!("note {id} : `changes_json` n'est pas une chaîne"))?;
            if s.trim().is_empty() {
                return Ok(Vec::new());
            }
            serde_json::from_str(s)
                .map_err(|e| anyhow!("note {id} : `changes_json` illisible : {e}"))
        }
    }
}

impl ObrainGraphStore {
    pub(super) async fn memoire_consolider(&self) -> Result<(usize, usize)> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let lifecycle = NoteLifecycleManager::new();
                let now = Utc::now();
                // (sweep energy, note, node, synapse count), the active notes only.
                let mut notes: Vec<(f64, crate::notes::Note, NodeId, i64)> = Vec::new();
                {
                    let etat = w.index()?;
                    refus_si_notes_en_quarantaine(&etat, "consolidate_memory")?;
                    for (n, noeud) in etat.notes.toutes_avec_noeud() {
                        if !statut_brut_actif(w.db, noeud)? {
                            continue;
                        }
                        let energie = nombre_du_noeud(w.db, noeud, "energy")?.unwrap_or(1.0);
                        let synapses = synapses_autour(w.db, noeud)?.len() as i64;
                        notes.push((energie, n.clone(), noeud, synapses));
                    }
                }
                // `ORDER BY coalesce(energy, 1.0) ASC, id ASC`.
                notes.sort_by(|a, b| {
                    a.0.total_cmp(&b.0)
                        .then_with(|| a.1.id.to_string().cmp(&b.1.id.to_string()))
                });

                enum Decision {
                    Archiver(String, serde_json::Value),
                    Promouvoir(String, serde_json::Value),
                }
                let mut a_faire: Vec<(Uuid, NodeId, Decision)> = Vec::new();
                for (_, note, noeud, synapses) in &notes {
                    // `reactivation_count` is the counter the activation path maintains.
                    let activations = note
                        .activation_count
                        .max(note.reactivation_count)
                        .max(*synapses);
                    if lifecycle.should_auto_archive(note, activations, now) {
                        let age = now.signed_duration_since(note.created_at).num_days();
                        let raison = if activations == 0 && age > 90 {
                            "dead_note_no_activations_90d"
                        } else {
                            "low_energy_60d"
                        };
                        a_faire.push((
                            note.id,
                            *noeud,
                            Decision::Archiver(
                                "archived".into(),
                                serde_json::json!({"reason": raison, "activation_count": activations, "energy": note.energy, "age_days": age}),
                            ),
                        ));
                        continue;
                    }
                    if lifecycle.should_archive_ephemeral(note, now) {
                        a_faire.push((
                            note.id,
                            *noeud,
                            Decision::Archiver(
                                "archived".into(),
                                serde_json::json!({"reason": "ephemeral_expired", "idle_hours": 48}),
                            ),
                        ));
                        continue;
                    }
                    if note.memory_horizon == MemoryHorizon::Consolidated {
                        continue;
                    }
                    if lifecycle.should_promote_to_consolidated(note, activations, now) {
                        a_faire.push((
                            note.id,
                            *noeud,
                            Decision::Promouvoir(
                                "consolidated".into(),
                                serde_json::json!({
                                    "from": "ephemeral",
                                    "to": "consolidated",
                                    "reason": format!("auto-promote: activations={}, age>14d, energy={:.2}", activations, note.energy)
                                }),
                            ),
                        ));
                        continue;
                    }
                    let promo = lifecycle.evaluate_promotion(note, activations as u64);
                    if let Some(h) = promo.new_horizon {
                        a_faire.push((
                            note.id,
                            *noeud,
                            Decision::Promouvoir(
                                h.to_string(),
                                serde_json::json!({
                                    "from": promo.current_horizon.to_string(),
                                    "to": h.to_string(),
                                    "reason": promo.reason
                                }),
                            ),
                        ));
                    }
                }
                // The histories, read and extended BEFORE the first write: an unreadable
                // one refuses the sweep with nothing written.
                let mut ecrits: Vec<(Uuid, String, &'static str, String)> = Vec::new();
                let (mut promus, mut archives) = (0usize, 0usize);
                for (id, noeud, d) in &a_faire {
                    let mut histoire = historique_brut(w.db, *noeud, *id)?;
                    let (valeur, cle, type_, details) = match d {
                        Decision::Archiver(v, det) => {
                            archives += 1;
                            (v, "status", ChangeType::StatusChanged, det)
                        }
                        Decision::Promouvoir(v, det) => {
                            promus += 1;
                            (v, "memory_horizon", ChangeType::Promoted, det)
                        }
                    };
                    histoire.push(NoteChange::with_details(
                        type_,
                        "consolidate_memory".to_string(),
                        details.clone(),
                    ));
                    ecrits.push((*id, valeur.clone(), cle, serde_json::to_string(&histoire)?));
                }
                let mut publiees = Vec::new();
                ecritures(w, |w| {
                    for (id, valeur, cle, histoire) in &ecrits {
                        // The history first, the effect last.
                        if let Some(e) = note::poser_proprietes_de_note(
                            w,
                            *id,
                            vec![
                                ("changes_json", Value::from(histoire.clone())),
                                (*cle, Value::from(valeur.clone())),
                            ],
                        )? {
                            publiees.push(e);
                        }
                    }
                    Ok(())
                })?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                for e in publiees {
                    etat.notes.publier_entree(e);
                }
                Ok((promus, archives))
            },
        )
        .await
    }

    pub(super) async fn memoire_observees_rapport(
        &self,
        projet: Option<Uuid>,
    ) -> Result<Vec<serde_json::Value>> {
        self.lire(|db, etat| {
            refus_si_notes_en_quarantaine(etat, "auto_observed_report")?;
            // (status, note_type, importance) → (notes, total size)
            let mut groupes: BTreeMap<Forme, (i64, i64)> = BTreeMap::new();
            for (n, noeud) in etat.notes.toutes_avec_noeud() {
                if projet.is_some() && n.project_id != projet {
                    continue;
                }
                if !auto_observee(n) {
                    continue;
                }
                let brut = |cle: &str| -> Result<String> {
                    match propriete(db, noeud, cle)? {
                        None => Ok(String::new()),
                        Some(v) => v
                            .as_str()
                            .map(str::to_string)
                            .ok_or_else(|| anyhow!("note {} : `{cle}` n'est pas une chaîne", n.id)),
                    }
                };
                let e = groupes
                    .entry((brut("status")?, brut("note_type")?, brut("importance")?))
                    .or_insert((0, 0));
                e.0 += 1;
                e.1 += n.content.chars().count() as i64;
            }
            let mut lignes: Vec<(Forme, (i64, i64))> = groupes.into_iter().collect();
            // `ORDER BY notes DESC, status, note_type, importance`: BTreeMap already gave the
            // three strings ascending; the sort is stable.
            lignes.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
            Ok(lignes
                .into_iter()
                .map(|((status, note_type, importance), (notes, total))| {
                    serde_json::json!({
                        "status": status,
                        "note_type": note_type,
                        "importance": importance,
                        "notes": notes,
                        // `toInteger(avg(size(content)))`: truncated.
                        "avg_size": if notes > 0 { total / notes } else { 0 },
                    })
                })
                .collect())
        })
    }

    pub(super) async fn memoire_observees_archiver(&self, projet: Option<Uuid>) -> Result<usize> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let mut ids: Vec<Uuid> = Vec::new();
                {
                    let etat = w.index()?;
                    refus_si_notes_en_quarantaine(&etat, "archive_unconfirmed_auto_observed")?;
                    for (n, noeud) in etat.notes.toutes_avec_noeud() {
                        if projet.is_some() && n.project_id != projet {
                            continue;
                        }
                        if statut_brut_actif(w.db, noeud)?
                            && n.human_confirmed_at.is_none()
                            && auto_observee(n)
                        {
                            ids.push(n.id);
                        }
                    }
                }
                ids.sort();
                let mut publiees = Vec::new();
                ecritures(w, |w| {
                    for id in &ids {
                        publiees.extend(note::poser_proprietes_de_note(
                            w,
                            *id,
                            vec![("status", Value::from("archived"))],
                        )?);
                    }
                    Ok(())
                })?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                for e in publiees {
                    etat.notes.publier_entree(e);
                }
                Ok(ids.len())
            },
        )
        .await
    }
}

// ============================================================================
// The census
// ============================================================================

/// `MATCH ()-[r]->() RETURN type(r), count(r)`: every edge by type, from the live nodes.
fn recensement_des_relations(db: &ObrainDB) -> BTreeMap<String, i64> {
    let store = db.store();
    let mut m: BTreeMap<String, i64> = BTreeMap::new();
    for noeud in store.node_ids() {
        for (_, id) in store.edges_from(noeud, Direction::Outgoing) {
            // One that goes meanwhile is not counted.
            if let Some(e) = db.get_edge(id) {
                *m.entry(e.edge_type.to_string()).or_insert(0) += 1;
            }
        }
    }
    m
}

impl ObrainGraphStore {
    /// The engine's own census when it can walk the edges as `MATCH ()-[r]->()` does; otherwise they are walked here.
    pub(super) fn relations_de_la_base(&self) -> Result<Vec<RelTypeCount>> {
        let types = self.lire(|db, _| match db.store().walked_edge_counts_by_type() {
            Some(comptes) => {
                let comptes = comptes.into_iter().map(|(relation, compte)| {
                    let compte = i64::try_from(compte);
                    let compte = compte.map_err(|_| anyhow!("compte de `{relation}` hors i64"))?;
                    Ok((relation, compte))
                });
                comptes.collect()
            }
            None => Ok(recensement_des_relations(db)),
        })?;
        let types = types.into_iter();
        let compte = |(rel_type, count)| RelTypeCount { rel_type, count };
        Ok(types.map(compte).collect())
    }
}

#[cfg(test)]
mod lots {
    use super::*;
    use crate::neo4j::traits::{AnalyticsStore, NoteStore};
    use crate::notes::{Note, NoteStatus, NoteType};

    /// The stock is archived batch by batch. A batch that fills in the middle of a source resumes
    /// AT that source, so none of its edges is skipped, and the last batch says there is no other.
    #[tokio::test]
    async fn a_batch_cut_inside_a_source_resumes_at_it() {
        for (lot, attendus) in [(2, vec![2; 5]), (3, vec![3, 3, 3, 1]), (10, vec![10])] {
            let store = ObrainGraphStore::open_temporary().unwrap();
            let mut ids = Vec::new();
            for _ in 0..6 {
                let n = Note::new(None, NoteType::Observation, "n".into(), "t".into());
                store.create_note(&n).await.unwrap();
                ids.push(n.id);
            }
            // One dead note linked to five live ones: five edges leave it, one leaves each other.
            let voisins: Vec<(Uuid, f64)> = ids[1..].iter().map(|id| (*id, 0.5)).collect();
            store.create_synapses(ids[0], &voisins).await.unwrap();
            let statut = Some(NoteStatus::Archived);
            let change = store.update_note(ids[0], None, None, statut, None, None);
            assert!(change.await.unwrap().is_some());

            let (mut lots, mut reprise) = (Vec::new(), None);
            loop {
                let lot = store.synapses_mortes_archiver_un_lot(None, reprise, lot);
                let (n, suite) = lot.await.unwrap();
                lots.push(n);
                if suite.is_none() {
                    break;
                }
                reprise = suite;
            }
            assert_eq!(lots, attendus, "lot de {lot}");
            assert_eq!(store.count_inactive_synapses(None).await.unwrap(), (0, 0));
        }
    }

    /// Parallel synapses that batches split: each batch merges what the ones before it archived,
    /// and the direction still ends with ONE archive, the highest weight and counter of all.
    #[tokio::test]
    async fn a_direction_split_between_batches_ends_in_one_archive() {
        for lot in 1..=4 {
            let store = ObrainGraphStore::open_temporary().unwrap();
            let mut noeuds = Vec::new();
            for statut in [NoteStatus::Archived, NoteStatus::Active] {
                let n = Note::new(None, NoteType::Observation, "n".into(), "t".into());
                store.create_note(&n).await.unwrap();
                let change = store.update_note(n.id, None, None, Some(statut), None, None);
                assert!(change.await.unwrap().is_some());
                noeuds.push(store.interne.etat.read().unwrap().notes.noeud_de(n.id));
            }
            let (de, vers) = (noeuds[0].unwrap(), noeuds[1].unwrap());
            for (poids, compte) in [(0.3, 1_i64), (0.7, 2), (0.5, 9)] {
                let props = [
                    ("weight", Value::from(poids)),
                    ("reinforcement_count", Value::from(compte)),
                ];
                let db = &store.interne.db;
                // hors-poser: a test base, with the parallel edges only a migration could leave
                db.create_edge_with_props(de, vers, SYNAPSE, props);
            }
            let (mut total, mut reprise) = (0, None);
            loop {
                let un_lot = store.synapses_mortes_archiver_un_lot(None, reprise, lot);
                let (n, suite) = un_lot.await.unwrap();
                total += n;
                reprise = suite;
                if reprise.is_none() {
                    break;
                }
            }
            assert_eq!(total, 3, "lot de {lot}");
            let archives = aretes_de(&store.interne.db, de, Direction::Outgoing, OUBLIE).unwrap();
            assert_eq!(archives.len(), 1, "lot de {lot}");
            assert_eq!(archives[0].poids().unwrap(), 0.7);
            let compte = archives[0].nombre("reinforcement_count").unwrap();
            assert_eq!(compte, Some(9.0), "lot de {lot}");
        }
    }
}
