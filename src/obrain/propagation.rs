//! Scoped propagation over `SYNAPSE`: an INTERNAL test oracle (`cfg(test)`, no route,
//! no public entry point).
//!
//! # Contract
//!
//! - **One snapshot.** The whole walk runs in one `lire_instantane`: under the writer
//!   lock, so no write of this base (PO is its one writer) can start or be half done
//!   while it reads.
//! - **An attested scope, resolved by the store.** A project it must hold, or a
//!   workspace it must hold, whose projects are its `BELONGS_TO_WORKSPACE` links.
//! - **Seeds are checked, not trusted.** Each must be a note this backend holds, in the
//!   scope, given once, with a finite score in `(0, 1]`. Their ORIGIN (a vector search, a
//!   mention) is the caller's and is not ported here.
//! - **Kind and scope before the weight.** For each outgoing edge of a node expanded:
//!   its type (`SYNAPSE`, read from the edge slot), then the neighbour's kind (labels),
//!   its id against the note index, then its project from the NATIVE edge
//!   `Project -[HAS_NOTE]-> Note`, cross-checked with `project_id`. Only then is the
//!   `weight` property read — and validated. An edge towards a foreign project, a note
//!   without a project, or a node that is not a note has its weight never read: it is
//!   counted by reason and left out.
//! - **No partial map.** A weight that is absent, not a number, not finite or outside
//!   `[0, 1]` on an edge of the scope, two parallel edges, two `HAS_NOTE` edges, a
//!   `HAS_NOTE` that disagrees with `project_id`, a quarantined note: the whole call
//!   refuses, by name.
//! - **A real bound.** Before a node is expanded its out-degree is read (O(1)); if the
//!   edges listed so far plus that degree exceed `max_edges_examined` the call refuses,
//!   naming the node — a hub is never walked half way. `max_results` cuts a COMPLETE
//!   result by rank and says how much it cut (`truncated`).
//! - **Direction.** The weight is the one of the OUTGOING edge of the node expanded:
//!   `A -> B` carries A's activation to B, `B -> A` the reverse, each its own weight.
//!
//! # The rule
//!
//! `crate::neurons::activation::apply_hop`, unchanged: bounded sum of
//! `parent × weight × energy × decay × (1 − 0.7 × scar)`, a node reached once (seeds are
//! never re-reached), `via` the strongest parent with ties to the lowest id, ranking by
//! `rank_cmp` (score descending, id ascending). Energies are decayed to `request.at`
//! (`Note::computed_energy_at`), not the wall clock.
//!
//! # Where it differs from the historical walk (`SpreadingActivationEngine`)
//!
//! | | historical (`activate_with_profile`) | here |
//! |---|---|---|
//! | direction | both: `get_cross_entity_synapses` / `get_synapses` answer every incident edge, a pair with two weights answers twice | the outgoing edge of the node expanded |
//! | scope | `project_id` compared only when both sides have one: a note WITHOUT project passes; no scope when the caller gives none | attested scope required; a note without project is excluded; project read from the native `HAS_NOTE` edge |
//! | decisions | reached, as a synthetic note of energy 1 | not reached: `excluded_not_note` |
//! | errors | a failed read skips the node (`Err(_) => continue`): a partial map is ranked | the whole call refuses |
//! | budget | none on the degree; `max_results` after the ranking | `max_edges_examined` refuses before a hub is listed |
//! | reads | one store call per node, between writes | one snapshot |
//! | energy | wall clock | `request.at` |
//!
//! # Status: frontier witness and comparative oracle, NOT the C05 target
//!
//! The target of C05 is the NATIVE `obrain_cognitive::activation::spread`, deterministic,
//! activated only at a qualified pin (after C02/C04). This module holds what does not
//! depend on the walk — the neighbour provider `FournisseurVoisins` and its guards — and
//! two consumers of it:
//! - `marcher`: the PO rule (`apply_hop`), the answer of `propagation_scopee`
//!   at this pin, kept as the oracle the native walk is compared to;
//! - `SourceNative` (tests, `obrain-cognitive` is a dev-dependency): the native
//!   `ActivationSource` over the SAME provider.
//!
//! No route calls this method: it stays closed while the origin of the seeds, C02/C04
//! and the corrected pin are open.
//!
//! At the pin `345d5ea7` (and at `459e`: `activation.rs` is identical) `spread` marks a
//! visit by bit `id + hop·max_hop`: two `(node, hop)` pairs can share a bit, so a walk
//! bounded in hops depends on the NodeId allocation order (witness
//! `obrain::synapse::c05_port::invariance_amont_du_parcours_a_l_ordre_des_ids`). The fix
//! is `obrain` `0d25614ecc623829c849264b9ffb395cd343583f` (tree `873ee11a`, parent
//! `345d5ea7`), local branch `fix/c05-spread-visited-proof`, not published.
//!
//! What the choice of direction must weigh (`comparatif_des_trois_lectures_sur_le_meme_graphe`):
//! the historical driver reads every incident edge (an entering-only synapse is
//! followed, a pair with two weights counts twice); this provider reads the outgoing
//! edge; the native `spread` accumulates without bound and feeds the seed back.

use std::collections::{HashMap, HashSet};

use anyhow::{bail, Result};
use obrain_common::types::{EdgeId, NodeId, PropertyKey};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::synapse::{genre_de, id_du_noeud, propriete, Genre, SYNAPSE};
use super::{Etat, ObrainGraphStore};
use crate::neo4j::models::{ActivatedNote, PropagationScope, ScopedActivation, ScopedPropagation};
use crate::neurons::activation::{
    apply_hop, rank_cmp, Neighbourhood, RankedCandidate, SpreadEdge, SpreadNode, SpreadRule,
};
use crate::notes::NoteStatus;

const M: &str = "propagation scopée (témoin interne, sans entrée publique)";
/// `Project -[HAS_NOTE]-> Note` (`note.rs`).
const A_NOTE: &str = "HAS_NOTE";

/// Where a node at the end of a `SYNAPSE` edge stands, read without its weight.
enum Voisin {
    Admis { id: Uuid, noeud: SpreadNode },
    Etranger,
    SansPortee,
    PasUneNote,
}

/// The project of a note, from its native `HAS_NOTE` edge.
enum Portee {
    Dans(Uuid),
    Etrangere,
    Aucune,
}

impl ObrainGraphStore {
    pub(super) async fn propagation_scopee(
        &self,
        requete: &ScopedPropagation,
    ) -> Result<ScopedActivation> {
        borner(requete)?;
        let r = requete.clone();
        #[cfg(test)]
        if let Some(tx) = self.interne.debut_lecture_scopee.lock().unwrap().take() {
            let _ = tx.send(());
        }
        self.lire_instantane(move |db, etat| marcher(db, etat, &r))
            .await
    }
}

/// The request's own bounds, before anything is read.
fn borner(r: &ScopedPropagation) -> Result<()> {
    let fini_dans = |v: f64, bas: f64, haut: f64| v.is_finite() && v >= bas && v <= haut;
    if !(r.decay_per_hop.is_finite() && r.decay_per_hop > 0.0 && r.decay_per_hop <= 1.0) {
        bail!("{M} : `decay_per_hop` {} hors de (0, 1]", r.decay_per_hop);
    }
    if !fini_dans(r.min_activation, 0.0, 1.0) || !fini_dans(r.min_energy, 0.0, 1.0) {
        bail!(
            "{M} : `min_activation` {} ou `min_energy` {} hors de [0, 1]",
            r.min_activation,
            r.min_energy
        );
    }
    if r.max_results == 0 || r.max_seeds == 0 {
        bail!("{M} : `max_results` et `max_seeds` doivent être au moins 1");
    }
    if r.seeds.is_empty() {
        bail!("{M} : aucune graine");
    }
    if r.seeds.len() > r.max_seeds {
        bail!(
            "{M} : {} graines pour un budget de {}",
            r.seeds.len(),
            r.max_seeds
        );
    }
    let mut vues = HashSet::new();
    for (id, s) in &r.seeds {
        if !(s.is_finite() && *s > 0.0 && *s <= 1.0) {
            bail!("{M} : la graine {id} porte le score {s}, hors de (0, 1]");
        }
        if !vues.insert(*id) {
            bail!("{M} : la graine {id} est donnée deux fois");
        }
    }
    Ok(())
}

/// The Project nodes of the scope, and their ids.
fn resoudre_portee(etat: &Etat, portee: &PropagationScope) -> Result<HashMap<NodeId, Uuid>> {
    let projets: Vec<Uuid> = match portee {
        PropagationScope::Project(p) => vec![*p],
        PropagationScope::Workspace(w) => match etat.espaces.projets_de_l_espace(*w) {
            Some(s) => s.into_iter().collect(),
            None => bail!("{M} : l'espace {w} n'est pas tenu par ce backend"),
        },
    };
    let mut v = HashMap::new();
    for p in projets {
        match etat.projets.noeud_de(p) {
            Some(n) => {
                v.insert(n, p);
            }
            None => bail!("{M} : le projet {p} de la portée n'est pas tenu par ce backend"),
        }
    }
    Ok(v)
}

/// The project of the note `n`, from its native `HAS_NOTE` edge, cross-checked with its
/// `project_id` when it is in the scope.
fn projet_natif(db: &ObrainDB, n: NodeId, portee: &HashMap<NodeId, Uuid>) -> Result<Portee> {
    let sources: Vec<NodeId> = db
        .store()
        .edges_from(n, Direction::Incoming)
        .into_iter()
        .filter(|(_, e)| db.store().edge_type(*e).is_some_and(|t| &*t == A_NOTE))
        .map(|(src, _)| src)
        .collect();
    let source = match sources.as_slice() {
        [] => return Ok(Portee::Aucune),
        [s] => *s,
        _ => bail!(
            "{M} : le nœud {n:?} porte {} arêtes {A_NOTE}",
            sources.len()
        ),
    };
    let Some(pid) = portee.get(&source) else {
        return Ok(Portee::Etrangere);
    };
    let attendu = pid.to_string();
    match propriete(db, n, "project_id")? {
        Some(v) if v.as_str() == Some(attendu.as_str()) => Ok(Portee::Dans(*pid)),
        autre => bail!(
            "{M} : le nœud {n:?} est relié par {A_NOTE} au projet {pid} mais porte \
             `project_id` {autre:?}"
        ),
    }
}

/// Kind, id and scope of the node `v`, without reading any edge weight.
fn evaluer(
    db: &ObrainDB,
    etat: &Etat,
    v: NodeId,
    portee: &HashMap<NodeId, Uuid>,
    at: chrono::DateTime<chrono::Utc>,
) -> Result<Voisin> {
    if genre_de(db, v)? != Some(Genre::Note) {
        return Ok(Voisin::PasUneNote);
    }
    let id = id_du_noeud(db, v)?;
    if etat.notes.reservee(id) {
        bail!("{M} : la note {id} est en quarantaine (illisible ou en double à l'ouverture)");
    }
    let Some((note, noeud)) = etat.notes.note_et_noeud(id) else {
        bail!("{M} : le nœud Note {v:?} (id {id}) n'est pas dans l'index des notes");
    };
    if noeud != v {
        bail!("{M} : la note {id} est indexée au nœud {noeud:?}, pas {v:?}");
    }
    match projet_natif(db, v, portee)? {
        Portee::Etrangere => Ok(Voisin::Etranger),
        Portee::Aucune => Ok(Voisin::SansPortee),
        Portee::Dans(pid) => {
            if note.project_id != Some(pid) {
                bail!(
                    "{M} : l'index place la note {id} dans {:?}, l'arête {A_NOTE} dans {pid}",
                    note.project_id
                );
            }
            Ok(Voisin::Admis {
                id,
                noeud: SpreadNode {
                    energy: note.computed_energy_at(at),
                    scar_intensity: note.scar_intensity,
                    reachable: matches!(note.status, NoteStatus::Active | NoteStatus::NeedsReview),
                    project_id: Some(pid),
                },
            })
        }
    }
}

/// The `weight` of a `SYNAPSE` edge, validated: the only property of an edge this walk
/// reads, and only for an edge both of whose ends are in the scope.
fn poids(db: &ObrainDB, e: EdgeId, de: Uuid, vers: Uuid) -> Result<f64> {
    let Some(v) = db
        .store()
        .get_edge_property(e, &PropertyKey::from("weight"))
    else {
        bail!("{M} : l'arête {SYNAPSE} {de} → {vers} n'a pas de `weight`");
    };
    let Some(w) = v.as_float64().or_else(|| v.as_int64().map(|i| i as f64)) else {
        bail!("{M} : l'arête {SYNAPSE} {de} → {vers} : `weight` n'est pas un nombre ({v:?})");
    };
    if !(w.is_finite() && (0.0..=1.0).contains(&w)) {
        bail!("{M} : l'arête {SYNAPSE} {de} → {vers} : `weight` {w} hors de [0, 1]");
    }
    Ok(w)
}

/// Where the provider's reads stand: what a walk reports, whatever the walk.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct Comptes {
    pub(super) edges_examined: usize,
    pub(super) excluded_foreign: usize,
    pub(super) excluded_unscoped: usize,
    pub(super) excluded_not_note: usize,
}

/// One admitted neighbour: in the scope, a held note, its weight validated.
#[derive(Debug, Clone, Copy)]
pub(super) struct VoisinAdmis {
    pub(super) noeud: NodeId,
    pub(super) id: Uuid,
    pub(super) poids: f64,
    pub(super) etat: SpreadNode,
}

/// THE neighbour provider, independent of the walk that consumes it. Every guard of the
/// contract lives here, so the PO rule (`marcher`) and the native `spread` (through an
/// `ActivationSource`, see `SourceNative` in the tests) read the SAME admitted
/// neighbourhood:
/// - the budget, by out-degree BEFORE a node is listed, then by the listing;
/// - the edge type, read from the edge slot; parallel edges refuse;
/// - the neighbour's kind, id and native scope BEFORE its weight;
/// - the weight, read and validated for admitted neighbours only.
///
/// Direction is a choice of this provider, not of the walk: OUTGOING edges of the node
/// expanded. Any error is the whole call's: a consumer must not keep a partial map.
pub(super) struct FournisseurVoisins<'a> {
    db: &'a ObrainDB,
    etat: &'a Etat,
    portee: HashMap<NodeId, Uuid>,
    at: chrono::DateTime<chrono::Utc>,
    budget: usize,
    evalues: HashMap<NodeId, Evaluation>,
    pub(super) comptes: Comptes,
}

#[derive(Clone, Copy)]
enum Evaluation {
    Admis(Uuid, SpreadNode),
    Etranger,
    SansPortee,
    PasUneNote,
}

impl<'a> FournisseurVoisins<'a> {
    pub(super) fn nouveau(db: &'a ObrainDB, etat: &'a Etat, r: &ScopedPropagation) -> Result<Self> {
        Ok(Self {
            db,
            etat,
            portee: resoudre_portee(etat, &r.scope)?,
            at: r.at,
            budget: r.max_edges_examined,
            evalues: HashMap::new(),
            comptes: Comptes::default(),
        })
    }

    fn evaluation(&mut self, v: NodeId) -> Result<Evaluation> {
        if let Some(e) = self.evalues.get(&v) {
            return Ok(*e);
        }
        let e = match evaluer(self.db, self.etat, v, &self.portee, self.at)? {
            Voisin::Admis { id, noeud } => Evaluation::Admis(id, noeud),
            Voisin::Etranger => Evaluation::Etranger,
            Voisin::SansPortee => Evaluation::SansPortee,
            Voisin::PasUneNote => Evaluation::PasUneNote,
        };
        self.evalues.insert(v, e);
        Ok(e)
    }

    /// A seed: a held note, in the scope. Returns its node and its rule state.
    pub(super) fn graine(&mut self, id: Uuid) -> Result<(NodeId, SpreadNode)> {
        if self.etat.notes.reservee(id) {
            bail!("{M} : la graine {id} est en quarantaine");
        }
        let Some((_, n)) = self.etat.notes.note_et_noeud(id) else {
            bail!("{M} : la graine {id} n'est pas une note de ce backend");
        };
        match self.evaluation(n)? {
            Evaluation::Admis(_, etat) => Ok((n, etat)),
            Evaluation::Etranger => {
                bail!("{M} : la graine {id} appartient à un projet hors portée")
            }
            Evaluation::SansPortee => bail!("{M} : la graine {id} n'a pas de projet tenu"),
            Evaluation::PasUneNote => bail!("{M} : la graine {id} n'est pas une note"),
        }
    }

    /// The admitted outgoing neighbours of `n` (`id` names it in the errors).
    pub(super) fn voisins(&mut self, n: NodeId, id: Uuid) -> Result<Vec<VoisinAdmis>> {
        let degre = self.db.store().out_degree(n);
        if self.comptes.edges_examined + degre > self.budget {
            bail!(
                "{M} : budget de {} arêtes dépassé en développant la note {id} (degré sortant \
                 {degre}, {} déjà lues) : refus plutôt qu'une carte partielle",
                self.budget,
                self.comptes.edges_examined
            );
        }
        let aretes = self.db.store().edges_from(n, Direction::Outgoing);
        if self.comptes.edges_examined + aretes.len() > self.budget {
            bail!(
                "{M} : budget de {} arêtes dépassé en développant la note {id} ({} listées, \
                 degré annoncé {degre})",
                self.budget,
                aretes.len()
            );
        }
        self.comptes.edges_examined += aretes.len();
        let mut vus: HashSet<NodeId> = HashSet::new();
        let mut admis = Vec::new();
        for (v, e) in aretes {
            if self.db.store().edge_type(e).is_none_or(|t| &*t != SYNAPSE) || v == n {
                continue;
            }
            if !vus.insert(v) {
                bail!("{M} : deux arêtes {SYNAPSE} parallèles de la note {id} vers {v:?}");
            }
            match self.evaluation(v)? {
                Evaluation::PasUneNote => self.comptes.excluded_not_note += 1,
                Evaluation::Etranger => self.comptes.excluded_foreign += 1,
                Evaluation::SansPortee => self.comptes.excluded_unscoped += 1,
                Evaluation::Admis(vid, etat) => admis.push(VoisinAdmis {
                    noeud: v,
                    id: vid,
                    poids: poids(self.db, e, id, vid)?,
                    etat,
                }),
            }
        }
        admis.sort_by_key(|x| x.id);
        Ok(admis)
    }
}

/// The PO rule (`apply_hop`) over the provider: the walk of
/// `propagation_scopee` at this pin.
fn marcher(db: &ObrainDB, etat: &Etat, r: &ScopedPropagation) -> Result<ScopedActivation> {
    let mut f = FournisseurVoisins::nouveau(db, etat, r)?;
    let mut noeud_de: HashMap<Uuid, NodeId> = HashMap::new();
    for (id, _) in &r.seeds {
        let (n, _) = f.graine(*id)?;
        noeud_de.insert(*id, n);
    }
    let regle = SpreadRule {
        max_hops: r.max_hops,
        min_activation: r.min_activation,
        decay_per_hop: r.decay_per_hop,
        min_energy: r.min_energy,
    };
    let mut visites: HashSet<Uuid> = r.seeds.iter().map(|(id, _)| *id).collect();
    let mut atteints: Vec<ActivatedNote> = r
        .seeds
        .iter()
        .map(|(id, s)| ActivatedNote {
            note_id: *id,
            score: *s,
            via: None,
            hops: 0,
        })
        .collect();
    let mut frontiere: Vec<(Uuid, f64)> = r.seeds.clone();

    for saut in 0..r.max_hops {
        if frontiere.is_empty() {
            break;
        }
        frontiere.sort_by(|a, b| a.0.cmp(&b.0));
        let mut voisinage = Neighbourhood::default();
        for (id, _) in &frontiere {
            for v in f.voisins(noeud_de[id], *id)? {
                voisinage.edges.entry(*id).or_default().push(SpreadEdge {
                    neighbour: v.id,
                    weight: v.poids,
                    is_decision: false,
                });
                voisinage.nodes.entry(v.id).or_insert(v.etat);
                noeud_de.insert(v.id, v.noeud);
            }
        }
        let touches = apply_hop(
            &frontiere,
            &voisinage,
            &visites,
            &regle,
            None,
            1.0,
            saut + 1,
        );
        frontiere = touches.iter().map(|h| (h.node, h.score)).collect();
        for h in touches {
            visites.insert(h.node);
            atteints.push(ActivatedNote {
                note_id: h.node,
                score: h.score,
                via: Some(h.via),
                hops: h.hops,
            });
        }
    }

    atteints.sort_by(|a, b| {
        rank_cmp(
            &RankedCandidate {
                id: a.note_id,
                score: a.score,
            },
            &RankedCandidate {
                id: b.note_id,
                score: b.score,
            },
        )
    });
    let mut out = ScopedActivation {
        truncated: atteints.len().saturating_sub(r.max_results),
        edges_examined: f.comptes.edges_examined,
        excluded_foreign: f.comptes.excluded_foreign,
        excluded_unscoped: f.comptes.excluded_unscoped,
        excluded_not_note: f.comptes.excluded_not_note,
        ..Default::default()
    };
    atteints.truncate(r.max_results);
    out.activated = atteints;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use chrono::{DateTime, Duration, Utc};
    use obrain_common::types::Value;

    use super::*;
    use crate::neo4j::models::{ProjectNode, ProjectProfile, WorkspaceNode};
    use crate::neo4j::traits::{AnalyticsStore, NoteStore, ProjectStore, WorkspaceStore};
    use crate::notes::{Note, NoteType};
    use crate::obrain::synapse::entre;
    use crate::obrain::{Creation, Durabilite, Ecriture};

    fn projet(nom: &str) -> ProjectNode {
        let id = Uuid::new_v4();
        ProjectNode {
            id,
            name: nom.into(),
            slug: format!("c05-{nom}-{id}"),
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

    fn note(p: Option<Uuid>, id: Uuid) -> Note {
        let mut n = Note::new(p, NoteType::Observation, format!("c05 {id}"), "c05".into());
        n.id = id;
        n
    }

    fn uuid(n: u128) -> Uuid {
        Uuid::from_u128(0xc05c_05c0_0000_4000_8000_0000_0000_0000 | n)
    }

    /// A request in `scope` from `seeds`, `at` BEFORE every note exists (energy exactly 1).
    fn requete(
        scope: PropagationScope,
        seeds: Vec<(Uuid, f64)>,
        at: DateTime<Utc>,
    ) -> ScopedPropagation {
        ScopedPropagation {
            scope,
            seeds,
            at,
            max_hops: 2,
            decay_per_hop: 0.6,
            min_activation: 0.01,
            min_energy: 0.0,
            max_seeds: 8,
            max_edges_examined: 1_000,
            max_results: 100,
        }
    }

    /// What `apply_hop` computes for one edge (energy 1, scar 0, profile 1).
    fn contribution(parent: f64, w: f64) -> f64 {
        parent * w * 1.0 * 0.6 * 1.0 * 1.0
    }

    fn score(a: &ScopedActivation, id: Uuid) -> Option<(f64, Option<Uuid>, usize)> {
        a.activated
            .iter()
            .find(|x| x.note_id == id)
            .map(|x| (x.score, x.via, x.hops))
    }

    async fn poser_poids(store: &ObrainGraphStore, de: Uuid, vers: Uuid, v: Value) {
        let noeud = |id| {
            store
                .lire(move |_, etat| Ok(etat.notes.noeud_de(id).expect("note indexée")))
                .unwrap()
        };
        let (a, b) = (noeud(de), noeud(vers));
        let e = store
            .lire(|db, _| Ok(entre(db, a, b, SYNAPSE)?[0].id))
            .unwrap();
        store
            .ecrire(
                || (),
                move |(), w: &mut Ecriture<'_>| {
                    w.poser_arete(e, "weight", v);
                    Ok(())
                },
            )
            .await
            .unwrap();
    }

    struct Monde {
        store: ObrainGraphStore,
        alpha: Uuid,
        beta: Uuid,
        espace: Uuid,
        g: Uuid,
        f1: Uuid,
        f2: Uuid,
        b1: Uuid,
        gl: Uuid,
        at: DateTime<Utc>,
    }

    /// alpha {g, f1, f2}, beta {b1}, a note without project gl, an espace holding both
    /// projects. Synapses (both directions, by the adapter): g–f1 0.9, g–f2 0.8,
    /// f1–b1 0.95 (the foreign bridge), f1–gl 0.7.
    async fn monde() -> Monde {
        let at = Utc::now() - Duration::days(1);
        let store = ObrainGraphStore::open_temporary().unwrap();
        let (pa, pb) = (projet("alpha"), projet("beta"));
        store.create_project(&pa).await.unwrap();
        store.create_project(&pb).await.unwrap();
        let espace = WorkspaceNode {
            id: Uuid::new_v4(),
            name: "c05".into(),
            slug: format!("c05-{}", Uuid::new_v4()),
            description: None,
            created_at: Utc::now(),
            updated_at: None,
            metadata: serde_json::Value::Null,
        };
        store.create_workspace(&espace).await.unwrap();
        store
            .add_project_to_workspace(espace.id, pa.id)
            .await
            .unwrap();
        store
            .add_project_to_workspace(espace.id, pb.id)
            .await
            .unwrap();
        let (g, f1, f2, b1, gl) = (uuid(1), uuid(2), uuid(3), uuid(0xb1), uuid(0x91));
        for n in [
            note(Some(pa.id), g),
            note(Some(pa.id), f1),
            note(Some(pa.id), f2),
            note(Some(pb.id), b1),
            note(None, gl),
        ] {
            store.create_note(&n).await.unwrap();
        }
        store
            .create_synapses(g, &[(f1, 0.9), (f2, 0.8)])
            .await
            .unwrap();
        store
            .create_synapses(f1, &[(b1, 0.95), (gl, 0.7)])
            .await
            .unwrap();
        Monde {
            store,
            alpha: pa.id,
            beta: pb.id,
            espace: espace.id,
            g,
            f1,
            f2,
            b1,
            gl,
            at,
        }
    }

    #[tokio::test]
    async fn deux_projets_le_pont_etranger_et_la_note_sans_projet_sont_exclus_avant_le_poids() {
        let m = monde().await;
        let a = m
            .store
            .propagation_scopee(&requete(
                PropagationScope::Project(m.alpha),
                vec![(m.g, 1.0)],
                m.at,
            ))
            .await
            .unwrap();
        let ids: HashSet<Uuid> = a.activated.iter().map(|x| x.note_id).collect();
        assert_eq!(ids, HashSet::from([m.g, m.f1, m.f2]));
        assert_eq!(score(&a, m.g), Some((1.0, None, 0)));
        assert_eq!(
            score(&a, m.f1),
            Some((contribution(1.0, 0.9), Some(m.g), 1))
        );
        assert_eq!(
            score(&a, m.f2),
            Some((contribution(1.0, 0.8), Some(m.g), 1))
        );
        assert_eq!(
            (a.excluded_foreign, a.excluded_unscoped, a.excluded_not_note),
            (1, 1, 0)
        );
        assert_eq!(a.truncated, 0);
        // The bridge's weight is never read: unreadable, the answer does not move.
        poser_poids(&m.store, m.f1, m.b1, Value::from("illisible")).await;
        poser_poids(&m.store, m.f1, m.gl, Value::from(f64::NAN)).await;
        let b = m
            .store
            .propagation_scopee(&requete(
                PropagationScope::Project(m.alpha),
                vec![(m.g, 1.0)],
                m.at,
            ))
            .await
            .unwrap();
        assert_eq!(b, a);
    }

    #[tokio::test]
    async fn la_portee_d_espace_admet_le_projet_lie_et_le_pont_devient_un_chemin() {
        let m = monde().await;
        let a = m
            .store
            .propagation_scopee(&requete(
                PropagationScope::Workspace(m.espace),
                vec![(m.g, 1.0)],
                m.at,
            ))
            .await
            .unwrap();
        let f1 = contribution(1.0, 0.9);
        assert_eq!(
            score(&a, m.b1),
            Some((contribution(f1, 0.95), Some(m.f1), 2))
        );
        assert_eq!((a.excluded_foreign, a.excluded_unscoped), (0, 1));
        assert!(
            score(&a, m.gl).is_none(),
            "une note sans projet n'est jamais atteinte"
        );
        // Seeded from beta, alpha's notes are reached through the same bridge.
        let b = m
            .store
            .propagation_scopee(&requete(
                PropagationScope::Workspace(m.espace),
                vec![(m.b1, 1.0)],
                m.at,
            ))
            .await
            .unwrap();
        assert_eq!(
            score(&b, m.f1),
            Some((contribution(1.0, 0.95), Some(m.b1), 1))
        );
        let _ = m.beta;
    }

    #[tokio::test]
    async fn un_poids_invalide_dans_la_portee_refuse_toute_la_carte() {
        for invalide in [
            Value::from("illisible"),
            Value::from(1.5),
            Value::from(f64::NAN),
        ] {
            let m = monde().await;
            poser_poids(&m.store, m.g, m.f2, invalide.clone()).await;
            let err = m
                .store
                .propagation_scopee(&requete(
                    PropagationScope::Project(m.alpha),
                    vec![(m.g, 1.0)],
                    m.at,
                ))
                .await
                .expect_err("carte partielle acceptée");
            let texte = format!("{err:#}");
            assert!(
                texte.contains("weight") && texte.contains(&m.f2.to_string()),
                "{texte}"
            );
        }
    }

    #[tokio::test]
    async fn chaque_sens_porte_son_poids() {
        let m = monde().await;
        poser_poids(&m.store, m.f1, m.g, Value::from(0.2)).await;
        let scope = PropagationScope::Project(m.alpha);
        let de_g = m
            .store
            .propagation_scopee(&requete(scope.clone(), vec![(m.g, 1.0)], m.at))
            .await
            .unwrap();
        assert_eq!(
            score(&de_g, m.f1).map(|s| s.0),
            Some(contribution(1.0, 0.9))
        );
        let de_f1 = m
            .store
            .propagation_scopee(&requete(scope, vec![(m.f1, 1.0)], m.at))
            .await
            .unwrap();
        assert_eq!(
            score(&de_f1, m.g),
            Some((contribution(1.0, 0.2), Some(m.f1), 1))
        );
    }

    #[tokio::test]
    async fn une_graine_hors_portee_inconnue_ou_mal_formee_est_refusee() {
        let m = monde().await;
        let alpha = PropagationScope::Project(m.alpha);
        let cas: Vec<(ScopedPropagation, &str)> = vec![
            (
                requete(alpha.clone(), vec![(m.b1, 1.0)], m.at),
                "hors portée",
            ),
            (
                requete(alpha.clone(), vec![(m.gl, 1.0)], m.at),
                "pas de projet",
            ),
            (
                requete(alpha.clone(), vec![(uuid(0xdead), 1.0)], m.at),
                "pas une note",
            ),
            (
                requete(alpha.clone(), vec![(m.g, 1.0), (m.g, 0.5)], m.at),
                "deux fois",
            ),
            (
                requete(alpha.clone(), vec![(m.g, 0.0)], m.at),
                "hors de (0, 1]",
            ),
            (
                requete(alpha.clone(), vec![(m.g, f64::NAN)], m.at),
                "hors de (0, 1]",
            ),
            (requete(alpha.clone(), vec![], m.at), "aucune graine"),
            (
                requete(
                    PropagationScope::Project(Uuid::new_v4()),
                    vec![(m.g, 1.0)],
                    m.at,
                ),
                "projet",
            ),
            (
                requete(
                    PropagationScope::Workspace(Uuid::new_v4()),
                    vec![(m.g, 1.0)],
                    m.at,
                ),
                "espace",
            ),
        ];
        for (r, attendu) in cas {
            let err = m.store.propagation_scopee(&r).await.expect_err(attendu);
            let texte = format!("{err:#}");
            assert!(texte.contains(attendu), "{attendu} : {texte}");
        }
    }

    /// A hub of 30 notes: the budget refuses BEFORE the hub is listed, and names it;
    /// exactly enough passes; `max_results` cuts a complete result by rank.
    #[tokio::test]
    async fn le_budget_refuse_avant_un_hub_et_le_rang_borne_le_resultat() {
        let at = Utc::now() - Duration::days(1);
        let store = ObrainGraphStore::open_temporary().unwrap();
        let p = projet("hub");
        store.create_project(&p).await.unwrap();
        let hub = uuid(0x100);
        store.create_note(&note(Some(p.id), hub)).await.unwrap();
        let feuilles: Vec<Uuid> = (0..30).map(|k| uuid(0x200 + k)).collect();
        for f in &feuilles {
            store.create_note(&note(Some(p.id), *f)).await.unwrap();
        }
        let liens: Vec<(Uuid, f64)> = feuilles.iter().map(|f| (*f, 0.5)).collect();
        store.create_synapses(hub, &liens).await.unwrap();
        let scope = PropagationScope::Project(p.id);
        let avec = |hops: usize, budget: usize, max_results: usize| {
            let mut r = requete(scope.clone(), vec![(hub, 1.0)], at);
            r.max_hops = hops;
            r.max_edges_examined = budget;
            r.max_results = max_results;
            r
        };
        let err = store
            .propagation_scopee(&avec(1, 29, 100))
            .await
            .unwrap_err();
        let texte = format!("{err:#}");
        assert!(
            texte.contains("budget de 29") && texte.contains(&hub.to_string()),
            "{texte}"
        );
        let juste = store.propagation_scopee(&avec(1, 30, 100)).await.unwrap();
        assert_eq!((juste.activated.len(), juste.edges_examined), (31, 30));
        // Hop 2 expands the 30 leaves (one edge each, back to the visited hub).
        assert!(store.propagation_scopee(&avec(2, 59, 100)).await.is_err());
        let deux = store.propagation_scopee(&avec(2, 60, 100)).await.unwrap();
        assert_eq!((deux.activated.len(), deux.edges_examined), (31, 60));
        // The cut: the seed, then the four smallest ids among equal scores.
        let coupe = store.propagation_scopee(&avec(1, 30, 5)).await.unwrap();
        assert_eq!(coupe.truncated, 26);
        let ids: Vec<Uuid> = coupe.activated.iter().map(|x| x.note_id).collect();
        let mut attendu = vec![hub];
        attendu.extend(feuilles.iter().take(4));
        assert_eq!(ids, attendu);
    }

    /// The same fixed-UUID world built in two allocation orders, then reopened: the same
    /// answer to the bit, including a node reached by two convergent paths.
    #[tokio::test]
    async fn meme_reponse_apres_reouverture_et_dans_deux_ordres_d_allocation() {
        let at = Utc::now() - Duration::days(1);
        let p = projet("ordre");
        let (g, f1, f2, t) = (uuid(0x10), uuid(0x11), uuid(0x12), uuid(0x13));
        async fn ouvrir(chemin: &Path) -> ObrainGraphStore {
            let c = chemin.to_path_buf();
            tokio::task::spawn_blocking(move || ObrainGraphStore::open(c, Creation::Permise))
                .await
                .unwrap()
                .unwrap()
        }
        let construire = |ordre: Vec<Uuid>, chemin: std::path::PathBuf| {
            let p = p.clone();
            async move {
                let store = ouvrir(&chemin).await;
                store.create_project(&p).await.unwrap();
                for id in ordre {
                    store.create_note(&note(Some(p.id), id)).await.unwrap();
                }
                store
                    .create_synapses(g, &[(f1, 0.9), (f2, 0.8)])
                    .await
                    .unwrap();
                store.create_synapses(f1, &[(t, 0.7)]).await.unwrap();
                store.create_synapses(f2, &[(t, 0.6)]).await.unwrap();
                store
            }
        };
        let (da, db_) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let a = construire(vec![g, f1, f2, t], da.path().join("base")).await;
        let b = construire(vec![t, f2, f1, g], db_.path().join("base")).await;
        let noeud = |s: &ObrainGraphStore, id: Uuid| {
            s.lire(move |_, e| Ok(e.notes.noeud_de(id).unwrap()))
                .unwrap()
        };
        assert_ne!(
            noeud(&a, g),
            noeud(&b, g),
            "deux allocations identiques ne prouveraient rien"
        );
        let r = requete(PropagationScope::Project(p.id), vec![(g, 1.0)], at);
        let ra = a.propagation_scopee(&r).await.unwrap();
        let rb = b.propagation_scopee(&r).await.unwrap();
        assert_eq!(ra, rb);
        let (c1, c2) = (contribution(1.0, 0.9), contribution(1.0, 0.8));
        let convergent = (contribution(c1, 0.7) + contribution(c2, 0.6)).min(1.0);
        assert_eq!(score(&ra, t), Some((convergent, Some(f1), 2)));
        a.close().await.unwrap();
        let rouverte = ouvrir(&da.path().join("base")).await;
        assert_eq!(rouverte.propagation_scopee(&r).await.unwrap(), ra);
        rouverte.close().await.unwrap();
        b.close().await.unwrap();
    }
    // ---- the native walk over the SAME provider ---------------------------

    use obrain_cognitive::activation::{spread, ActivationSource, SpreadConfig};
    use std::sync::Mutex;

    struct EtatNatif<'a> {
        f: FournisseurVoisins<'a>,
        uuid_de: HashMap<NodeId, Uuid>,
        erreur: Option<anyhow::Error>,
        appels_apres_erreur: usize,
    }

    /// The adapter production takes once a pin carries the order fix: the native
    /// `spread` reads the provider's admitted neighbourhood, nothing else. The first
    /// error stops every later read and refuses the map (`rappel_natif`).
    struct SourceNative<'a>(Mutex<EtatNatif<'a>>);

    impl ActivationSource for SourceNative<'_> {
        fn neighbors(&self, n: NodeId) -> Vec<(NodeId, f64)> {
            let mut e = self.0.lock().unwrap_or_else(|p| p.into_inner());
            if e.erreur.is_some() {
                e.appels_apres_erreur += 1;
                return Vec::new();
            }
            let Some(id) = e.uuid_de.get(&n).copied() else {
                e.erreur = Some(anyhow::anyhow!(
                    "{M} : nœud {n:?} développé sans être admis"
                ));
                return Vec::new();
            };
            match e.f.voisins(n, id) {
                Ok(v) => {
                    for x in &v {
                        e.uuid_de.insert(x.noeud, x.id);
                    }
                    v.into_iter().map(|x| (x.noeud, x.poids)).collect()
                }
                Err(x) => {
                    e.erreur = Some(x);
                    Vec::new()
                }
            }
        }
    }

    /// Résultat du rappel natif : scores, comptes et correspondance UUID → nœud.
    type RappelNatif = (HashMap<Uuid, f64>, Comptes, HashMap<Uuid, NodeId>);

    fn rappel_natif(db: &ObrainDB, etat: &Etat, r: &ScopedPropagation) -> Result<RappelNatif> {
        let mut f = FournisseurVoisins::nouveau(db, etat, r)?;
        let mut uuid_de = HashMap::new();
        let mut sources = Vec::new();
        for (id, s) in &r.seeds {
            let (n, _) = f.graine(*id)?;
            uuid_de.insert(n, *id);
            sources.push((n, *s));
        }
        let src = SourceNative(Mutex::new(EtatNatif {
            f,
            uuid_de,
            erreur: None,
            appels_apres_erreur: 0,
        }));
        let carte = spread(
            &sources,
            &src,
            &SpreadConfig {
                max_hops: r.max_hops as u32,
                min_propagated_energy: r.min_activation,
                decay_factor: r.decay_per_hop,
                activation_threshold: 0.0,
                max_activated_nodes: 0,
                causal_boost: 1.0,
            },
        );
        let e = src.0.into_inner().unwrap_or_else(|p| p.into_inner());
        if let Some(x) = e.erreur {
            return Err(x.context(format!(
                "carte native partielle de {} nœuds refusée ({} appels après l'erreur)",
                carte.len(),
                e.appels_apres_erreur
            )));
        }
        let mut v = HashMap::new();
        let mut noeuds = HashMap::new();
        for (n, energie) in carte {
            let id = e.uuid_de[&n];
            v.insert(id, energie);
            noeuds.insert(id, n);
        }
        Ok((v, e.f.comptes, noeuds))
    }

    /// THE comparison asked before any durable choice of direction, in ONE PO graph:
    /// a synapse that only ENTERS the seed, a reciprocal pair with two weights, a note
    /// without project, a decision. Three readers of the same edges:
    /// - the historical driver's input (`get_cross_entity_synapses`, both directions);
    /// - the provider (outgoing, scoped), consumed by the PO rule;
    /// - the same provider consumed by the native `spread` (pin 345d5ea7).
    #[tokio::test]
    async fn comparatif_des_trois_lectures_sur_le_meme_graphe() {
        use crate::neo4j::models::{DecisionNode, DecisionStatus};
        use crate::neo4j::traits::DecisionStore;
        let at = Utc::now() - Duration::days(1);
        let store = ObrainGraphStore::open_temporary().unwrap();
        let pa = projet("alpha");
        store.create_project(&pa).await.unwrap();
        let (g, a, x, gl, d) = (uuid(0x31), uuid(0x32), uuid(0x33), uuid(0x34), uuid(0x35));
        for n in [
            note(Some(pa.id), g),
            note(Some(pa.id), a),
            note(Some(pa.id), x),
            note(None, gl),
        ] {
            store.create_note(&n).await.unwrap();
        }
        let decision = DecisionNode {
            id: d,
            description: "c05".into(),
            rationale: "comparatif".into(),
            alternatives: vec![],
            chosen_option: None,
            decided_by: "c05".into(),
            decided_at: Utc::now(),
            status: DecisionStatus::Accepted,
            embedding: None,
            embedding_model: None,
            scar_intensity: 0.0,
            sharing_consent: Default::default(),
        };
        store
            .create_decision_global(&decision, Some(pa.id))
            .await
            .unwrap();
        // g → a 0.9, a → g 0.3 (two weights); g – gl 0.7; g – d 0.6.
        store
            .create_synapses(g, &[(a, 0.9), (gl, 0.7)])
            .await
            .unwrap();
        poser_poids(&store, a, g, Value::from(0.3)).await;
        store
            .create_cross_entity_synapses(g, &[(d, 0.6)])
            .await
            .unwrap();
        // x → g 0.5 ONLY: an edge that enters g and does not leave it.
        let (nx, ng) = store
            .lire(move |_, e| Ok((e.notes.noeud_de(x).unwrap(), e.notes.noeud_de(g).unwrap())))
            .unwrap();
        store
            .ecrire(
                || (),
                move |(), w: &mut Ecriture<'_>| {
                    let e = w.db.create_edge(nx, ng, SYNAPSE);
                    w.poser_arete(e, "weight", Value::from(0.5));
                    Ok(())
                },
            )
            .await
            .unwrap();

        // 1. The historical driver's input: both directions, notes AND decisions.
        let mut historique: Vec<(Uuid, u64, String)> = store
            .get_cross_entity_synapses(g)
            .await
            .unwrap()
            .into_iter()
            .map(|(i, w, t)| (i, w.to_bits(), t))
            .collect();
        historique.sort();
        let mut attendu = vec![
            (a, 0.9f64.to_bits(), "Note".to_string()),
            (a, 0.3f64.to_bits(), "Note".to_string()),
            (x, 0.5f64.to_bits(), "Note".to_string()),
            (gl, 0.7f64.to_bits(), "Note".to_string()),
            (d, 0.6f64.to_bits(), "Decision".to_string()),
        ];
        attendu.sort();
        assert_eq!(
            historique, attendu,
            "la lecture historique a changé de forme"
        );

        // 2. The provider: a at 0.9 only; x not seen from g; gl and d counted out.
        let r = requete(PropagationScope::Project(pa.id), vec![(g, 1.0)], at);
        let (de_g, comptes_g, de_a, de_x) = store
            .lire({
                let r = r.clone();
                move |db, etat| {
                    let mut f = FournisseurVoisins::nouveau(db, etat, &r)?;
                    let (ng, _) = f.graine(g)?;
                    let (na, _) = f.graine(a)?;
                    let (nx, _) = f.graine(x)?;
                    let vue = |v: Vec<VoisinAdmis>| {
                        v.into_iter().map(|y| (y.id, y.poids)).collect::<Vec<_>>()
                    };
                    let de_g = vue(f.voisins(ng, g)?);
                    let comptes = f.comptes;
                    Ok((
                        de_g,
                        comptes,
                        vue(f.voisins(na, a)?),
                        vue(f.voisins(nx, x)?),
                    ))
                }
            })
            .unwrap();
        assert_eq!(de_g, vec![(a, 0.9)]);
        assert_eq!(
            (
                comptes_g.excluded_unscoped,
                comptes_g.excluded_not_note,
                comptes_g.excluded_foreign
            ),
            (1, 1, 0)
        );
        assert_eq!(de_a, vec![(g, 0.3)]);
        assert_eq!(de_x, vec![(g, 0.5)]);

        // 3. The PO rule over the provider: g stays at its seed score.
        let po = store.propagation_scopee(&r).await.unwrap();
        assert_eq!(score(&po, g), Some((1.0, None, 0)));
        assert_eq!(score(&po, a), Some((contribution(1.0, 0.9), Some(g), 1)));
        assert_eq!(po.activated.len(), 2);

        // 4. The native spread over the SAME provider (pin 345d5ea7).
        let mut rn = r.clone();
        rn.max_hops = 3;
        let (natif, comptes_n, noeuds) = store
            .lire(move |db, etat| rappel_natif(db, etat, &rn))
            .unwrap();
        let cles: HashSet<Uuid> = natif.keys().copied().collect();
        assert_eq!(
            cles,
            HashSet::from([g, a]),
            "la portée tient aussi sous le spread natif"
        );
        assert!(comptes_n.excluded_unscoped >= 1 && comptes_n.excluded_not_note >= 1);
        // Bits (g,0) (a,1) (g,2) of `mark_visited` at this pin: distinct, or the exact
        // values below would only measure the upstream defect.
        let bits = [noeuds[&g].0, noeuds[&a].0 + 3, noeuds[&g].0 + 6];
        assert!(
            bits[0] != bits[1] && bits[1] != bits[2],
            "collision de bit {bits:?}"
        );
        let ea = 1.0 * 0.9 * 0.6 * 1.0;
        let retour = ea * 0.3 * 0.6 * 1.0;
        assert_eq!(
            natif[&g],
            1.0 + retour,
            "le natif réalimente la graine par a → g"
        );
        assert_eq!(
            natif[&a],
            ea + retour * 0.9 * 0.6 * 1.0,
            "puis réalimente a par g → a"
        );
        eprintln!(
            "COMPARATIF g={g}: historique {historique:?}\n fournisseur de g {de_g:?} (comptes {comptes_g:?}), de a {de_a:?}, de x {de_x:?}\n PO {:?}\n natif {natif:?}",
            po.activated
        );
    }

    /// The provider's refusal reaches the native walk too: an invalid weight inside the
    /// scope refuses the native map, never a partial one.
    #[tokio::test]
    async fn le_spread_natif_refuse_aussi_une_carte_partielle() {
        let m = monde().await;
        poser_poids(&m.store, m.g, m.f2, Value::from("illisible")).await;
        let r = requete(PropagationScope::Project(m.alpha), vec![(m.g, 1.0)], m.at);
        let err = m
            .store
            .lire(move |db, etat| rappel_natif(db, etat, &r))
            .unwrap_err();
        let texte = format!("{err:#}");
        assert!(
            texte.contains("carte native partielle") && texte.contains("weight"),
            "{texte}"
        );
    }

    /// The writer is held between its engine writes and its fsync (the pause of
    /// `rendre_durable`). A scoped read must NOT answer in that window: it waits on the
    /// writer lock, then answers the NEW state once the write is acknowledged. It never
    /// answers the old state from the engine (which already shows the write) nor a mix.
    /// Note: the old-state answer requested for this window is not what this design does;
    /// the read blocks instead, which is the snapshot guarantee.
    #[tokio::test]
    async fn la_lecture_attend_l_acquittement_d_une_ecriture_pas_encore_durable() {
        let at = Utc::now() - Duration::days(1);
        let store = std::sync::Arc::new(ObrainGraphStore::open_temporary().unwrap());
        let p = projet("durable");
        store.create_project(&p).await.unwrap();
        let (g, a, x) = (uuid(0x51), uuid(0x52), uuid(0x53));
        for n in [
            note(Some(p.id), g),
            note(Some(p.id), a),
            note(Some(p.id), x),
        ] {
            store.create_note(&n).await.unwrap();
        }
        store.create_synapses(g, &[(a, 0.9)]).await.unwrap();
        let r = requete(PropagationScope::Project(p.id), vec![(g, 1.0)], at);
        let avant = store.propagation_scopee(&r).await.unwrap();
        let ids = |v: &ScopedActivation| {
            v.activated
                .iter()
                .map(|x| x.note_id)
                .collect::<HashSet<_>>()
        };
        assert_eq!(ids(&avant), HashSet::from([g, a]));

        let (arrivee, attente) = tokio::sync::oneshot::channel();
        let (reprendre, reprise) = std::sync::mpsc::channel();
        *store.interne.pause_durabilite.lock().unwrap() = Some((arrivee, reprise));
        let ecrivain = {
            let s = store.clone();
            tokio::spawn(async move { s.create_synapses(g, &[(x, 0.5)]).await })
        };
        tokio::time::timeout(std::time::Duration::from_secs(30), attente)
            .await
            .expect("l'écrivain n'a pas atteint la durabilité")
            .unwrap();

        // The read signals its START (before it asks for the writer lock). The test waits
        // for that signal, then proves the contention on the lock the writer holds: a
        // delay alone would be no proof.
        let (debut_tx, debut_rx) = std::sync::mpsc::channel();
        *store.interne.debut_lecture_scopee.lock().unwrap() = Some(debut_tx);
        let mut lecture = {
            let s = store.clone();
            let r = r.clone();
            tokio::spawn(async move { s.propagation_scopee(&r).await })
        };
        tokio::task::spawn_blocking(move || {
            debut_rx.recv_timeout(std::time::Duration::from_secs(30))
        })
        .await
        .unwrap()
        .expect("la lecture n'a pas démarré");
        assert!(
            store.interne.ecrivain.try_lock().is_err(),
            "le verrou d'écrivain devrait être tenu par l'écriture en pause"
        );
        let pendant =
            tokio::time::timeout(std::time::Duration::from_millis(300), &mut lecture).await;
        assert!(
            pendant.is_err(),
            "la lecture a répondu pendant que l'écriture n'était pas durable"
        );

        reprendre.send(()).unwrap();
        ecrivain.await.unwrap().unwrap();
        let apres = lecture.await.unwrap().unwrap();
        assert_eq!(
            ids(&apres),
            HashSet::from([g, a, x]),
            "le nouvel état, après acquittement"
        );
    }

    /// A reader ENGAGED before the failure: it is past `garde`, inside `lire_instantane`,
    /// waiting on the writer lock a paused write holds. When that write's fsync FAILS, the
    /// engine is mutated and the indexes still show the state before it — answering would
    /// serve a state that is neither. The reader must refuse BY NAME and answer nothing.
    ///
    /// This is the case `garde` alone cannot cover: it ran BEFORE the wait, when the store
    /// was still healthy. Only the re-check under the writer lock sees the failure.
    #[tokio::test]
    async fn un_lecteur_engage_avant_l_echec_de_durabilite_est_refuse_par_son_nom() {
        // 1. A base seeded with a WORKING durability step, then closed: the failure is
        //    injected afterwards on the same base, so the only failing write is the one
        //    under test.
        let dir = tempfile::tempdir().unwrap();
        let chemin = dir.path().join("c05-indetermine");
        let at = Utc::now() - Duration::days(1);
        let (pa, g, x) = (projet("indetermine"), uuid(0x71), uuid(0x72));
        {
            let store =
                ObrainGraphStore::open_avec(&chemin, Creation::Permise, Durabilite::Wal).unwrap();
            store.create_project(&pa).await.unwrap();
            for n in [note(Some(pa.id), g), note(Some(pa.id), x)] {
                store.create_note(&n).await.unwrap();
            }
            store.close().await.unwrap();
        }

        // 2. Reopened with a durability step that FAILS. The pause hook stops the write
        //    just before that step, so the test decides when it fails.
        let store = std::sync::Arc::new(
            ObrainGraphStore::open_avec(&chemin, Creation::Interdite, Durabilite::EchoueAPourTest)
                .unwrap(),
        );
        let r = requete(PropagationScope::Project(pa.id), vec![(g, 1.0)], at);

        let (arrivee, attente) = tokio::sync::oneshot::channel();
        let (reprendre, reprise) = std::sync::mpsc::channel();
        *store.interne.pause_durabilite.lock().unwrap() = Some((arrivee, reprise));
        // `create_synapses` is the write the existing pause witness uses: it is KNOWN to
        // go through `rendre_durable`, so the pause and the injected failure land there.
        let ecrivain = {
            let s = store.clone();
            tokio::spawn(async move { s.create_synapses(g, &[(x, 0.5)]).await })
        };
        tokio::time::timeout(std::time::Duration::from_secs(30), attente)
            .await
            .expect("l'écriture n'a pas atteint sa durabilité")
            .unwrap();

        // 3. The reader ENGAGES: the signal comes from inside `lire_instantane`, past
        //    `garde`, right before the writer lock it cannot take. A timeout alone would
        //    not prove contention, so the test waits on THIS.
        let (engage_tx, engage_rx) = std::sync::mpsc::channel();
        *store.interne.debut_attente_ecrivain.lock().unwrap() = Some(engage_tx);
        let lecture = {
            let s = store.clone();
            let r = r.clone();
            tokio::spawn(async move { s.propagation_scopee(&r).await })
        };
        tokio::task::spawn_blocking(move || {
            engage_rx.recv_timeout(std::time::Duration::from_secs(30))
        })
        .await
        .unwrap()
        .expect("la lecture ne s'est pas engagée dans l'instantané");
        assert!(
            store.interne.ecrivain.try_lock().is_err(),
            "le verrou d'écrivain doit être tenu par l'écriture en pause"
        );
        assert!(
            !lecture.is_finished(),
            "la lecture a répondu avant l'échec de durabilité"
        );

        // 4. The writer is released: ITS fsync FAILS, the store becomes indeterminate.
        reprendre.send(()).unwrap();
        let echec = ecrivain.await.unwrap().unwrap_err();
        assert!(
            format!("{echec:#}").contains("INDÉTERMINÉ"),
            "l'écriture doit nommer l'état indéterminé : {echec:#}"
        );

        // 5. The reader takes the lock and REFUSES BY NAME, answering nothing: the index
        //    it would have read shows the state BEFORE the failed write.
        let refus = lecture.await.unwrap().unwrap_err();
        let msg = format!("{refus:#}");
        assert!(
            msg.contains("indéterminé"),
            "refus nommé attendu, obtenu : {msg}"
        );
        assert!(
            msg.contains("durabilité"),
            "le refus doit nommer la cause : {msg}"
        );
    }
}
