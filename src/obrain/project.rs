//! `ProjectStore` on obrain — the first ported domain.
//!
//! A project is one node labelled `Project` whose properties carry the SAME
//! names and the same lossy conventions as the Neo4j adapter
//! (`src/neo4j/project.rs`), which is the reference of the conformance suite:
//!
//! - creation stores `id`, `name`, `slug`, `root_path`, `canonical_path`,
//!   `declared_path`, `paths_declared = true`, `description`, `created_at`,
//!   `watch_enabled`, `profile` — and nothing else: the other fields of
//!   `ProjectNode` are only ever written by their own setters;
//! - an absent description is stored as `""` and reads back as `Some("")`;
//! - an update or a timestamp on an unknown project is a silent no-op.
//!
//! Two deliberate differences, both on the strict side:
//!
//! - timestamps are stored as RFC 3339 **strings** (obrain has temporal types,
//!   but the decoding stays a plain string, as the Cypher/GQL mapping
//!   recommends). A `created_at` that does not parse makes the node
//!   unaddressable (see "Opening"); the Neo4j adapter replaces it with "now";
//! - `delete_project` deletes only a project with no plan attached, and only
//!   while the base holds nothing but the `Project` and `Plan` nodes this backend
//!   addresses. The Neo4j cascade walks plans, tasks, milestones, releases,
//!   environments and deployments, notes, files, feature graphs, commits (linked
//!   by edge OR by a `project_id` property). This backend does not port that
//!   cascade yet, and finding what belongs to ONE project would need a scan by
//!   `project_id` of every domain. So the delete is refused by name as soon as
//!   the base holds any other node — written by a ported domain (a workspace, a
//!   release, a note, a user, a chat session, an MCP server…) or by another
//!   writer (a migrated base) — even when none of it belongs to the project.
//!   The check is one counter (O(1)); the refusal then names the domains whose
//!   nodes it found (one label scan per label, paid by the refusal only).
//!
//! Order: `list_projects` sorts by `(name, id)` ascending — the total order
//! `ORDER BY p.name, p.id ASC` states. Names compare by Unicode code point;
//! the id compares as a `Uuid`, which is the order of its canonical string
//! (fixed-width lowercase hex, same positions for the hyphens).
//!
//! # Reads are served from memory, and a write is visible once durable
//!
//! The decoded `ProjectNode` and its `PathPolicy` are held in the index, decoded
//! once (at open, and again after each write to the node): a read is a hash
//! lookup and a clone, with no engine call and no disk, whatever the size of the
//! base. That is sound because this backend is the single writer of the base —
//! the one thing that could change a node behind the index — and the index is
//! rebuilt from the base at every open.
//!
//! Every write (create, update, timestamp, delete) is published to the index
//! AFTER its durability step: a reader never sees a value, nor an absence, that
//! a restart could take back. Until then it is served the previous state.
//!
//! # Atomicity, built by ordering
//!
//! obrain's direct API writes one WAL record per property and has no
//! multi-property transaction. A creation killed half-way would leave a
//! `Project` node missing its `id`, or its `created_at`. So:
//!
//! - **create**: the node is created, the draft marker `_brouillon` is set
//!   FIRST, the eleven properties follow, the marker is removed LAST. The WAL
//!   is replayed in order, so a surviving record implies the ones before it.
//!   **The removal of the marker is the commit point**, and the fsync that
//!   follows is the acknowledgement. A crash between the two leaves a complete,
//!   unmarked project that opening PROMOTES although the caller never got its
//!   `Ok`: the "committed, acknowledgement lost" window every journaled store
//!   has. A crash before the removal leaves a draft that opening DELETES, whatever
//!   it holds — even all eleven properties: without the commit point, it is not a
//!   project (all-or-nothing, like Neo4j's transaction).
//! - **update of the root**: `declared_path` is written FIRST, `canonical_path`
//!   second, `root_path` LAST. Both derived paths are pure functions of
//!   `root_path`; `declared_root_of` has no side effect and `canonical_root`
//!   resolves links. Any interruption therefore leaves `declared_path` disagreeing
//!   with `declared_root_of(root_path)` — the one pure check opening makes — and
//!   opening recomputes both derived paths from `root_path`. No reachable
//!   interruption leaves `canonical_path` alone out of step (it is never written
//!   before `declared_path`); a base from another writer that does is caught by the
//!   second pure check: an empty `canonical_path` on a project with a root.
//! - **opening** repairs, and never fails on what it repairs. What it cannot
//!   address (foreign data without `id`/`name`/`slug`/`created_at`, a duplicated id
//!   or slug) is quarantined: left untouched, ignored, and named in
//!   [`RapportOuverture`](super::RapportOuverture).
//!
//! What this does NOT give: the properties of ONE update land one by one, so after a crash the
//! base can hold `name` new and `description` old. Each state is a valid project,
//! and the reopened base is one of them. A real transactional multi-property write
//! is an obrain lot (the `Session` has `create_node_with_props` but no
//! transactional `set_node_property`).

use std::collections::HashMap;

use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use obrain_common::types::{NodeId, Value};
use obrain_engine::ObrainDB;
use uuid::Uuid;

#[cfg(any(test, feature = "mock-store"))]
use super::Interruption;
use super::{Ecriture, NonPorte, ObrainGraphStore, RapportOuverture};
use crate::neo4j::file_uid::{
    canonical_path_update, canonical_root, declared_root_of, try_canonical_root, PathPolicy,
};
use crate::neo4j::models::{ProjectNode, ProjectProfile};
use crate::neo4j::traits::ProjectStore;

const LABEL: &str = "Project";

/// The draft marker: present from the first record of a creation to the last.
const BROUILLON: &str = "_brouillon";
/// The properties a creation writes, in the order it writes them.
const CLES_DE_CREATION: [&str; 11] = [
    "id",
    "name",
    "slug",
    "root_path",
    "canonical_path",
    "declared_path",
    "paths_declared",
    "description",
    "created_at",
    "watch_enabled",
    "profile",
];

/// One project: where it lives in the base, and what the base says about it,
/// decoded once. Reads are served from here.
struct Entree {
    noeud: NodeId,
    projet: ProjectNode,
    politique: PathPolicy,
}

impl Entree {
    /// Read the node (one hydration) and decode it.
    fn decoder(db: &ObrainDB, noeud: NodeId) -> Result<Self> {
        let get = noeud_lisible(db, noeud)?;
        let projet = lire_projet(&get)?;
        let chaine = |cle: &str| get(cle).and_then(|v| v.as_str().map(str::to_string));
        let politique = PathPolicy::new(
            &chaine("declared_path")
                .or_else(|| chaine("root_path"))
                .unwrap_or_default(),
            &chaine("canonical_path").unwrap_or_default(),
            get("paths_declared")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        );
        Ok(Self {
            noeud,
            projet,
            politique,
        })
    }
}

/// `Uuid → project` and `slug → Uuid` for the `Project` nodes.
#[derive(Default)]
pub(super) struct IndexProjets {
    par_id: HashMap<Uuid, Entree>,
    par_slug: HashMap<String, Uuid>,
}

impl IndexProjets {
    /// The engine node of a project this backend addresses (used by the other
    /// domains that attach to a project).
    pub(super) fn noeud_de(&self, id: Uuid) -> Option<NodeId> {
        self.par_id.get(&id).map(|e| e.noeud)
    }

    pub(super) fn id_du_slug(&self, slug: &str) -> Option<Uuid> {
        self.par_slug.get(slug).copied()
    }

    /// Is there a project of this id? Read by the other domains' creations (a
    /// release, an environment, a milestone belongs to a project).
    pub(super) fn contient(&self, id: Uuid) -> bool {
        self.par_id.contains_key(&id)
    }

    /// Every project, as the readers are served them (unsorted).
    pub(super) fn tous(&self) -> Vec<ProjectNode> {
        self.par_id.values().map(|e| e.projet.clone()).collect()
    }

    /// The project `id`, as the index holds it (decoded, never a read of the engine).
    pub(super) fn projet(&self, id: Uuid) -> Option<&ProjectNode> {
        self.par_id.get(&id).map(|e| &e.projet)
    }

    /// Every project this backend addresses, with its engine node.
    pub(super) fn entrees(&self) -> impl Iterator<Item = (Uuid, NodeId)> + '_ {
        self.par_id.iter().map(|(id, e)| (*id, e.noeud))
    }
    /// Rebuild the index from the persisted `Project` nodes, repairing what an
    /// interrupted write left (see the module doc). A scan of the node zone.
    pub(super) fn reconstruire(db: &ObrainDB) -> Result<(Self, RapportOuverture)> {
        let store = db.store();
        let mut index = Self::default();
        let mut rapport = RapportOuverture::default();
        for noeud in store.nodes_by_label(LABEL) {
            let Some(n) = db.get_node(noeud) else {
                rapport
                    .en_quarantaine
                    .push(format!("nœud Project {noeud:?} : illisible"));
                continue;
            };
            let get = |cle: &str| {
                n.get_property(cle)
                    .filter(|v| !matches!(v, Value::Null))
                    .cloned()
            };
            // A draft is a creation that never reached its commit point: deleted,
            // whatever it holds (module doc). An empty node is the same creation,
            // killed even earlier.
            if get(BROUILLON).is_some() || (n.properties.is_empty() && store.out_degree(noeud) == 0)
            {
                db.delete_node(noeud);
                rapport.brouillons_supprimes += 1;
                continue;
            }
            let Ok(projet) = lire_projet(&get) else {
                // Not ours: no marker, and not addressable.
                rapport.en_quarantaine.push(format!(
                    "nœud Project {noeud:?} : id/name/slug/created_at illisibles"
                ));
                continue;
            };

            if index.par_id.contains_key(&projet.id) {
                rapport.en_quarantaine.push(format!(
                    "nœud Project {noeud:?} : id {} déjà pris",
                    projet.id
                ));
                continue;
            }
            if let Some(autre) = index.par_slug.get(&projet.slug) {
                rapport.en_quarantaine.push(format!(
                    "nœud Project {noeud:?} : slug « {} » déjà celui du projet {autre}",
                    projet.slug
                ));
                continue;
            }

            // A torn path trio. `root_path` is the commit point of an update, and
            // `declared_path` the first thing an update writes: any interruption
            // leaves them disagreeing. Both checks are pure (no filesystem).
            let declare = get("declared_path").and_then(|v| v.as_str().map(str::to_string));
            let canonique = get("canonical_path").and_then(|v| v.as_str().map(str::to_string));
            let attendu = declared_root_of(&projet.root_path);
            let dechire = declare.as_deref() != Some(attendu.as_str())
                || (!attendu.is_empty() && canonique.as_deref().unwrap_or("").is_empty());
            if dechire {
                // Recomputed from `root_path`: the one value every state agrees on.
                // Outside `Ecriture::poser` on purpose (repair at open, no write
                // closure): two paths, far below obrain's WAL cap; made durable by
                // the `flush_wal` that ends a repairing open.
                // hors-poser: réparation d'ouverture
                db.set_node_property(
                    noeud,
                    "canonical_path",
                    Value::from(canonical_root(Some(&projet.root_path))),
                );
                // hors-poser: réparation d'ouverture
                db.set_node_property(noeud, "declared_path", Value::from(attendu));
                rapport.chemins_repares += 1;
            }
            // Decoded AFTER the repairs: what is served is what the base now says.
            index.par_id.insert(projet.id, Entree::decoder(db, noeud)?);
            index.par_slug.insert(projet.slug, projet.id);
        }
        Ok((index, rapport))
    }
}

/// The domain value of a `Project` node from a property lookup — the
/// counterpart of `Neo4jClient::node_to_project`, field for field. A lookup
/// answers `None` for an absent or null property.
fn lire_projet(get: &dyn Fn(&str) -> Option<Value>) -> Result<ProjectNode> {
    let chaine = |cle: &str| get(cle).and_then(|v| v.as_str().map(str::to_string));
    // The three shapes a stored date can take: ISO string, `Timestamp` (obrain's
    // `datetime()`), `ZonedDatetime` (what the migrator writes). A PRESENT but
    // unreadable date is an error, so this node is quarantined by name — read as
    // undated instead, it is how 130 713 migrated nodes were lost.

    let id: Uuid = chaine("id")
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| anyhow!("nœud Project sans propriété `id` lisible"))?;
    // OPTIONAL dates: unreadable = absent + warning (the node stays served).
    let instant = |cle: &str| super::date_optionnelle(get, cle, &format!("projet {id}"));
    // Required, but read in the three stored shapes: the migrator writes
    // `ZonedDatetime`, which an `as_str()` read could not see at all.
    let created_at = super::date_propriete(get, "created_at")?
        .ok_or_else(|| anyhow!("projet {id} sans propriété `created_at`"))?;

    Ok(ProjectNode {
        id,
        name: chaine("name").ok_or_else(|| anyhow!("projet {id} sans propriété `name`"))?,
        slug: chaine("slug").ok_or_else(|| anyhow!("projet {id} sans propriété `slug`"))?,
        // Absent or empty for a project with no codebase.
        root_path: chaine("root_path").unwrap_or_default(),
        description: chaine("description"),
        created_at,
        last_synced: instant("last_synced"),
        analytics_computed_at: instant("analytics_computed_at"),
        last_co_change_computed_at: instant("last_co_change_computed_at"),
        // None means default (1.0).
        default_note_energy: get("default_note_energy")
            .and_then(|v| v.as_float64())
            .filter(|&v| v < 1.0),
        scaffolding_override: get("scaffolding_override")
            .and_then(|v| v.as_int64())
            .map(|v| v as u8),
        sharing_policy: chaine("sharing_policy").and_then(|s| serde_json::from_str(&s).ok()),
        watch_enabled: get("watch_enabled")
            .and_then(|v| v.as_bool())
            .unwrap_or(true),
        // A node without the property predates profiles: it is software.
        profile: chaine("profile")
            .and_then(|s| s.parse::<ProjectProfile>().ok())
            .unwrap_or_default(),
    })
}

/// A property lookup over ONE hydration of the node (`get_node` reads every
/// property once; the lookups are then hash probes).
pub(super) fn noeud_lisible(
    db: &ObrainDB,
    noeud: NodeId,
) -> Result<impl Fn(&str) -> Option<Value>> {
    let n = db
        .get_node(noeud)
        .ok_or_else(|| anyhow!("nœud Project {noeud:?} indexé mais absent de la base"))?;
    Ok(move |cle: &str| {
        n.get_property(cle)
            .filter(|v| !matches!(v, Value::Null))
            .cloned()
    })
}

/// The three path values of a root, in the order an update writes them:
/// `declared_path`, `canonical_path`, `root_path` (module doc). Computed on the
/// blocking pool, before any lock: `canonical_root` resolves links.
fn trio_de_chemins(racine: String) -> [(&'static str, Value); 3] {
    [
        ("declared_path", Value::from(declared_root_of(&racine))),
        ("canonical_path", Value::from(canonical_root(Some(&racine)))),
        ("root_path", Value::from(racine)),
    ]
}

impl ObrainGraphStore {
    /// `ensure_project_canonical_paths`: fill (or repair) `canonical_path` and `declared_path` of
    /// the projects that predate them, from `root_path`. Idempotent: only a project whose value is
    /// missing or differs from the resolved one is written. Returns `(scanned, updated)`.
    ///
    /// As `Neo4jClient::ensure_project_canonical_paths`, with these named differences:
    ///
    /// - a write that fails REFUSES (Neo4j counts it out and goes on: `if … .is_ok()`);
    /// - a project node the index does not serve (quarantined at open) refuses the call, since it
    ///   would be scanned and skipped without a word; a stored path that is not a string refuses
    ///   (Neo4j reads it as empty and rewrites it);
    /// - the filesystem is consulted under the writer lock (the call is a boot repair, and the
    ///   roots must be read in the state the write sees).
    ///
    /// `declared_path` is written FIRST, then `canonical_path`: a cut leaves the declared root
    /// right and the canonical one as it was, which the next call completes (and which opening
    /// does not take for a torn trio: it never overwrites a stored `canonical_path` with the
    /// declared fallback, which is exactly what a root unresolvable at that boot must not do).
    pub(super) async fn chemins_canoniques_assurer(&self) -> Result<(usize, usize)> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let mut a_faire: Vec<(Uuid, NodeId, Option<String>, Option<String>)> = Vec::new();
                let mut scannes = 0usize;
                {
                    let etat = w.index()?;
                    let sur_disque = w.db.store().nodes_by_label(LABEL).len();
                    if sur_disque != etat.projets.par_id.len() {
                        bail!(
                            "ensure_project_canonical_paths : {} nœud(s) Project que ce backend \
                             ne sert pas (quarantaine à l'ouverture) : le parcours les manquerait",
                            sur_disque.saturating_sub(etat.projets.par_id.len())
                        );
                    }
                    let mut projets: Vec<(&Uuid, &Entree)> = etat.projets.par_id.iter().collect();
                    projets.sort_by_key(|(id, _)| **id);
                    for (id, e) in projets {
                        let declare = e.projet.root_path.clone();
                        if declare.is_empty() {
                            continue;
                        }
                        scannes += 1;
                        let get = noeud_lisible(w.db, e.noeud)?;
                        let brut = |cle: &str| -> Result<String> {
                            match get(cle) {
                                None => Ok(String::new()),
                                Some(v) => v.as_str().map(str::to_string).ok_or_else(|| {
                                    anyhow!("projet {id} : `{cle}` n'est pas une chaîne ({v:?})")
                                }),
                            }
                        };
                        let stocke = brut("canonical_path")?;
                        let stocke_declare = brut("declared_path")?;
                        // The normalized declared root: the only form the Cypher side reads.
                        let normalise = declared_root_of(&declare);
                        let maj_declare = (!normalise.is_empty() && normalise != stocke_declare)
                            .then_some(normalise);
                        // A root that cannot be resolved at THIS boot never overwrites a value
                        // computed when it could.
                        let resolu = try_canonical_root(Some(&declare));
                        if resolu.is_none() && !stocke.is_empty() {
                            tracing::warn!(
                                project = %id,
                                declared = %declare,
                                stored = %stocke,
                                "Project root cannot be resolved at this boot: canonical_path kept as stored"
                            );
                        }
                        let maj_canonique =
                            canonical_path_update(&stocke, resolu.as_deref(), &declare);
                        if maj_declare.is_some() || maj_canonique.is_some() {
                            a_faire.push((*id, e.noeud, maj_declare, maj_canonique));
                        }
                    }
                }
                let mut entrees: Vec<(Uuid, Entree)> = Vec::new();
                let modifies = a_faire.len();
                super::task::ecritures(w, |w| {
                    for (id, noeud, declare, canonique) in a_faire {
                        if let Some(d) = declare {
                            w.etape()?;
                            w.poser(noeud, "declared_path", Value::from(d));
                            #[cfg(any(test, feature = "mock-store"))]
                            w.point(Interruption::ApresLeChemin(1))?;
                        }
                        if let Some(c) = canonique {
                            w.etape()?;
                            w.poser(noeud, "canonical_path", Value::from(c));
                            #[cfg(any(test, feature = "mock-store"))]
                            w.point(Interruption::ApresLeChemin(2))?;
                        }
                        entrees.push((id, w.apres_ecriture(Entree::decoder(w.db, noeud))?));
                    }
                    Ok(())
                })?;
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                for (id, e) in entrees {
                    etat.projets.par_id.insert(id, e);
                }
                Ok((scannes, modifies))
            },
        )
        .await
    }
}

#[async_trait]
impl ProjectStore for ObrainGraphStore {
    async fn create_project(&self, project: &ProjectNode) -> Result<()> {
        let p = project.clone();
        self.ecrire(
            // Prepared on the blocking pool, before the writer lock: the filesystem
            // is consulted here (`canonical_root` resolves links).
            move || {
                let proprietes: Vec<(&'static str, Value)> = vec![
                    ("id", Value::from(p.id.to_string())),
                    ("name", Value::from(p.name.clone())),
                    ("slug", Value::from(p.slug.clone())),
                    ("root_path", Value::from(p.root_path.clone())),
                    (
                        "canonical_path",
                        Value::from(canonical_root(Some(&p.root_path))),
                    ),
                    ("declared_path", Value::from(declared_root_of(&p.root_path))),
                    ("paths_declared", Value::from(true)),
                    (
                        "description",
                        Value::from(p.description.clone().unwrap_or_default()),
                    ),
                    ("created_at", Value::from(p.created_at.to_rfc3339())),
                    ("watch_enabled", Value::from(p.watch_enabled)),
                    ("profile", Value::from(p.profile.as_str())),
                ];
                debug_assert!(proprietes
                    .iter()
                    .map(|(k, _)| *k)
                    .eq(CLES_DE_CREATION.iter().copied()));
                (p, proprietes)
            },
            move |(p, proprietes), w: &mut Ecriture<'_>| {
                // Validate first: nothing is written when one of these refuses.
                // The writer lock is ours, so the answer cannot change under us.
                {
                    let etat = w.index()?;
                    if etat.projets.par_id.contains_key(&p.id) {
                        bail!(
                            "un projet d'id {} existe déjà (unicité de Project.id)",
                            p.id
                        );
                    }
                    if let Some(autre) = etat.projets.par_slug.get(&p.slug) {
                        bail!(
                            "le slug « {} » est déjà celui du projet {autre} (unicité de \
                             Project.slug)",
                            p.slug
                        );
                    }
                }
                let noeud = w.db.create_node(&[LABEL]);
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::ApresLeNoeud)?;
                w.poser(noeud, BROUILLON, Value::from(true));
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::ApresLeMarqueur)?;
                for (n, (cle, valeur)) in proprietes.into_iter().enumerate() {
                    w.poser(noeud, cle, valeur);
                    #[cfg(any(test, feature = "mock-store"))]
                    w.point(Interruption::ApresLaPropriete(n + 1))?;
                    // Only the test hook reads the rank.
                    #[cfg(not(any(test, feature = "mock-store")))]
                    let _ = n;
                }
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::AvantLeRetraitDuMarqueur)?;
                // The commit point.
                w.db.remove_node_property(noeud, BROUILLON);
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::ApresLeRetraitDuMarqueur)?;
                // What the readers will be served is what the base now says.
                let entree = w.apres_ecriture(Entree::decoder(w.db, noeud))?;
                // Durable BEFORE it is visible: a reader never sees a project that
                // a restart could lose.
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                etat.projets.par_slug.insert(p.slug, p.id);
                etat.projets.par_id.insert(p.id, entree);
                Ok(())
            },
        )
        .await
    }

    // The reads below touch no disk and no engine: the decoded project is held in
    // the index, published by every write once durable (this backend is the single
    // writer of the base, and the index is rebuilt from it at open).

    async fn get_project(&self, id: Uuid) -> Result<Option<ProjectNode>> {
        self.lire(|_, etat| Ok(etat.projets.par_id.get(&id).map(|e| e.projet.clone())))
    }

    async fn path_policy(&self, id: Uuid) -> Result<PathPolicy> {
        self.lire(|_, etat| {
            // A project that does not exist has no vocabulary.
            Ok(etat
                .projets
                .par_id
                .get(&id)
                .map_or_else(PathPolicy::none, |e| e.politique.clone()))
        })
    }

    async fn get_project_by_slug(&self, slug: &str) -> Result<Option<ProjectNode>> {
        self.lire(|_, etat| {
            Ok(etat
                .projets
                .par_slug
                .get(slug)
                .and_then(|id| etat.projets.par_id.get(id))
                .map(|e| e.projet.clone()))
        })
    }

    async fn list_projects(&self) -> Result<Vec<ProjectNode>> {
        self.lire(|_, etat| {
            let mut projets: Vec<ProjectNode> = etat
                .projets
                .par_id
                .values()
                .map(|e| e.projet.clone())
                .collect();
            // ORDER BY p.name, p.id ASC — total: the id breaks every tie. `Uuid`
            // order is the order of its canonical string (module doc).
            projets.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.id.cmp(&b.id)));
            Ok(projets)
        })
    }

    async fn update_project(
        &self,
        id: Uuid,
        name: Option<String>,
        description: Option<Option<String>>,
        root_path: Option<String>,
        profile: Option<ProjectProfile>,
    ) -> Result<()> {
        self.ecrire(
            // The filesystem is consulted on the blocking pool, before any lock.
            move || root_path.map(trio_de_chemins),
            move |chemins, w: &mut Ecriture<'_>| {
                let noeud = {
                    let etat = w.index()?;
                    let Some(e) = etat.projets.par_id.get(&id) else {
                        return Ok(());
                    };
                    e.noeud
                };
                // The engine writes: readers keep being served the previous value
                // from the index until this write is durable.
                if let Some(name) = name {
                    w.poser(noeud, "name", Value::from(name));
                }
                if let Some(description) = description {
                    w.poser(
                        noeud,
                        "description",
                        Value::from(description.unwrap_or_default()),
                    );
                }
                if let Some(profile) = profile {
                    w.poser(noeud, "profile", Value::from(profile.as_str()));
                }
                if let Some(trio) = chemins {
                    // `declared_path`, `canonical_path`, then `root_path` LAST: the
                    // commit point an interrupted update is recomputed from at open.
                    for (n, (cle, valeur)) in trio.into_iter().enumerate() {
                        w.poser(noeud, cle, valeur);
                        #[cfg(any(test, feature = "mock-store"))]
                        w.point(Interruption::ApresLeChemin(n + 1))?;
                        // Only the test hook reads the rank.
                        #[cfg(not(any(test, feature = "mock-store")))]
                        let _ = n;
                    }
                }
                let entree = w.apres_ecriture(Entree::decoder(w.db, noeud))?;
                w.rendre_durable()?;
                w.index_mut()?.projets.par_id.insert(id, entree);
                Ok(())
            },
        )
        .await
    }

    async fn update_project_synced(&self, id: Uuid) -> Result<()> {
        self.horodater(id, "last_synced").await
    }

    async fn update_project_analytics_timestamp(&self, id: Uuid) -> Result<()> {
        self.horodater(id, "analytics_computed_at").await
    }

    async fn delete_project(&self, id: Uuid, _project_name: &str) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let (noeud, slug, projets, plans, rattaches) = {
                    let etat = w.index()?;
                    let Some(e) = etat.projets.par_id.get(&id) else {
                        return Ok(());
                    };
                    // Plans of THIS project: the cascade would reach them (tasks too).
                    let rattaches = etat
                        .plans
                        .par_id
                        .values()
                        .filter(|p| p.appartient_a(id))
                        .count();
                    (
                        e.noeud,
                        e.projet.slug.clone(),
                        etat.projets.par_id.len(),
                        etat.plans.par_id.len(),
                        rattaches,
                    )
                };
                if rattaches > 0 {
                    return Err(anyhow::Error::new(NonPorte(
                        "ProjectStore::delete_project (cascade)",
                    ))
                    .context(format!(
                        "{rattaches} plan(s) rattaché(s) à ce projet : la suppression en cascade \
                         des plans d'un projet (et de leurs tâches, étapes, contraintes) n'est pas \
                         portée"
                    )));
                }
                // One counter, no scan: every live node of the base against the
                // projects and plans this backend addresses. `project_name` only tags
                // the notes and decisions the cascade archives: part of what is refused.
                let noeuds = w.db.store().node_count();
                if noeuds != projets + plans {
                    return Err(anyhow::Error::new(NonPorte(
                        "ProjectStore::delete_project (cascade)",
                    ))
                    .context(format!(
                        "la base contient {} nœud(s) hors des {projets} projet(s) et {plans} \
                         plan(s) que ce backend adresse : {}. La suppression en cascade d'un \
                         projet (jalons, releases, environnements, notes, tâches…) n'est pas \
                         portée, et ce qui appartient à CE projet ne se trouve qu'en parcourant \
                         chaque domaine : la suppression est refusée pour tout projet tant que \
                         ces nœuds existent, même s'ils n'appartiennent pas à celui-ci",
                        noeuds.saturating_sub(projets + plans),
                        noeuds_hors_projets_et_plans(w.db, projets, plans)
                    )));
                }
                if !w.db.delete_node(noeud) {
                    bail!("obrain a refusé la suppression du nœud {noeud:?} (projet {id})");
                }
                #[cfg(any(test, feature = "mock-store"))]
                w.point(Interruption::ApresLaSuppression)?;
                // Gone for the readers once the deletion is durable, not before.
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                etat.projets.par_id.remove(&id);
                etat.projets.par_slug.remove(&slug);
                Ok(())
            },
        )
        .await
    }
}

/// The labels each ported domain writes, by domain: what the refusal of
/// `delete_project` names. A label absent from this table is not written by
/// this backend (a migrated base, or another writer).
const LABELS_PAR_DOMAINE: &[(&str, &[&str])] = &[
    ("projets non adressés (quarantaine)", &["Project"]),
    ("plans non adressés (quarantaine)", &["Plan"]),
    ("authentification", &["User", "RefreshToken", "McpToken"]),
    (
        "releases",
        &["Release", "Environment", "Deployment", "Milestone"],
    ),
    (
        "workspaces",
        &["Workspace", "WorkspaceMilestone", "Resource", "Component"],
    ),
    ("notes", &["Note"]),
    ("graphe de code", super::code::LABELS),
    ("agents", &["Agent"]),
    ("épistémique", super::epistemique::LABELS),
    (
        "chat",
        &[
            "ChatSession",
            "ChatEvent",
            "LlmSetting",
            "SessionEpisode",
            "Anchor",
            "AnchorEvent",
            "ExecutionPlaceEvent",
            "ConversationSegment",
            "ConversationBoundary",
            "AgentIdentityRoot",
        ],
    ),
    ("fédération", &["McpServer", "McpTool"]),
    ("skills", &["Skill", "PublishedSkill"]),
    ("partage", &["SharingEvent", "Tombstone"]),
    ("recherche", super::search::LABELS),
    (
        "analytics",
        &[
            "AnalysisProfile",
            "TopologyRule",
            "UserProfile",
            "RoutingArm",
            "RoutingDecision",
        ],
    ),
];

/// What the nodes outside the addressed projects and plans are, by domain:
/// `domaine (Label ×n, …)`, then the labels no ported domain writes. One label
/// scan per label of the base: paid only by a refusal.
fn noeuds_hors_projets_et_plans(db: &ObrainDB, projets: usize, plans: usize) -> String {
    let store = db.store();
    let mut par_label: Vec<(String, usize)> = store
        .all_labels()
        .into_iter()
        .map(|l| {
            let mut n = store.nodes_by_label(&l).len();
            // The addressed ones are not "outside"; what is left of these two
            // labels is quarantined or unreadable.
            if l == LABEL {
                n = n.saturating_sub(projets);
            } else if l == "Plan" {
                n = n.saturating_sub(plans);
            }
            (l, n)
        })
        .filter(|(_, n)| *n > 0)
        .collect();
    par_label.sort();
    let mut parties = Vec::new();
    for (domaine, labels) in LABELS_PAR_DOMAINE {
        let detail: Vec<String> = par_label
            .iter()
            .filter(|(l, _)| labels.contains(&l.as_str()))
            .map(|(l, n)| format!("{l} ×{n}"))
            .collect();
        if !detail.is_empty() {
            parties.push(format!("{domaine} ({})", detail.join(", ")));
        }
    }
    let etrangers: Vec<String> = par_label
        .iter()
        .filter(|(l, _)| {
            !LABELS_PAR_DOMAINE
                .iter()
                .any(|(_, ls)| ls.contains(&l.as_str()))
        })
        .map(|(l, n)| format!("{l} ×{n}"))
        .collect();
    if !etrangers.is_empty() {
        parties.push(format!(
            "hors des domaines portés, écrits par un autre que ce backend ({})",
            etrangers.join(", ")
        ));
    }
    if parties.is_empty() {
        // Nodes without any label: counted by the engine, named by no label.
        parties.push("des nœuds sans label".to_string());
    }
    parties.join(" ; ")
}

/// A project timestamp written inside a running write ([`poser_horodatage`]),
/// to publish once that write is durable ([`Horodatage::publier`]).
pub(super) struct Horodatage {
    id: Uuid,
    entree: Entree,
}

impl Horodatage {
    /// Publish the timestamped project to the readers. Call it AFTER the
    /// durability step of the write that set it.
    pub(super) fn publier(self, etat: &mut super::Etat) {
        etat.projets.par_id.insert(self.id, self.entree);
    }
}

/// Until when the commits of a project were counted in its co-changes.
pub(super) const CO_CHANGEMENTS_CALCULES: &str = "last_co_change_computed_at";

/// Set `cle` to `date` on the project, if it exists, inside the caller's write:
/// `code/changements.rs` dates the co-changes of a project in the write that draws
/// them, so they are never durable without their date.
/// `None`: no such project, nothing written.
pub(super) fn poser_horodatage(
    w: &mut Ecriture<'_>,
    id: Uuid,
    cle: &str,
    date: DateTime<Utc>,
) -> Result<Option<Horodatage>> {
    let Some(noeud) = w.index()?.projets.par_id.get(&id).map(|e| e.noeud) else {
        return Ok(None);
    };
    w.poser(noeud, cle, Value::from(date.to_rfc3339()));
    let entree = w.apres_ecriture(Entree::decoder(w.db, noeud))?;
    Ok(Some(Horodatage { id, entree }))
}

/// Write ONE property that another domain keeps on the project node
/// (`sharing_policy`, `sharing.rs`), then publish the re-decoded project after the
/// durability step. `Ok(false)`: this backend holds no project of that id.
pub(super) fn ecrire_propriete_de_projet(
    w: &mut Ecriture<'_>,
    id: Uuid,
    cle: &'static str,
    valeur: Value,
) -> Result<bool> {
    let Some(noeud) = w.index()?.projets.par_id.get(&id).map(|e| e.noeud) else {
        return Ok(false);
    };
    // The new value (a policy JSON can pass the threshold), or the one it replaces,
    // in a blob column: the full flush.
    w.etape()?;
    w.poser(noeud, cle, valeur);
    let entree = w.apres_ecriture(Entree::decoder(w.db, noeud))?;
    w.rendre_durable()?;
    w.index_mut()?.projets.par_id.insert(id, entree);
    Ok(true)
}

impl ObrainGraphStore {
    /// Set `cle` to now on the project, if it exists, in a write of its own.
    /// Visible to the other domains: `commit.rs` serves
    /// `update_project_co_change_timestamp` with it.
    pub(super) async fn horodater(&self, id: Uuid, cle: &'static str) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(horodatage) = poser_horodatage(w, id, cle, Utc::now())? else {
                    return Ok(());
                };
                w.rendre_durable()?;
                let mut etat = w.index_mut()?;
                horodatage.publier(&mut etat);
                Ok(())
            },
        )
        .await
    }

    /// Set (or clear, with `None`) one property of a project, as the Neo4j
    /// `MATCH … SET` / `REMOVE`: a missing project is a silent no-op. Used by the
    /// code domain for the three project switches the contract keeps there.
    pub(super) async fn modifier_propriete_projet(
        &self,
        id: Uuid,
        cle: &'static str,
        valeur: Option<Value>,
    ) -> Result<()> {
        self.ecrire(
            || (),
            move |(), w: &mut Ecriture<'_>| {
                let Some(noeud) = w.index()?.projets.par_id.get(&id).map(|e| e.noeud) else {
                    return Ok(());
                };
                match valeur {
                    Some(v) => w.poser(noeud, cle, v),
                    None => {
                        w.db.remove_node_property(noeud, cle);
                    }
                }
                let entree = w.apres_ecriture(Entree::decoder(w.db, noeud))?;
                w.rendre_durable()?;
                w.index_mut()?.projets.par_id.insert(id, entree);
                Ok(())
            },
        )
        .await
    }
}
