//! What is around an entity, on obrain. The methods belong to `AnalyticsStore` (`analytics.rs`), which
//! delegates here; the walk, the weights and the layers are in `src/graph/neighborhood.rs`. Reference:
//! `src/neo4j/neighborhood.rs`.
//!
//! # Rules
//!
//! - **The neighbours are read as they are stored**, those that opening could not read included: a
//!   neighbourhood shows what is there. Only the centre has to be served.
//! - A walk reads the edges of the nodes that it goes through, never those of the others.
//! - With the synapses, it waits for the write under way, and holds the next one: a synapse that is being
//!   written has no weight yet.
//! - What this backend keeps as a property and Neo4j as an edge ([`TENUS`]) is an edge here too.

use std::collections::{HashMap, HashSet};

use anyhow::{anyhow, Result};
use obrain_common::types::{NodeId, PropertyKey};
use obrain_core::graph::lpg::Node;
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use uuid::Uuid;

use super::entites::{etiquette, noeud_de};
use super::vues::{en_nombre, texte, voisins};
use super::{etiquettes, lire_l_etat, Etat, ObrainGraphStore};
use crate::episodes::distill_models::SharingConsent;
use crate::graph::neighborhood::{
    edge_weight, entity_kind, kind_for_labels, rel_types_for, EntityKind, Layer, Met,
    NeighborhoodParams, NodeProps, ProjectFilter, RawNode, ScopedNeighborhood, ScopedNode, Walk,
};
use crate::notes::EntityType;

/// How many times a walk without the synapses starts again when the code changes under it.
const ESSAIS: usize = 3;

/// A link that one of its ends holds as a property.
struct Tenu {
    relation: &'static str,
    /// The label of each end, in the direction of the edge that Neo4j has.
    de: &'static str,
    vers: &'static str,
    /// The end that holds it, and the property.
    par_le_depart: bool,
    cle: &'static str,
}

const TENUS: &[Tenu] = &[
    Tenu {
        relation: "HAS_PLAN",
        de: "Project",
        vers: "Plan",
        par_le_depart: false,
        cle: "project_id",
    },
    Tenu {
        relation: "HAS_MILESTONE",
        de: "Project",
        vers: "Milestone",
        par_le_depart: false,
        cle: "project_id",
    },
    Tenu {
        relation: "HAS_RELEASE",
        de: "Project",
        vers: "Release",
        par_le_depart: false,
        cle: "project_id",
    },
    Tenu {
        relation: "HAS_CHAT_SESSION",
        de: "Project",
        vers: "ChatSession",
        par_le_depart: false,
        cle: "project_slug",
    },
    Tenu {
        relation: "HAS_STATE",
        de: "Protocol",
        vers: "ProtocolState",
        par_le_depart: false,
        cle: "protocol_id",
    },
    Tenu {
        relation: "BELONGS_TO",
        de: "Protocol",
        vers: "Project",
        par_le_depart: true,
        cle: "project_id",
    },
    Tenu {
        relation: "BELONGS_TO_SKILL",
        de: "Protocol",
        vers: "Skill",
        par_le_depart: true,
        cle: "skill_id",
    },
];

/// What a walk reads of a node.
fn proprietes(n: &Node) -> NodeProps {
    let texte = |cle: &str| n.get_property(cle)?.as_str().map(str::to_string);
    let debut = |cle: &str, longueur: usize| {
        let texte = texte(cle)?;
        Some(texte.chars().take(longueur).collect::<String>())
    };
    let nombre = |cle: &str| n.get_property(cle).and_then(en_nombre);
    NodeProps {
        id: texte("id"),
        name: texte("name"),
        title: texte("title"),
        slug: texte("slug"),
        path: texte("path"),
        hash: texte("hash"),
        filename: texte("filename"),
        format: texte("format"),
        content: debut("content", 200),
        description: debut("description", 200),
        message: debut("message", 200),
        preview: debut("preview", 120),
        note_type: texte("note_type"),
        importance: texte("importance"),
        status: texte("status"),
        priority: nombre("priority"),
        energy: nombre("energy"),
        pagerank: nombre("pagerank"),
        message_count: nombre("message_count"),
        model: texte("model"),
        file_path: texte("file_path"),
        line_start: n.get_property("line_start").and_then(|v| v.as_int64()),
        state_type: texte("state_type"),
        constraint_type: texte("constraint_type"),
        protocol_category: texte("protocol_category"),
        author: texte("author"),
    }
}

fn consentement(n: &Node) -> SharingConsent {
    let dit = n.get_property("sharing_consent").and_then(|v| v.as_str());
    let dit = dit.map(|dit| serde_json::Value::String(dit.to_string()));
    let lu = dit.and_then(|dit| serde_json::from_value(dit).ok());
    lu.unwrap_or_default()
}

/// The project that a node says that it is of: by its property, or through the plan that it hangs from,
/// which says it by a property or by an edge. `None` when nothing says it.
fn proprietaire(db: &ObrainDB, noeud: NodeId, n: &Node) -> Option<String> {
    const AU_DESSUS: [(&str, &str); 3] = [
        ("Step", "HAS_STEP"),
        ("Task", "HAS_TASK"),
        ("Plan", "HAS_PLAN"),
    ];
    let dit = |noeud| texte(db, noeud, "project_id").filter(|dit| !dit.is_empty());
    let (mut dite, mut noeud) = (etiquettes::du_lu(n)?, noeud);
    let mut projet = dit(noeud);
    for (genre, relation) in AU_DESSUS {
        if projet.is_none() && dite == genre {
            noeud = voisins(db, noeud, Direction::Incoming, relation).first()?.0;
            dite = etiquette(db, noeud)?;
            projet = dit(noeud);
        }
    }
    projet.or_else(|| (dite == "Project").then(|| texte(db, noeud, "id"))?)
}

/// The other ends of what a node holds, or is held by, as a property: the node, the relation, whether it
/// leaves this one.
fn liens_tenus(
    db: &ObrainDB,
    etat: &Etat,
    noeud: NodeId,
    genre: &EntityKind,
    relations: &HashSet<&'static str>,
) -> Vec<(NodeId, &'static str, bool)> {
    let mut liens = Vec::new();
    for tenu in TENUS.iter().filter(|t| relations.contains(t.relation)) {
        let porteur = if tenu.par_le_depart {
            tenu.de
        } else {
            tenu.vers
        };
        let porte = if tenu.par_le_depart {
            tenu.vers
        } else {
            tenu.de
        };
        if genre.label == porteur {
            let nomme = texte(db, noeud, tenu.cle).filter(|nom| !nom.is_empty());
            let autre = nomme.and_then(|nom| noeud_nomme(etat, porte, &nom));
            liens.extend(autre.map(|autre| (autre, tenu.relation, tenu.par_le_depart)));
        }
        if genre.label == porte {
            let porteurs = porteurs_de(db, etat, noeud, porteur, porte).into_iter();
            liens.extend(porteurs.map(|autre| (autre, tenu.relation, !tenu.par_le_depart)));
        }
    }
    liens
}

/// The project, the protocol or the skill that a property names.
fn noeud_nomme(etat: &Etat, etiquette: &str, nom: &str) -> Option<NodeId> {
    let id = || nom.parse::<Uuid>().ok();
    match etiquette {
        "Project" => {
            let id = id().or_else(|| etat.projets.id_du_slug(nom))?;
            etat.projets.noeud_de(id)
        }
        "Protocol" => etat.protocoles.protocoles.get(&id()?).map(|p| p.noeud),
        _ => etat.skills.noeud_de(id()?),
    }
}

/// The nodes of this label that name this one, a project, a protocol or a skill.
fn porteurs_de(
    db: &ObrainDB,
    etat: &Etat,
    noeud: NodeId,
    porteur: &str,
    porte: &str,
) -> Vec<NodeId> {
    let Some(id) = texte(db, noeud, "id").and_then(|id| id.parse::<Uuid>().ok()) else {
        return Vec::new();
    };
    let protocoles = etat.protocoles.protocoles.values();
    match (porteur, porte) {
        ("Plan", _) => {
            let plans = etat.plans.par_id.values();
            let siens = plans.filter(|e| e.plan.project_id == Some(id));
            siens.map(|e| e.noeud).collect()
        }
        ("Milestone", _) => {
            let jalons = etat.releases.jalons_du_projet(id).into_iter();
            jalons.map(|(_, n)| n).collect()
        }
        ("Release", _) => {
            let versions = etat.releases.versions_du_projet(id).into_iter();
            versions.map(|(_, n)| n).collect()
        }
        ("ChatSession", _) => {
            let projet = etat.projets.projet(id).into_iter();
            let siennes = projet.flat_map(|p| etat.chat.du_projet(&p.slug));
            siennes.map(|(_, n)| n).collect()
        }
        ("ProtocolState", _) => {
            let etats = etat.protocoles.etats.values();
            let siens = etats.filter(|e| e.valeur.protocol_id == id);
            siens.map(|e| e.noeud).collect()
        }
        (_, "Project") => {
            let siens = protocoles.filter(|p| p.valeur.project_id == Some(id));
            siens.map(|p| p.noeud).collect()
        }
        _ => {
            let siens = protocoles.filter(|p| p.valeur.skill_id == Some(id));
            siens.map(|p| p.noeud).collect()
        }
    }
}

/// What tells a neighbour from another: its kind, its identifier, how alive it is, and its project when the
/// walk keeps to some.
type Lu = (&'static EntityKind, String, f64, Option<String>);

/// The strongest edges of a node, at most so many: then the most alive neighbour, then the least
/// identifier, then the least relation, then the edge that leaves the node.
fn autour(
    db: &ObrainDB,
    etat: &Etat,
    noeud: NodeId,
    relations: &HashSet<&'static str>,
    params: &NeighborhoodParams,
    projets: Option<&[String]>,
    au_plus: usize,
) -> Vec<Met<NodeId>> {
    let store = db.store();
    let genre = etiquette(db, noeud);
    let Some(genre) = genre.and_then(|dite| kind_for_labels(&[dite])) else {
        return Vec::new();
    };
    // The other end, the relation, whether it leaves this node, its weight.
    let mut liens: Vec<(NodeId, &'static str, bool, f64)> = Vec::new();
    for (sens, sort) in [(Direction::Outgoing, true), (Direction::Incoming, false)] {
        for (autre, arete) in store.edges_from(noeud, sens) {
            let relation = store.edge_type(arete);
            let relation = relation.and_then(|r| relations.get(&*r).copied());
            let Some(relation) = relation.filter(|_| sort || autre != noeud) else {
                continue;
            };
            let lire = |cle: &str| {
                let lu = store.get_edge_property(arete, &PropertyKey::new(cle));
                lu.as_ref().and_then(en_nombre)
            };
            liens.push((autre, relation, sort, edge_weight(relation, lire)));
        }
    }
    // A base that comes from Neo4j has the edge as well as the property.
    let traces: HashSet<(NodeId, &str, bool)> = liens
        .iter()
        .map(|(n, r, sort, _)| (*n, *r, *sort))
        .collect();
    let tenus = liens_tenus(db, etat, noeud, genre, relations).into_iter();
    let tenus = tenus.filter(|lien| !traces.contains(lien));
    liens.extend(tenus.map(|(n, r, sort)| (n, r, sort, 1.0)));
    liens.retain(|(.., poids)| *poids >= params.min_weight);

    let mut lus: HashMap<NodeId, Option<Lu>> = HashMap::new();
    let mut rencontres = Vec::with_capacity(liens.len());
    for (autre, relation, sort, poids) in liens {
        let lu = lus.entry(autre).or_insert_with(|| {
            let n = db.get_node(autre)?;
            let genre = kind_for_labels(&[etiquettes::du_lu(&n)?])?;
            let texte = |cle: &str| n.get_property(cle)?.as_str().map(str::to_string);
            let id = texte("id")
                .or_else(|| texte("path"))
                .or_else(|| texte("hash"))?;
            let vie = ["energy", "pagerank"].into_iter();
            let mut vie = vie.filter_map(|cle| n.get_property(cle).and_then(en_nombre));
            let vie = vie.next().unwrap_or(0.0);
            let projet = projets.and_then(|_| proprietaire(db, autre, &n));
            Some((genre, id, vie, projet))
        });
        let Some((genre, id, vie, projet)) = lu else {
            continue;
        };
        if projets.is_some_and(|p| projet.as_ref().is_none_or(|projet| !p.contains(projet))) {
            continue;
        }
        rencontres.push((
            (poids, *vie, id.clone()),
            (autre, relation, sort, *genre, projet.clone()),
        ));
    }
    rencontres.sort_by(|((p, v, id), a), ((q, w, autre), b)| {
        let par_poids = q.total_cmp(p).then_with(|| w.total_cmp(v));
        let par_nom = par_poids.then_with(|| id.cmp(autre));
        par_nom.then_with(|| (a.1, !a.2).cmp(&(b.1, !b.2)))
    });
    rencontres.truncate(au_plus);
    let dire = |((weight, _, public_id), (to, rel, outgoing, kind, project_id))| {
        let n = db.get_node(to)?;
        Some(Met {
            from: noeud,
            to,
            outgoing,
            rel: String::from(rel),
            weight,
            kind,
            public_id,
            props: proprietes(&n),
            project_id,
            consent: consentement(&n),
        })
    };
    rencontres.into_iter().filter_map(dire).collect()
}

impl ObrainGraphStore {
    /// The walk around an entity: through the nodes of these projects alone, when some are given.
    pub(super) async fn voisinage(
        &self,
        genre: &str,
        id: &str,
        params: &NeighborhoodParams,
        filtre: Option<&ProjectFilter>,
    ) -> Result<Option<ScopedNeighborhood>> {
        let inconnu = || anyhow!("unsupported entity type '{genre}'");
        let genre = entity_kind(genre).ok_or_else(inconnu)?;
        let entite: EntityType = genre.label.parse().map_err(anyhow::Error::msg)?;
        let (id, params) = (id.to_string(), params.clone());
        let projets = filtre.map(|f| f.project_ids.clone());
        let relations: HashSet<&'static str> = rel_types_for(&params.layers).into_iter().collect();
        let essais = match params.layers.contains(&Layer::Neural) {
            true => 0,
            false => ESSAIS,
        };
        self.lire_un_etat_du_graphe(essais, move |interne| {
            let (db, etat) = (&interne.db, lire_l_etat(interne)?);
            let centre = noeud_de(db, &etat, &entite, &id)?;
            let Some((centre, n)) = centre.and_then(|c| Some((c, db.get_node(c)?))) else {
                return Ok(None);
            };
            let dit = ScopedNode {
                node: RawNode::from_props(genre.api, id.clone(), &proprietes(&n)),
                project_id: proprietaire(db, centre, &n),
                consent: consentement(&n),
            };
            let mut marche = Walk::around(centre, genre, dit, &params);
            for saut in 1..=params.depth {
                let au_plus = params.fanout_for_hop(saut);
                let depuis = marche.to_expand().into_iter();
                let rencontres = depuis.flat_map(|noeud| {
                    let projets = projets.as_deref();
                    autour(db, &etat, noeud, &relations, &params, projets, au_plus)
                });
                let rencontres: Vec<Met<NodeId>> = rencontres.collect();
                if rencontres.is_empty() {
                    break;
                }
                marche.hop(rencontres);
            }
            Ok(Some(marche.found()))
        })
        .await
    }
}
