//! An edge and its properties, written whole.
//!
//! obrain journals an edge and each of its properties as so many records, and a crash keeps a
//! prefix of them. So the whole link goes first on the node it leaves, in one property
//! ([`COMMENCE`]), which is removed last: from there, opening finishes the link ([`achever`]).

use anyhow::Result;
use obrain_common::types::{EdgeId, NodeId, Value};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use serde::{Deserialize, Serialize};

use super::task::ecritures;
use super::vues::aretes_de_type;
use super::{Ecriture, RapportOuverture};

/// The link being written, on the node it leaves.
pub(super) const COMMENCE: &str = "_lien";

#[derive(Serialize, Deserialize)]
struct LienCommence {
    relation: String,
    vers: u64,
    proprietes: Vec<(String, Value)>,
    /// It takes the place of the others of its relation.
    #[serde(default)]
    seul: bool,
}

/// Draws the edge, or takes the one that is there, and gives it these properties.
pub(super) fn tracer(
    w: &mut Ecriture<'_>,
    de: NodeId,
    vers: NodeId,
    relation: &str,
    existante: Option<EdgeId>,
    proprietes: Vec<(&'static str, Value)>,
) -> Result<EdgeId> {
    w.verifier_vivants(&[de, vers], &format!("lien {relation}"))?;
    let commence = serde_json::to_string(&LienCommence {
        relation: relation.to_string(),
        vers: vers.as_u64(),
        proprietes: proprietes
            .iter()
            .map(|(cle, valeur)| (cle.to_string(), valeur.clone()))
            .collect(),
        seul: false,
    })?;
    ecritures(w, |w| {
        w.etape()?;
        w.poser(de, COMMENCE, Value::from(commence));
        let arete = match existante {
            Some(arete) => arete,
            None => {
                w.etape()?;
                w.db.create_edge(de, vers, relation)
            }
        };
        for (cle, valeur) in proprietes {
            w.etape()?;
            w.poser_arete(arete, cle, valeur);
        }
        w.etape()?;
        w.db.remove_node_property(de, COMMENCE);
        Ok(arete)
    })
}

/// Makes this the only edge of its relation that leaves the node.
pub(super) fn remplacer(
    w: &mut Ecriture<'_>,
    de: NodeId,
    vers: NodeId,
    relation: &str,
) -> Result<()> {
    w.verifier_vivants(&[de, vers], &format!("lien {relation}"))?;
    let tenues = aretes_de_type(w.db, de, Direction::Outgoing, relation);
    if matches!(tenues[..], [(seul, _)] if seul == vers) {
        return Ok(());
    }
    let commence = serde_json::to_string(&LienCommence {
        relation: relation.to_string(),
        vers: vers.as_u64(),
        proprietes: Vec::new(),
        seul: true,
    })?;
    ecritures(w, |w| {
        w.etape()?;
        w.poser(de, COMMENCE, Value::from(commence));
        if tenues.iter().all(|(cible, _)| *cible != vers) {
            w.etape()?;
            w.db.create_edge(de, vers, relation);
        }
        for (_, arete) in tenues.iter().filter(|(cible, _)| *cible != vers) {
            w.etape()?;
            w.db.delete_edge(*arete);
        }
        w.etape()?;
        w.db.remove_node_property(de, COMMENCE);
        Ok(())
    })
}

/// At open, before the edges of this node are read: finishes the link that it says is under way.
pub(super) fn achever(db: &ObrainDB, de: NodeId, rapport: &mut RapportOuverture) {
    let commence = db
        .get_node(de)
        .and_then(|n| n.get_property(COMMENCE)?.as_str().map(str::to_string));
    let Some(commence) = commence else {
        return;
    };
    let Ok(lien) = serde_json::from_str::<LienCommence>(&commence) else {
        rapport.en_quarantaine.push(format!(
            "nœud {de:?} : `{COMMENCE}` illisible, le lien commencé reste tel quel"
        ));
        return;
    };
    let vers = NodeId::new(lien.vers);
    if db.get_node(vers).is_some() {
        let tenues = aretes_de_type(db, de, Direction::Outgoing, &lien.relation);
        let deja = tenues.iter().find(|(cible, _)| *cible == vers);
        let arete = match deja {
            Some((_, arete)) => *arete,
            None => db.create_edge(de, vers, &lien.relation),
        };
        for (_, autre) in tenues.iter().filter(|(n, _)| lien.seul && *n != vers) {
            db.delete_edge(*autre);
        }
        for (cle, valeur) in lien.proprietes {
            // hors-poser: a word, a hash or a date, which the WAL recovers
            db.set_edge_property(arete, &cle, valeur);
        }
    }
    db.remove_node_property(de, COMMENCE);
    rapport.mises_a_jour_achevees += 1;
}
