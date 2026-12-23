//! The feature graphs built from the calls of the code, on obrain. The walk is in
//! `code/fonctionnalite.rs`; what it finds is written whole (`contenu.rs`).

use anyhow::{anyhow, bail, Result};
use uuid::Uuid;

use super::contenu::{remplacer, Contenu};
use crate::neo4j::models::{FeatureGraphDetail, FeatureGraphNode};
use crate::obrain::code::{autour_de, Etendue};
use crate::obrain::{Ecriture, ObrainGraphStore};

impl ObrainGraphStore {
    /// Creates a graph of what surrounds its entry function.
    pub(super) async fn construire_un_graphe(
        &self,
        graphe: FeatureGraphNode,
        etendue: Etendue,
    ) -> Result<FeatureGraphDetail> {
        let (id, projet) = (graphe.id, graphe.project_id);
        let entree = graphe.entry_function.clone().unwrap_or_default();
        let trouvees = {
            let entree = entree.clone();
            self.lire_le_graphe_indexe(move |db, etat| {
                Ok(autour_de(db, etat, projet, &entree, &etendue))
            })
            .await?
        };
        if trouvees.is_empty() {
            bail!("No function found matching '{entree}'");
        }
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            Self::creer_le_graphe(w, graphe, &contenu(trouvees)).map(|_| ())
        })
        .await?;
        let detail = self.detail_du_graphe(id).await?;
        detail.ok_or_else(|| anyhow!("Feature graph {id} disappeared after its build"))
    }

    /// Walks again from the entry function of a graph, as far as when it was built: what is found takes
    /// the place of what it included. `None` for a graph that was not built from a function. When there
    /// is no such function any more, the graph stays as it is, and this fails.
    pub(super) async fn reconstruire_un_graphe(
        &self,
        id: Uuid,
    ) -> Result<Option<FeatureGraphDetail>> {
        let trouvees = self
            .lire_le_graphe_indexe(move |db, etat| {
                let e = etat.graphes.par_id.get(&id);
                let g = &e
                    .ok_or_else(|| anyhow!("Feature graph {id} not found"))?
                    .graphe;
                let Some(entree) = &g.entry_function else {
                    return Ok(None);
                };
                let etendue = Etendue {
                    pas: g.build_depth.unwrap_or(2).clamp(1, 5),
                    relations: g.include_relations.clone(),
                    bornee: false,
                    elargie: false,
                };
                let trouvees = autour_de(db, etat, g.project_id, entree, &etendue);
                if trouvees.is_empty() {
                    bail!("No function found matching '{entree}' during refresh");
                }
                Ok(Some(trouvees))
            })
            .await?;
        let Some(trouvees) = trouvees else {
            return Ok(None);
        };
        self.ecrire_le_code(move |w: &mut Ecriture<'_>| {
            let noeud = w.index()?.graphes.noeud_de(id);
            let noeud = noeud
                .ok_or_else(|| anyhow!("Feature graph {id} disappeared before its refresh"))?;
            remplacer(w, noeud, &contenu(trouvees))?;
            Self::dater_le_graphe(w, noeud)
        })
        .await?;
        self.detail_du_graphe(id).await
    }
}

fn contenu(trouvees: Vec<(obrain_common::types::NodeId, &'static str)>) -> Contenu {
    let avec_role = |(noeud, role): (_, &str)| (noeud, role.to_string());
    trouvees.into_iter().map(avec_role).collect()
}
