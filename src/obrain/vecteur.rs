//! Vecteurs durables relus dans les index métier d’Obrain.
//!
//! Le WAL du pin courant ne porte pas les coordonnées d’un Vector au premier
//! niveau. Un bloc List journalise ensemble le Vector imbriqué, le modèle et la
//! date, tandis que les deux formats de l’import restent lisibles.

use std::sync::Arc;

use anyhow::{anyhow, bail, Result};
use chrono::Utc;
use obrain_common::types::{ArcStr, NodeId, PropertyKey, Value};
use obrain_core::index::vector::dot_product;
use obrain_engine::ObrainDB;

#[derive(Clone)]
pub(super) struct Embedding {
    pub(super) valeurs: Arc<[f32]>,
    normalisees: Arc<[f32]>,
}

impl Embedding {
    pub(super) fn nouveau(valeurs: Arc<[f32]>) -> Result<Self> {
        let norme_carree: f64 = valeurs.iter().map(|&v| f64::from(v).powi(2)).sum();
        if !norme_carree.is_finite() || norme_carree == 0.0 {
            bail!("le vecteur doit être fini et de norme non nulle");
        }
        // Une accumulation en f64 couvre aussi les coordonnées f32 sous-normales.
        let inverse = norme_carree.sqrt().recip();
        let normalisees = valeurs
            .iter()
            .map(|&v| (f64::from(v) * inverse) as f32)
            .collect();
        Ok(Self {
            valeurs,
            normalisees,
        })
    }

    pub(super) fn score(&self, requete: &Self) -> Option<f64> {
        if self.valeurs.len() != requete.valeurs.len() {
            return None;
        }
        let produit = dot_product(&self.normalisees, &requete.normalisees);
        Some((1.0 + f64::from(produit.clamp(-1.0, 1.0))) * 0.5)
    }

    pub(super) fn bloc(&self, modele: String) -> Value {
        bloc(&self.valeurs, modele)
    }
}

/// Le bloc qui porte ces valeurs, même sans direction.
pub(super) fn bloc(valeurs: &[f32], modele: String) -> Value {
    let champs = vec![
        Value::Vector(valeurs.into()),
        Value::from(modele),
        Value::from(Utc::now().to_rfc3339()),
    ];
    Value::List(champs.into())
}

/// Les valeurs d’un vecteur, et son modèle quand le bloc le dit.
pub(super) type Valeurs = (Arc<[f32]>, Option<ArcStr>);

/// Les valeurs d’un vecteur, lues du bloc de PO ou de la propriété d’un import.
pub(super) fn valeurs(
    cle_bloc: &str,
    importe: &str,
    get: impl Fn(&str) -> Option<Value>,
) -> Result<Option<Valeurs>> {
    match get(cle_bloc) {
        Some(Value::List(champs)) => match champs.as_ref() {
            [Value::Vector(v), Value::String(modele), Value::String(_)] => {
                Ok(Some((v.clone(), Some(modele.clone()))))
            }
            _ => bail!("bloc d'embedding incomplet ou invalide"),
        },
        Some(_) => bail!("type du bloc d'embedding inattendu"),
        None => match get(importe) {
            None => Ok(None),
            Some(Value::Vector(v)) => Ok(Some((v, None))),
            // L’import peut préserver une valeur hors de la précision f32
            // comme une liste. L’adaptateur Neo4j convertit aussi en f32.
            Some(Value::List(v)) => {
                let coordonnee = |x: &Value| match x {
                    Value::Float64(n) => Ok(*n as f32),
                    Value::Int64(n) => Ok(*n as f32),
                    _ => Err(anyhow!("coordonnée non numérique")),
                };
                let v = v.iter().map(coordonnee).collect::<Result<Vec<_>>>()?;
                Ok(Some((v.into(), None)))
            }
            Some(_) => bail!("type du vecteur importé inattendu"),
        },
    }
}

#[derive(Clone)]
pub(super) enum VecteurStocke {
    Absent,
    Present(Embedding),
    Illisible(String),
}

impl VecteurStocke {
    /// Le vecteur d’un nœud, et son modèle.
    pub(super) fn du_noeud(db: &ObrainDB, noeud: NodeId, cle_bloc: &str) -> (Self, Option<ArcStr>) {
        let store = db.store();
        Self::lire(cle_bloc, |cle| {
            store.get_node_property(noeud, &PropertyKey::new(cle))
        })
    }

    /// Le vecteur, quand il y en a un. Un vecteur illisible est un refus, qui nomme ce qui le porte.
    pub(super) fn lu(&self, porteur: impl FnOnce() -> String) -> Result<Option<&Embedding>> {
        match self {
            Self::Absent => Ok(None),
            Self::Present(vecteur) => Ok(Some(vecteur)),
            Self::Illisible(e) => bail!("vecteur illisible, celui de {} : {e}", porteur()),
        }
    }

    pub(super) fn lire(
        cle_bloc: &str,
        get: impl Fn(&str) -> Option<Value>,
    ) -> (Self, Option<ArcStr>) {
        let lu = valeurs(cle_bloc, "embedding", get).and_then(|lu| {
            let lu = lu.map(|(valeurs, modele)| Ok((Embedding::nouveau(valeurs)?, modele)));
            lu.transpose()
        });
        match lu {
            Ok(None) => (Self::Absent, None),
            Ok(Some((vecteur, modele))) => (Self::Present(vecteur), modele),
            Err(e) => (Self::Illisible(e.to_string()), None),
        }
    }
}
