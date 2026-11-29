//! Exact vector retrieval for notes. Candidate selection uses the note and
//! workspace indexes before scoring, so closer vectors elsewhere cannot hide
//! notes in the requested scope.

use std::collections::HashSet;
use std::sync::Arc;

use super::{lecteur, Ecriture, EntreeNote, IndexNotes, Note, ObrainGraphStore};
use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use obrain_common::types::Value;
use obrain_core::index::vector::dot_product;
use uuid::Uuid;

use crate::neo4j::models::NoteEmbeddingPoint;

// A single journaled property replaces the vector, model and timestamp together.
// A top-level Value::Vector on the pinned Obrain writes a WAL frame without its
// coordinates. A List is a journaled blob, including its nested Vector.
const BLOC: &str = "_po_note_embedding_v1";

#[derive(Clone)]
pub(super) struct EmbeddingNote {
    valeurs: Arc<[f32]>,
    normalisees: Arc<[f32]>,
}

impl EmbeddingNote {
    pub(super) fn nouveau(valeurs: Arc<[f32]>) -> Result<Self> {
        let norme_carree: f64 = valeurs.iter().map(|&v| f64::from(v).powi(2)).sum();
        if !norme_carree.is_finite() || norme_carree == 0.0 {
            bail!("le vecteur d'une note doit être fini et de norme non nulle");
        }
        // Normalize once with a wide accumulator, including subnormal f32s.
        // Keep the original values for get_note_embedding and WAL roundtrips.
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

    fn score(&self, requete: &Self) -> Option<f64> {
        if self.valeurs.len() != requete.valeurs.len() {
            return None;
        }
        let produit = dot_product(&self.normalisees, &requete.normalisees);
        let cosinus = f64::from(produit.clamp(-1.0, 1.0));
        Some((1.0 + cosinus) * 0.5)
    }
}

#[derive(Clone)]
pub(super) enum VecteurNote {
    Absent,
    Present(EmbeddingNote),
    Illisible(String),
}

impl VecteurNote {
    pub(super) fn lire(get: impl Fn(&str) -> Option<Value>) -> Self {
        let valeurs = match get(BLOC) {
            Some(Value::List(champs)) => match champs.as_ref() {
                [Value::Vector(v), Value::String(_), Value::String(_)] => Ok(v.clone()),
                _ => Err(anyhow!("bloc d'embedding incomplet ou invalide")),
            },
            Some(_) => Err(anyhow!("type du bloc d'embedding inattendu")),
            None => match get("embedding") {
                None => return Self::Absent,
                Some(Value::Vector(v)) => Ok(v),
                // The importer preserves values outside the exact f32 range as a
                // list. The Neo4j adapter also converts these to f32 at the boundary.
                Some(Value::List(v)) => v
                    .iter()
                    .map(|x| match x {
                        Value::Float64(n) => Ok(*n as f32),
                        Value::Int64(n) => Ok(*n as f32),
                        _ => Err(anyhow!("coordonnée non numérique")),
                    })
                    .collect::<Result<Vec<_>>>()
                    .map(Arc::from),
                Some(_) => Err(anyhow!("type du vecteur importé inattendu")),
            },
        };
        match valeurs.and_then(EmbeddingNote::nouveau) {
            Ok(v) => Self::Present(v),
            Err(e) => Self::Illisible(e.to_string()),
        }
    }

    fn pour(&self, id: Uuid) -> Result<Option<&EmbeddingNote>> {
        match self {
            Self::Absent => Ok(None),
            Self::Present(v) => Ok(Some(v)),
            Self::Illisible(e) => bail!("embedding de la note {id} illisible : {e}"),
        }
    }
}

impl ObrainGraphStore {
    pub(super) async fn ecrire_embedding_note(
        &self,
        id: Uuid,
        embedding: &[f32],
        modele: &str,
    ) -> Result<()> {
        let valeurs: Arc<[f32]> = embedding.into();
        let modele = modele.to_owned();
        self.ecrire(
            move || EmbeddingNote::nouveau(valeurs).with_context(|| format!("note {id}")),
            move |embedding, w: &mut Ecriture<'_>| {
                let Some(mut entree) = Self::entree_de(w, id)? else {
                    return Ok(());
                };
                let embedding = embedding?;
                let bloc = Value::List(
                    vec![
                        Value::Vector(embedding.valeurs.clone()),
                        Value::from(modele),
                        Value::from(Utc::now().to_rfc3339()),
                    ]
                    .into(),
                );
                w.etape()?;
                w.poser(entree.noeud, BLOC, bloc.clone());
                let relu = lecteur(w.db, entree.noeud).and_then(|get| {
                    if get(BLOC) == Some(bloc) {
                        Ok(())
                    } else {
                        bail!("embedding de la note {id} différent après écriture")
                    }
                });
                w.apres_ecriture(relu)?;
                w.rendre_durable()?;
                entree.vecteur = VecteurNote::Present(embedding);
                w.index_mut()?.notes.publier(entree);
                Ok(())
            },
        )
        .await
    }
}

impl IndexNotes {
    pub(super) fn embedding_note(&self, id: Uuid) -> Result<Option<Vec<f32>>> {
        let Some(entree) = self.par_id.get(&id) else {
            return Ok(None);
        };
        Ok(entree.vecteur.pour(id)?.map(|v| v.valeurs.to_vec()))
    }

    pub(in crate::obrain) fn avec_vecteur_actif(&self, id: Uuid) -> bool {
        self.par_id
            .get(&id)
            .is_some_and(|e| e.statut_vecteur_actif && !matches!(e.vecteur, VecteurNote::Absent))
    }

    /// The visualization's UUID-ordered sample. Like Neo4j, apply the limit
    /// to active notes with an embedding before skipping unreadable values.
    /// Every field comes from the published note index.
    pub(in crate::obrain) fn projeter_vecteurs(
        &self,
        projet: Uuid,
        limit: usize,
    ) -> Vec<NoteEmbeddingPoint> {
        self.par_projet
            .get(&projet)
            .into_iter()
            .flatten()
            .filter_map(|id| self.par_id.get(id))
            .filter(|e| e.statut_vecteur_actif && !matches!(e.vecteur, VecteurNote::Absent))
            .take(limit)
            .filter_map(|e| match &e.vecteur {
                VecteurNote::Present(v) => Some(NoteEmbeddingPoint {
                    id: e.note.id,
                    embedding: v.valeurs.to_vec(),
                    note_type: e.type_projection.clone(),
                    importance: e.importance_projection.as_deref().unwrap_or("medium").into(),
                    energy: e.energie_projection,
                    tags: e.note.tags.clone(),
                    content_preview: e.note.content.chars().take(120).collect(),
                }),
                VecteurNote::Illisible(erreur) => {
                    tracing::warn!(note_id = %e.note.id, %erreur, "Skipping note with unparseable embedding");
                    None
                }
                VecteurNote::Absent => None,
            })
            .collect()
    }

    pub(super) fn chercher_vecteurs(
        &self,
        requete: &EmbeddingNote,
        limit: usize,
        projet: Option<Uuid>,
        projets_espace: Option<&HashSet<Uuid>>,
        seuil: Option<f64>,
    ) -> Result<Vec<(Note, f64)>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let ids: Box<dyn Iterator<Item = &Uuid>> = match (projet, projets_espace) {
            (Some(p), _) => Box::new(self.par_projet.get(&p).into_iter().flatten()),
            (None, Some(projets)) => Box::new(
                projets
                    .iter()
                    .filter_map(|p| self.par_projet.get(p))
                    .flatten()
                    .chain(&self.globales),
            ),
            (None, None) => Box::new(self.par_id.keys()),
        };
        let mut scores: Vec<(&EntreeNote, f64)> = Vec::new();
        for entree in ids.filter_map(|id| self.par_id.get(id)) {
            if !entree.statut_vecteur_actif {
                continue;
            }
            let Some(score) = entree
                .vecteur
                .pour(entree.note.id)?
                .and_then(|v| v.score(requete))
            else {
                continue;
            };
            if seuil.is_some_and(|min| score < min) {
                continue;
            }
            scores.push((entree, score));
        }
        let comparer = |(a, sa): &(&EntreeNote, f64), (b, sb): &(&EntreeNote, f64)| {
            sb.total_cmp(sa).then_with(|| b.note.id.cmp(&a.note.id))
        };
        if limit < scores.len() {
            scores.select_nth_unstable_by(limit, comparer);
            scores.truncate(limit);
        }
        scores.sort_unstable_by(comparer);
        Ok(scores
            .into_iter()
            .map(|(entree, score)| {
                // Apply the knowledge scar after selection, as the Neo4j adapter does.
                let note = &entree.note;
                (note.clone(), score * (1.0 - note.scar_intensity * 0.7))
            })
            .collect())
    }

    pub(super) fn notes_sans_vecteur(
        &self,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<Note>, usize)> {
        if self.en_quarantaine() > 0 {
            bail!("impossible de compter les notes sans embedding : des notes sont en quarantaine");
        }
        let mut notes: Vec<_> = self
            .par_id
            .values()
            .filter(|e| matches!(e.vecteur, VecteurNote::Absent))
            .map(|e| &e.note)
            .collect();
        let total = notes.len();
        notes.sort_unstable_by_key(|n| (n.created_at, n.id));
        Ok((
            notes
                .into_iter()
                .skip(offset)
                .take(limit)
                .cloned()
                .collect(),
            total,
        ))
    }
}
