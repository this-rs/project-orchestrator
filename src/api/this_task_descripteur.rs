//! T02 — le descripteur EFFECTIF de l'entité `task` monté par PO, et la validation du tri
//! avant tout accès au store.
//!
//! # Contrat catalogue / hôte
//!
//! Une seule valeur, [`descripteur_effectif`], sert à la fois :
//! * au **catalogue** (le descripteur que This publie quand PO enregistre le module) ;
//! * au **QuerySchema** de l'hôte ([`schema_task`]), qui valide `sort` / `filter` avant
//!   l'appel au store.
//!
//! Le catalogue et la validation ne peuvent donc pas diverger : un champ refusé par l'hôte est
//! publié comme non triable / non filtrable, et inversement.
//!
//! # La surcharge
//!
//! `name` est un champ de base hérité de `Data` (triable, filtrable `Eq`/`Contains`/
//! `StartsWith`). Aucun modèle, écrivain ni projection `Task` de PO ne le porte, et `title`
//! (le label du module) n'en est pas un alias. Le descripteur effectif le surcharge par
//! `EntityDesc::field_or_overlay_mut("name")` : `sortable = false`, `filterable` vidé. Ni
//! alias, ni nouveau champ de stockage : la surcharge ne change que ce que l'hôte accepte.
//!
//! # Ce qui reste hors de ce module
//!
//! L'exécution de la portée, du tri et de la pagination dans le moteur (spécialisation
//! éventuelle de `EntityFetcher::list_query`) se compose séparément ; ce module ne fait que
//! valider et traduire le tri en [`TriTaches`].

use this::descriptor::engine::query::{check, parse_legacy};
use this::descriptor::framework::codes;
use this::descriptor::query::{Page, Query, QuerySchema, SortDir, SortSpec, Untyped};
use this::descriptor::{ContractError, ModuleDescriptor};
use uuid::Uuid;

use crate::neo4j::models::TaskNode;
use crate::neo4j::{ChampTri, PlanStore, SensTri, TriTaches};

/// L'entité surchargée.
pub const ENTITE_TACHE: &str = "task";

/// Champs hérités de `Data` qu'aucun modèle, écrivain ni projection `Task` de PO ne porte :
/// non triables et non filtrables dans le descripteur effectif.
pub const HERITES_NON_PORTES: &[&str] = &["name"];

/// Applique la surcharge à un descripteur de module (en place).
pub fn surcharger_task(desc: &mut ModuleDescriptor) -> Result<(), String> {
    let task = desc
        .entities
        .iter_mut()
        .find(|e| e.name == ENTITE_TACHE)
        .ok_or_else(|| format!("entité `{ENTITE_TACHE}` absente du descripteur"))?;
    for nom in HERITES_NON_PORTES {
        let champ = task
            .field_or_overlay_mut(nom)
            .ok_or_else(|| format!("champ hérité `{nom}` absent ou non surchargeable"))?;
        champ.sortable = false;
        champ.filterable.clear();
    }
    Ok(())
}

/// Le descripteur effectif : le manifeste du module relu par le vrai descripteur, puis
/// surchargé. C'est CETTE valeur que le catalogue publie et dont l'hôte dérive son schéma.
pub fn descripteur_effectif(manifeste_json: &str) -> Result<ModuleDescriptor, String> {
    let mut d = ModuleDescriptor::from_json(manifeste_json)
        .map_err(|e| format!("manifeste refusé : {}", e.code.as_str()))?;
    surcharger_task(&mut d)?;
    Ok(d)
}

/// Le QuerySchema de `task`, dérivé du descripteur donné (effectif en production).
pub fn schema_task(desc: &ModuleDescriptor) -> Result<QuerySchema, String> {
    desc.entity(ENTITE_TACHE)
        .map(QuerySchema::for_entity)
        .ok_or_else(|| format!("entité `{ENTITE_TACHE}` absente du descripteur"))
}

/// Projet dont l'accès a été VÉRIFIÉ contre la session authentifiée. Seul [`autoriser`] le
/// construit : le champ est privé, donc une lecture scopée ne peut pas recevoir un UUID brut
/// fourni par une requête.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProjetAutorise(Uuid);

impl ProjetAutorise {
    pub fn id(self) -> Uuid {
        self.0
    }
}

/// Garde d'accès, à appeler AVANT toute lecture. `accessibles` vient de la session
/// authentifiée (l'appelant HTTP le fournit, jamais la requête). Un projet hors de cette liste
/// est refusé comme s'il n'existait pas (`this.entity.not_found`) : pas de fuite d'existence.
pub fn autoriser(accessibles: &[Uuid], demande: Uuid) -> Result<ProjetAutorise, ContractError> {
    if accessibles.contains(&demande) {
        Ok(ProjetAutorise(demande))
    } else {
        Err(ContractError::framework(codes::ENTITY_NOT_FOUND))
    }
}

/// Traduit les clés de tri TYPÉES de l'hôte en [`TriTaches`]. Un champ hors des quatre
/// portés est refusé du code du QuerySchema, jamais ignoré. Vide = ordre historique PO.
pub fn tri_depuis_cles(cles: &[SortSpec]) -> Result<TriTaches, ContractError> {
    let mut out = Vec::with_capacity(cles.len());
    for s in cles {
        let champ = match s.field.as_str() {
            "priority" => ChampTri::Priorite,
            "due_date" => ChampTri::DateEcheance,
            "created_at" => ChampTri::CreeLe,
            "updated_at" => ChampTri::MisAJourLe,
            autre => {
                return Err(ContractError::framework(codes::QUERY_FIELD_NOT_SORTABLE)
                    .with_param("field", autre))
            }
        };
        let sens = match s.dir {
            SortDir::Asc => SensTri::Asc,
            SortDir::Desc => SensTri::Desc,
        };
        out.push((champ, sens));
    }
    Ok(TriTaches { cles: out })
}

/// Tri (`?sort=` legacy) validé par le QuerySchema, puis traduit en [`TriTaches`].
pub fn tri_valide(schema: &QuerySchema, tri: Option<&str>) -> Result<TriTaches, ContractError> {
    // Seul `sort` est évalué ici : page 1 et limite 1 restent dans les bornes du schéma.
    let q = parse_legacy(schema, None, tri, 1, 1)?;
    tri_depuis_cles(&q.sort)
}

/// Pagination d'une requête typée de l'hôte, en `(limite, décalage)`. Un curseur (`after`)
/// non numérique, ou une page 0, est refusé avant le store.
pub fn pagination(page: &Page) -> Result<(usize, usize), ContractError> {
    match page {
        Page::Cursor { after, limit } => {
            let decalage = match after {
                None => 0,
                Some(s) => s
                    .parse::<usize>()
                    .map_err(|_| ContractError::framework(codes::QUERY_PAGE_OUT_OF_RANGE))?,
            };
            Ok((*limit as usize, decalage))
        }
        Page::Offset { page, limit } => {
            if *page == 0 {
                return Err(ContractError::framework(codes::QUERY_PAGE_OUT_OF_RANGE));
            }
            let decalage = (*page as usize - 1).saturating_mul(*limit as usize);
            Ok((*limit as usize, decalage))
        }
    }
}

/// Lecture scopée depuis la `Query` TYPÉE que l'hôte a construite (`query_from_args`). C'est
/// le chemin de `EntityFetcher::list_query` : le schéma est revérifié ici (`check`) avant
/// toute traduction, puis le store est appelé. Un refus ne touche jamais le store.
/// `None` = portée invisible.
pub async fn lire_requete_typee(
    store: &dyn PlanStore,
    schema: &QuerySchema,
    requete: &Query<Untyped>,
    projet: ProjetAutorise,
    plan_id: Uuid,
) -> Result<Option<(Vec<TaskNode>, usize)>, ErreurLecture> {
    check(schema, requete).map_err(ErreurLecture::Contrat)?;
    let tri = tri_depuis_cles(&requete.sort).map_err(ErreurLecture::Contrat)?;
    let (limite, decalage) = pagination(&requete.page).map_err(ErreurLecture::Contrat)?;
    store
        .list_plan_tasks_scoped(projet.id(), plan_id, tri, limite, decalage)
        .await
        .map_err(ErreurLecture::Store)
}

/// L'erreur d'une lecture scopée gardée : le contrat (refusé AVANT le store) ou le store.
#[derive(Debug)]
pub enum ErreurLecture {
    /// Refus du QuerySchema : le store n'a pas été appelé.
    Contrat(ContractError),
    /// Erreur du store, après validation.
    Store(anyhow::Error),
}

/// La lecture scopée gardée : le tri est validé par le schéma donné, PUIS le store est appelé.
/// Un tri refusé rend [`ErreurLecture::Contrat`] sans aucun accès au store.
pub async fn lire_taches_scoped(
    store: &dyn PlanStore,
    schema: &QuerySchema,
    projet: ProjetAutorise,
    plan_id: Uuid,
    tri: Option<&str>,
    limite: usize,
    decalage: usize,
) -> Result<Option<(Vec<TaskNode>, usize)>, ErreurLecture> {
    let tri = tri_valide(schema, tri).map_err(ErreurLecture::Contrat)?;
    store
        .list_plan_tasks_scoped(projet.id(), plan_id, tri, limite, decalage)
        .await
        .map_err(ErreurLecture::Store)
}
