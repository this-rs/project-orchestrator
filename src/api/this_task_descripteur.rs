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
//! # La portée : `filter={"plan": UUID}`, rien d'autre
//!
//! Le REST réel au pin passe par `DescriptorEntity::g_list` → `SurfaceGuard` (droit `List`)
//! → `parse_legacy` (schéma de l'entité) → `EntityFetcher::list_query`. La portée d'une
//! lecture de tâches est UN filtre `plan` égal à un UUID : le descripteur effectif déclare
//! `plan` filtrable `Eq` et rien d'autre. [`extraire_plan`] n'accepte que ce `Eq` ; tout
//! autre filtre, même accepté par le schéma (`id`, `created_at`…), est REFUSÉ avant le store,
//! jamais ignoré en silence.
//!
//! # Le projet vient de l'autorité, jamais du client
//!
//! Aucun champ `project_id` n'existe dans le schéma, et un en-tête ou un paramètre de requête
//! n'est jamais lu. Le projet est celui que [`AutoriteTaches::projet_pour_plan`] atteste pour
//! l'appelant authentifié (la session), après vérification de son droit sur le plan. Le store
//! vérifie ensuite que ce plan appartient à ce projet : un plan d'un autre projet est
//! invisible (404). L'ordre des erreurs de [`lire_requete_typee`] : requête non portée (400),
//! droit manquant (403), plan invisible (404).
//!
//! # Ce qui reste hors de ce module
//!
//! Aucune route, aucune écriture, aucune reconfiguration. L'enveloppe `EntityFetcher` (pont
//! `require_auth` / `Claims` / `AuthContext`, projection JSON) appartient au témoin HTTP et au
//! lot qui montera le module ; elle appelle [`lire_requete_typee`] et ne le duplique pas.

// `ContractError` est le type d'erreur de l'hôte (This, 152 octets) : `parse_legacy`, `check` et
// `ContractError::framework` le rendent tel quel, et le REST le convertit en statut HTTP. Le
// boxer ici n'ajouterait qu'une allocation à la frontière, sans en réduire la taille côté hôte ;
// ces fonctions sont des chemins de refus et de traduction, pas une lecture chaude.
#![allow(clippy::result_large_err)]

use async_trait::async_trait;
use this::descriptor::engine::query::{check, parse_legacy};
use this::descriptor::framework::codes;
use this::descriptor::query::{
    FilterExpr, FilterOp, Page, Query, QuerySchema, SortDir, SortSpec, Untyped,
};
use this::descriptor::{ContractError, ModuleDescriptor};
use uuid::Uuid;

use crate::neo4j::models::TaskNode;
use crate::neo4j::{ChampTri, PlanStore, SensTri, TriTaches};

/// L'entité surchargée.
pub const ENTITE_TACHE: &str = "task";

/// Le seul champ de filtre porté : la référence au plan, `Eq` seulement.
pub const CHAMP_PORTEE: &str = "plan";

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
    // La portée : `plan` est filtrable `Eq`, et rien d'autre (ni `In`, ni plage).
    let portee = task
        .fields
        .iter_mut()
        .find(|f| f.name == CHAMP_PORTEE)
        .ok_or_else(|| format!("champ `{CHAMP_PORTEE}` absent de l'entité `{ENTITE_TACHE}`"))?;
    portee.filterable = vec![FilterOp::Eq];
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

/// L'unique filtre porté : `plan` égal à un UUID non nul, dans un `Cmp` nu (c'est la forme que
/// `parse_filter_json` donne à `{"plan": "<uuid>"}`). Tout le reste est refusé, jamais ignoré :
/// absence de filtre, `And`/`Or`/`Not`, un autre champ, un autre opérateur, une valeur qui n'est
/// pas un UUID (y compris une référence `$context`).
pub fn extraire_plan(filtre: Option<&FilterExpr>) -> Result<Uuid, ContractError> {
    let malforme = |raison: &str| {
        ContractError::framework(codes::QUERY_MALFORMED_FILTER).with_param("reason", raison)
    };
    match filtre {
        None => Err(malforme("un filtre `plan` égal à un UUID est requis")),
        Some(FilterExpr::Cmp { field, op, value }) => {
            if field != CHAMP_PORTEE {
                return Err(ContractError::framework(codes::QUERY_FIELD_NOT_FILTERABLE)
                    .with_param("field", field));
            }
            if *op != FilterOp::Eq {
                return Err(ContractError::framework(codes::QUERY_OP_NOT_ALLOWED)
                    .with_param("field", field)
                    .with_param("op", op.as_str()));
            }
            value
                .as_str()
                .and_then(|texte| Uuid::parse_str(texte).ok())
                .filter(|plan| !plan.is_nil())
                .ok_or_else(|| malforme("`plan` doit être un UUID non nul"))
        }
        Some(_) => Err(malforme(
            "seul un filtre `plan` égal à un UUID est porté ; aucun filtre composé",
        )),
    }
}

/// Le seul appel du store que la lecture fait : un port étroit, pour qu'un témoin compte les
/// appels. Tout `PlanStore` le fournit (`list_plan_tasks_scoped`).
#[async_trait]
pub trait LectureTachesScopee: Send + Sync {
    async fn lire_taches_scopees(
        &self,
        projet: Uuid,
        plan: Uuid,
        tri: TriTaches,
        limite: usize,
        decalage: usize,
    ) -> anyhow::Result<Option<(Vec<TaskNode>, usize)>>;
}

#[async_trait]
impl<T: PlanStore + ?Sized> LectureTachesScopee for T {
    async fn lire_taches_scopees(
        &self,
        projet: Uuid,
        plan: Uuid,
        tri: TriTaches,
        limite: usize,
        decalage: usize,
    ) -> anyhow::Result<Option<(Vec<TaskNode>, usize)>> {
        self.list_plan_tasks_scoped(projet, plan, tri, limite, decalage)
            .await
    }
}

/// L'autorité EXPLICITE : pour l'appelant authentifié du contexte courant, le projet de sa
/// session si — et seulement si — il a le droit de lister les tâches de ce plan. Elle rend
/// `AUTH_FORBIDDEN` (403) sans ce droit. Elle ne lit jamais la requête HTTP : ni en-tête, ni
/// paramètre, ni corps. Aucun service d'autorisation de production n'est déduit d'ici ;
/// l'implémentation est celle de l'hôte (une fixture de droits pour un témoin).
pub trait AutoriteTaches: Send + Sync {
    fn projet_pour_plan(&self, plan: Uuid) -> Result<ProjetAutorise, ContractError>;
}

/// L'erreur d'une lecture scopée gardée : le contrat (refusé AVANT le store) ou le store.
#[derive(Debug)]
pub enum ErreurLecture {
    /// Refus de contrat : requête non portée (400), droit manquant (403), plan invisible
    /// (404). Dans les deux premiers cas le store n'a pas été appelé.
    Contrat(ContractError),
    /// Erreur du store, après validation.
    Store(anyhow::Error),
}

/// Lecture scopée depuis la `Query` TYPÉE de l'hôte (`parse_legacy` pour le REST,
/// `query_from_args` pour GraphQL/gRPC). C'est le corps de `EntityFetcher::list_query` :
/// 1. le schéma (`check`) puis le filtre ([`extraire_plan`]), le tri et la pagination, tous
///    REFUSÉS avant l'autorité et le store ;
/// 2. l'autorité atteste le projet de la session (403 sans droit) ;
/// 3. UN appel scopé du store ; plan hors de ce projet ou absent = 404.
pub async fn lire_requete_typee<S: LectureTachesScopee + ?Sized>(
    store: &S,
    schema: &QuerySchema,
    requete: &Query<Untyped>,
    autorite: &dyn AutoriteTaches,
) -> Result<(Vec<TaskNode>, usize), ErreurLecture> {
    check(schema, requete).map_err(ErreurLecture::Contrat)?;
    let plan = extraire_plan(requete.filter.as_ref()).map_err(ErreurLecture::Contrat)?;
    let tri = tri_depuis_cles(&requete.sort).map_err(ErreurLecture::Contrat)?;
    let (limite, decalage) = pagination(&requete.page).map_err(ErreurLecture::Contrat)?;
    let projet = autorite
        .projet_pour_plan(plan)
        .map_err(ErreurLecture::Contrat)?;
    store
        .lire_taches_scopees(projet.id(), plan, tri, limite, decalage)
        .await
        .map_err(ErreurLecture::Store)?
        .ok_or_else(|| ErreurLecture::Contrat(ContractError::framework(codes::ENTITY_NOT_FOUND)))
}

/// La lecture scopée gardée pour un tri passé en texte (`?sort=` legacy) et un projet DÉJÀ
/// autorisé : le tri est validé par le schéma donné, PUIS le store est appelé. Pas de filtre
/// ici ; le chemin hôte est [`lire_requete_typee`].
pub async fn lire_taches_scoped<S: LectureTachesScopee + ?Sized>(
    store: &S,
    schema: &QuerySchema,
    projet: ProjetAutorise,
    plan_id: Uuid,
    tri: Option<&str>,
    limite: usize,
    decalage: usize,
) -> Result<Option<(Vec<TaskNode>, usize)>, ErreurLecture> {
    let tri = tri_valide(schema, tri).map_err(ErreurLecture::Contrat)?;
    store
        .lire_taches_scopees(projet.id(), plan_id, tri, limite, decalage)
        .await
        .map_err(ErreurLecture::Store)
}
