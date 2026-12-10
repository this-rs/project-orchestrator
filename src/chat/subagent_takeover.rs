//! AUTO-SUB — PO prend en main l'outil de sous-agent d'une conversation Claude Code (moteur
//! historique, le CLI piloté par [`ChatManager`]) EXACTEMENT quand il y a quelque chose à router
//! (décision 0e5a2dbf).
//!
//! Un parent natif route déjà ses appels `Agent` par [`ChatManager::run_subagent`]. Un parent
//! Claude Code garde son `Task`/`Agent` à lui : ses enfants restent sur Claude, et PO les observe
//! par le miroir ([`super::mirror`]). Quand la conversation route (Auto, ou deux modèles cochés
//! ou plus), qu'elle n'est pas épinglée, que le routage cognitif est actif ET qu'au moins
//! [`MIN_ELIGIBLE_ENGINES`] moteurs distincts sont éligibles pour un sous-agent, PO :
//!
//! 1. retire `Task` et `Agent` du CLI (`--disallowedTools`), en GARDANT tout ce qui était déjà
//!    refusé — mesuré sur le CLI 2.1.337 : retirer `Task` fait réapparaître `WebFetch` s'il
//!    n'était refusé que par la liste remplacée ([`apply`] fusionne, ne remplace jamais) ;
//! 2. offre à la place l'action `run_subagent` de son outil `chat` (MCP), qui lance l'enfant en
//!    arrière-plan, routé par le routage Auto existant, et dont le compte rendu revient au
//!    parent en `<task-notification>` ;
//! 3. le dit dans le prompt système ([`super::prompt_sections::subagent_takeover_section`]) :
//!    un outil MCP est différé derrière ToolSearch, et sans le nom exact le modèle essaie
//!    d'abord le `Agent` intégré (refusé).
//!
//! Mono-harness / mono-provider (zéro ou un moteur éligible), conversation épinglée, mode
//! `primary`, routage cognitif éteint, session en lecture seule ou serveur MCP de PO absent :
//! RIEN ne change — l'outil natif reste, le miroir observe. On ne retire jamais l'outil natif
//! sans substitut câblé.

#[allow(unused_imports)]
use crate::neo4j::traits::*;

use super::manager::{ChatManager, PO_MCP_SERVER};
use super::provider::cognitive::{
    self,
    candidates::{self, ModelFacts, Slot},
    signature::{ContextHints, TaskSignature},
    ConversationRoutingMode, ProviderRoutingMode,
};
use super::types::RoutingPoolEntry;
use crate::neo4j::models::ChatSessionNode;

/// Les noms de l'outil de sous-agent du CLI (`Task`, renommé `Agent`) : les deux sont retirés.
pub const TAKEN_OVER_TOOLS: [&str; 2] = ["Task", "Agent"];

/// L'action du méga-outil `chat` qui remplace l'outil retiré.
pub const SUBSTITUTE_ACTION: &str = "run_subagent";

/// Le nombre de moteurs (providers) éligibles distincts à partir duquel il y a un choix à
/// faire. Plusieurs modèles d'un seul provider ne suffisent pas : c'est le cas mono-provider,
/// que le miroir couvre déjà sans saut inutile (décision 0e5a2dbf, révision mono).
pub const MIN_ELIGIBLE_ENGINES: usize = 2;

/// Le nom sous lequel le modèle voit le substitut : `mcp__<serveur>__chat`.
pub fn substitute_tool_name() -> String {
    format!("mcp__{PO_MCP_SERVER}__chat")
}

/// Ce que la décision lit d'une conversation : les mêmes faits que
/// [`ChatManager::run_subagent`] lit de son parent.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TakeoverFacts {
    /// Le mode du menu de la conversation.
    pub routing_mode: Option<ConversationRoutingMode>,
    /// Les modèles cochés (vide ou absent : aucun).
    pub routing_pool: Option<Vec<RoutingPoolEntry>>,
    /// `request` : un provider imposé (épinglé).
    pub routed_by: Option<String>,
    /// Un modèle épinglé à la main (`pin_session_model`).
    pub hand_pinned: bool,
    /// Le projet de la conversation (consentements des instances).
    pub project_slug: Option<String>,
    /// La personne à qui elle appartient (sa liste Auto, AUTO-L).
    pub owner: Option<String>,
}

impl TakeoverFacts {
    /// Les faits d'une conversation enregistrée (reprise, relais) : lus comme
    /// [`ChatManager::run_subagent`] les lit de son parent.
    pub fn of_node(node: &ChatSessionNode, hand_pinned: bool) -> Self {
        Self {
            routing_mode: node
                .routing_mode
                .as_deref()
                .and_then(|m| serde_json::from_value(serde_json::Value::String(m.into())).ok()),
            routing_pool: node
                .routing_pool
                .as_deref()
                .and_then(|json| serde_json::from_str(json).ok()),
            routed_by: node.routed_by.clone(),
            hand_pinned,
            project_slug: node.project_slug.clone(),
            owner: node.owner.clone(),
        }
    }

    fn ticked(&self) -> Option<&[RoutingPoolEntry]> {
        self.routing_pool.as_deref().filter(|p| !p.is_empty())
    }

    fn pool_len(&self) -> usize {
        self.ticked().map_or(0, <[_]>::len)
    }

    /// La conversation route (Auto, ou deux modèles cochés ou plus).
    pub fn routes(&self) -> bool {
        cognitive::conversation_routes(self.routing_mode, self.pool_len())
    }

    /// Son moteur est épinglé (provider imposé, un seul modèle coché, épinglage à la main).
    pub fn pinned(&self) -> bool {
        cognitive::engine_is_pinned(self.routed_by.as_deref(), self.pool_len(), self.hand_pinned)
    }
}

/// Le nombre de providers DISTINCTS qui ont au moins un modèle éligible pour un sous-agent :
/// les cochés seuls quand il y en a, sinon tout le pool ; filtrés par le même filtre que la
/// décision d'ouverture ([`candidates::apply`], slot automatique).
pub fn eligible_engines(
    pool: &[ModelFacts],
    ticked: Option<&[RoutingPoolEntry]>,
    signature: &TaskSignature,
) -> usize {
    let kept: Vec<ModelFacts> = match ticked {
        Some(ticked) => pool
            .iter()
            .filter(|f| {
                ticked
                    .iter()
                    .any(|e| e.provider == f.provider_id && e.model == f.model)
            })
            .cloned()
            .collect(),
        None => pool.to_vec(),
    };
    let Some(filtered) = candidates::apply(Slot::Automatic, signature, &kept) else {
        return 0;
    };
    let mut engines: Vec<&str> = filtered
        .eligible
        .iter()
        .map(|f| f.provider_id.as_str())
        .collect();
    engines.sort_unstable();
    engines.dedup();
    engines.len()
}

/// La signature d'un sous-agent sans type ni prompt connus : celle que la décision d'ouverture
/// de l'enfant prendrait au plus large (outils requis).
pub fn subagent_signature(project_slug: Option<&str>) -> TaskSignature {
    TaskSignature::from_subagent(None, "", project_slug, ContextHints::default())
}

/// La décision : la conversation route, n'est pas épinglée, le routage cognitif est actif
/// ([`cognitive::take_over_subagent_tool`]), il y a au moins [`MIN_ELIGIBLE_ENGINES`] moteurs
/// éligibles, et le substitut est câblé (`po_wired`). Faux dans tout autre cas.
pub fn takes_over(
    facts: &TakeoverFacts,
    cognitive_active: bool,
    eligible_engines: usize,
    po_wired: bool,
) -> bool {
    po_wired
        && eligible_engines >= MIN_ELIGIBLE_ENGINES
        && cognitive::take_over_subagent_tool(facts.routes(), facts.pinned(), cognitive_active)
}

/// Applique la prise en main aux options du CLI : `Task` et `Agent` ajoutés aux outils refusés,
/// TOUT ce qui l'était déjà gardé. Ne fait rien — et rend `false` — quand le serveur MCP de PO
/// n'est pas dans les options : on ne retire jamais l'outil natif sans le substitut.
pub fn apply(options: &mut nexus_claude::ClaudeCodeOptions) -> bool {
    if !options.mcp_servers.contains_key(PO_MCP_SERVER) {
        return false;
    }
    for tool in TAKEN_OVER_TOOLS {
        if !options.disallowed_tools.iter().any(|t| t == tool) {
            options.disallowed_tools.push(tool.to_owned());
        }
    }
    true
}

impl ChatManager {
    /// Le serveur MCP de PO pourra-t-il joindre le moteur depuis une session de ce serveur ?
    /// Mode serveur : une URL de bouclage ; mode natif : le canal privé (sans lui, aucun
    /// point d'accès n'est remis, voir `po_mcp_env`). La vérité finale reste [`apply`], qui
    /// lit les options construites.
    pub(crate) fn po_mcp_reachable(&self) -> bool {
        self.mcp_http_url().is_some() || self.mcp_transport.authority().is_some()
    }

    /// Décide si une session Claude Code (moteur historique) de ces faits voit son outil de
    /// sous-agent pris en main ([module](self)). Calculé une fois par construction de session :
    /// création, reprise, relais vers Claude Code. Ne mesure rien (aucune sonde) : le pool connu,
    /// la liste Auto de la personne, le filtre de la décision.
    pub(crate) async fn claude_code_takes_over(
        &self,
        facts: &TakeoverFacts,
        access: super::provider::policy::SessionAccess,
    ) -> bool {
        let cognitive_active = self.cognitive_routing.is_some();
        // Rien à compter quand le reste dit déjà non : ni pool construit, ni graphe lu.
        if access != super::provider::policy::SessionAccess::Normal
            || !self.po_mcp_reachable()
            || !cognitive::take_over_subagent_tool(facts.routes(), facts.pinned(), cognitive_active)
        {
            return false;
        }
        let project = facts.project_slug.as_deref();
        let signature = subagent_signature(project);
        let mut pool = self.routing_pool_known(project).await;
        // AUTO-L : une conversation Auto sans modèles cochés choisit dans la liste de sa
        // personne, quand cette liste peut servir — exactement comme la décision d'ouverture.
        if facts.ticked().is_none()
            && facts.routing_mode.map(ConversationRoutingMode::pilot_mode)
                == Some(ProviderRoutingMode::Full)
        {
            if let Some(owner) = facts.owner.as_deref() {
                if let Ok(Some(list)) =
                    cognitive::auto_models::load(self.graph.as_ref(), owner).await
                {
                    cognitive::auto_models::restrict(&mut pool, &list, &signature);
                }
            }
        }
        let engines = eligible_engines(&pool, facts.ticked(), &signature);
        let decided = takes_over(facts, cognitive_active, engines, true);
        tracing::debug!(
            engines,
            routes = facts.routes(),
            pinned = facts.pinned(),
            decided,
            "claude code sub-agent tool takeover"
        );
        decided
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts_of(provider: &str, model: &str, healthy: bool) -> ModelFacts {
        ModelFacts {
            provider_id: provider.into(),
            model: model.into(),
            supports_tools: true,
            supports_images: false,
            images_source: nexus_claude::agent::ImageSupportSource::Configured,
            context_window: Some(200_000),
            window_unknown: None,
            price: None,
            cost_basis: nexus_claude::agent::CostBasis::Free,
            healthy: Some(healthy),
            allowed_for_project: true,
            sandboxed: false,
            quota_exhausted: None,
            quota_utilization: None,
        }
    }

    fn entry(provider: &str, model: &str) -> RoutingPoolEntry {
        RoutingPoolEntry {
            provider: provider.into(),
            model: model.into(),
        }
    }

    fn auto() -> TakeoverFacts {
        TakeoverFacts {
            routing_mode: Some(ConversationRoutingMode::Full),
            ..Default::default()
        }
    }

    fn sig() -> TaskSignature {
        subagent_signature(None)
    }

    #[test]
    fn two_eligible_engines_in_auto_take_the_tool_over() {
        let pool = [
            facts_of("claude-code", "claude-opus", true),
            facts_of("codex", "gpt-5", true),
        ];
        let engines = eligible_engines(&pool, None, &sig());
        assert_eq!(engines, 2);
        assert!(takes_over(&auto(), true, engines, true));
    }

    #[test]
    fn one_engine_with_many_models_is_mono_and_keeps_the_native_tool() {
        // Mono-provider: three Claude models, one engine — nothing to route across engines.
        let pool = [
            facts_of("claude-code", "claude-opus", true),
            facts_of("claude-code", "claude-sonnet", true),
            facts_of("claude-code", "claude-haiku", true),
        ];
        let engines = eligible_engines(&pool, None, &sig());
        assert_eq!(engines, 1);
        assert!(!takes_over(&auto(), true, engines, true));
        // And zero eligible (every other engine down) never takes it over either.
        let down = [
            facts_of("claude-code", "claude-opus", true),
            facts_of("codex", "gpt-5", false),
        ];
        assert_eq!(eligible_engines(&down, None, &sig()), 1);
        assert!(!takes_over(&auto(), true, 0, true));
    }

    #[test]
    fn ticked_models_are_the_only_candidates_counted() {
        let pool = [
            facts_of("claude-code", "claude-opus", true),
            facts_of("claude-code", "claude-sonnet", true),
            facts_of("codex", "gpt-5", true),
        ];
        let same_engine = [
            entry("claude-code", "claude-opus"),
            entry("claude-code", "claude-sonnet"),
        ];
        assert_eq!(eligible_engines(&pool, Some(&same_engine), &sig()), 1);
        let across = [entry("claude-code", "claude-opus"), entry("codex", "gpt-5")];
        assert_eq!(eligible_engines(&pool, Some(&across), &sig()), 2);
        let pooled = TakeoverFacts {
            routing_pool: Some(across.to_vec()),
            ..Default::default()
        };
        assert!(takes_over(&pooled, true, 2, true));
    }

    #[test]
    fn a_pinned_conversation_never_loses_its_tool() {
        let by_request = TakeoverFacts {
            routed_by: Some("request".into()),
            ..auto()
        };
        assert!(!takes_over(&by_request, true, 3, true));
        let by_hand = TakeoverFacts {
            hand_pinned: true,
            ..auto()
        };
        assert!(!takes_over(&by_hand, true, 3, true));
        let single_tick = TakeoverFacts {
            routing_mode: None,
            routing_pool: Some(vec![entry("codex", "gpt-5")]),
            ..Default::default()
        };
        assert!(!takes_over(&single_tick, true, 3, true));
    }

    #[test]
    fn primary_mode_cognitive_off_or_no_po_wiring_keep_the_native_tool() {
        let primary = TakeoverFacts {
            routing_mode: Some(ConversationRoutingMode::Primary),
            ..Default::default()
        };
        assert!(!takes_over(&primary, true, 3, true));
        assert!(!takes_over(&TakeoverFacts::default(), true, 3, true));
        assert!(
            !takes_over(&auto(), false, 3, true),
            "cognitive routing off"
        );
        assert!(!takes_over(&auto(), true, 3, false), "PO MCP not wired");
    }

    #[test]
    fn the_facts_of_a_stored_conversation_are_read_like_run_subagent_reads_its_parent() {
        let mut node = ChatSessionNode {
            file_scope_lifted: false,
            mirror_of: None,
            routing_pool: None,
            routing_mode: None,
            id: uuid::Uuid::new_v4(),
            cli_session_id: None,
            project_slug: None,
            workspace_slug: None,
            cwd: "/tmp".to_string(),
            title: None,
            model: "model".to_string(),
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
            message_count: 0,
            total_cost_usd: None,
            conversation_id: None,
            preview: None,
            permission_mode: None,
            add_dirs: None,
            spawned_by: None,
            provider_id: Some("claude-code".into()),
            routed_by: None,
            capabilities: None,
            engine: None,
            resume_token: None,
            execution_place: Default::default(),
            project_inferred: false,
            access: Default::default(),
            owner: None,
        };
        node.routing_mode = Some("full".into());
        node.routing_pool = None;
        node.routed_by = Some("auto".into());
        node.project_slug = Some("p".into());
        node.owner = Some("u1".into());
        let facts = TakeoverFacts::of_node(&node, false);
        assert_eq!(facts.routing_mode, Some(ConversationRoutingMode::Full));
        assert!(facts.routes() && !facts.pinned());
        assert_eq!(facts.owner.as_deref(), Some("u1"));
        assert!(takes_over(&facts, true, 2, true));
        // The same node pinned by hand (resume reads `model_is_pinned`): not taken over.
        assert!(!takes_over(
            &TakeoverFacts::of_node(&node, true),
            true,
            2,
            true
        ));
        // A pool stored as JSON is read back as the ticked models.
        node.routing_mode = None;
        node.routing_pool =
            Some(serde_json::to_string(&[entry("claude-code", "o"), entry("codex", "g")]).unwrap());
        let pooled = TakeoverFacts::of_node(&node, false);
        assert!(pooled.routes() && !pooled.pinned());
        node.routed_by = Some("request".into());
        node.routing_pool = Some(serde_json::to_string(&[entry("codex", "g")]).unwrap());
        assert!(!takes_over(
            &TakeoverFacts::of_node(&node, false),
            true,
            2,
            true
        ));
    }

    fn options_with(po: bool, disallowed: &[&str]) -> nexus_claude::ClaudeCodeOptions {
        let mut options = nexus_claude::ClaudeCodeOptions::default();
        if po {
            options.mcp_servers.insert(
                PO_MCP_SERVER.to_owned(),
                nexus_claude::McpServerConfig::Stdio {
                    command: "/po/mcp_server".into(),
                    args: None,
                    env: None,
                },
            );
        }
        options.disallowed_tools = disallowed.iter().map(|s| (*s).to_owned()).collect();
        options
    }

    #[test]
    fn takeover_adds_task_and_agent_and_keeps_what_was_already_refused() {
        let mut options = options_with(true, &["WebFetch", "Bash(rm:*)"]);
        assert!(apply(&mut options));
        assert_eq!(
            options.disallowed_tools,
            vec!["WebFetch", "Bash(rm:*)", "Task", "Agent"],
            "WebFetch must stay refused (measured on CLI 2.1.337)"
        );
        // Applied twice (a reopen loop): no duplicate.
        assert!(apply(&mut options));
        assert_eq!(options.disallowed_tools.len(), 4);
    }

    #[test]
    fn no_substitute_wired_no_takeover() {
        let mut options = options_with(false, &["WebFetch"]);
        assert!(!apply(&mut options));
        assert_eq!(options.disallowed_tools, vec!["WebFetch"]);
    }

    #[test]
    fn a_client_cannot_claim_the_server_owned_auto_subagent_path() {
        let request: super::super::types::ChatRequest = serde_json::from_value(
            serde_json::json!({"message": "task", "cwd": "/tmp", "route_auto": true}),
        )
        .unwrap();
        assert!(
            !request.route_auto,
            "the trusted routing marker is serde-skipped"
        );
    }

    #[test]
    fn the_substitute_is_named_after_the_po_server() {
        assert_eq!(
            substitute_tool_name(),
            "mcp__project-orchestrator__chat".to_string()
        );
    }
}
