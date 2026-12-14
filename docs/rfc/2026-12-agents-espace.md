# RFC — Agents d'espace : consulter le graphe, garder la cognition dans le graphe, ne remonter que des pointeurs

- Statut : **draft** (note PO de type `rfc`, cycle draft → proposed → accepted → implemented)
- Dépôt de référence : `backend` à `e3aa0c767` (toutes les citations `fichier:ligne` sont relues à ce sha)
- Plan PO : « Agents d'espace — le graphe pense, les personas sont ses zones de pensée, la conversation ne porte que des pointeurs activés »
- Portée de cette PR : conception seule. Aucun code, aucun diagramme `verified` (un diagramme `verified` prouve du code à un sha ; il n'y a pas encore de code à prouver). Le diagramme ci-dessous est la cible, il entrera dans `docs/diagrams/INDEX.yml` avec la PR d'implémentation qu'il décrit.

## 1. Problème

Une conversation qui a besoin de comprendre un projet (ou un coin du workspace) paie aujourd'hui de trois façons :

1. **Elle charge elle-même le contexte.** Mesuré sur le plan « Gouvernance économique du contexte » : 92 % de la dépense est côté entrée, 66–82 % vient de la sortie d'outil. L'enrichissement par tour est plafonné (`turn_enrichment_cap`, `src/chat/composer.rs:247` : 15 % de la fenêtre, borné 5 000–40 000 caractères, défaut 10 000) et découpé en neuf stages parallèles (`build_enrichment_pipeline`, `src/chat/manager.rs:4140`). Ce qui ne tient pas dans le plafond est perdu pour le tour ; ce qui tient est relu à chaque tour.

2. **La cognition faite en route ne survit pas.** L'arbre de raisonnement (`ReasoningTreeEngine::build`, `src/reasoning/engine.rs:166`) vit en cache mémoire 300 s (`src/reasoning/cache.rs`) et n'est écrit dans le graphe **que** sur un retour positif (`persist_reasoning_tree`, `src/neo4j/reasoning.rs:42`, un blob JSON). Un sous-agent rend un **texte libre** coupé à 64 KiB (`MAX_ANSWER_CHARS`, `src/chat/subagents.rs:524`), sans structure, sans prémisses, sans provenance : le parent le relit, l'enfant est fermé, rien n'est réutilisable par la conversation suivante.

3. **Les experts du graphe existent mais ne répondent jamais.** Une persona est un « profil d'expert » (`src/neo4j/models.rs:2976`) avec `model_preference`, `timeout_secs`, `max_cost_usd` ; aucun appelant ne lit ces champs. `PersonaStage` (`src/chat/stages/persona.rs:59`) ne se déclenche que si le message contient un chemin de fichier et n'injecte que le nom et la description (l. 121-130), jamais le `rendered_context`.

La couche épistémique récente (PR #1450) sait déjà tenir une **déduction** à prémisses nommées (`Deduction`, `src/epistemic/model.rs:200` : `statement`, `rule`, `rule_version`, `premises` non vide ; `create_deduction`, `src/neo4j/epistemic.rs:180`, refuse une prémisse absente), une **contradiction** (`CONTRADICTS`) et un **état jamais stocké, toujours recalculé** sur le soutien (`epistemic_standing`, `src/neo4j/epistemic.rs:328`). Mais une déduction n'a ni auteur, ni session, ni agent : seules `Source` et `Ingestion` portent la provenance. Et ses prémisses ne peuvent être que des `Observation` ou des `Deduction`, jamais une note ou une décision du graphe de connaissance.

**Constat de la cartographie** (note PO 5183900c) : les briques existent séparément — activation, arbre, personas, sous-agents, croyances révisables — et rien ne les compose en « consulter un périmètre et recevoir un digest ». Aucun concept voisin (`consult`, `oracle`, `QueryDelegate`, `ask_project`) n'existe dans `src/` ni `docs/`.

## 2. Ce que la demande veut vraiment (et ce qu'elle ne veut pas)

La demande initiale parle d'« espaces d'agents de workspaces et de projets ». Après challenge, le cadre retenu est plus organique :

- **Pas d'agents déclarés.** Un agent de projet configuré à la main est une duplication de la persona, en plus rigide. La **persona émergente** (détectée par communauté Louvain, `detect_personas`, `src/neo4j/persona.rs:1460`) est la voix d'une région du graphe devenue assez cohérente pour parler. Elle naît, se renforce, se divise, s'éteint sans configuration.
- **La cognition reste dans le graphe.** Ce qu'une consultation produit s'écrit comme déductions à prémisses, contradictions et provenance — pas comme un rapport. Le texte n'est qu'une projection.
- **Le contexte principal ne reçoit que des pointeurs activés.** Un digest borné, dépliable à la demande. On ne transporte pas l'explication, on transporte de quoi la retrouver.
- **Plusieurs providers = un désaccord structuré, pas une moyenne.** Un consensus est une déduction qui a survécu à la contradiction. Les dissidences restent visibles.
- **Mono-provider est un cas de premier ordre** (contrainte workspace). Une consultation à une seule voix rend toute sa valeur ; le fan-out est une option mesurée, jamais une condition.
- **La logique est exposée parce qu'elle est le graphe.** Les MCP n'ont pas besoin d'un « explain » greffé : une trace est une traversée.

## 3. Solution proposée

### 3.1 Vocabulaire

| Terme | Définition | Brique existante |
|---|---|---|
| **Périmètre** (`Scope`) | `workspace(slug)` \| `project(id)` \| `persona(id)` | projets, workspaces, `PersonaNode` |
| **Consultation** (`ConsultRun`) | une question posée à un périmètre, avec budget, qui produit une activation, des déductions et un digest | nouveau nœud, lié à la session appelante (`MOTIVATED_BY`) |
| **Voix** | un tour de modèle, en lecture seule, qui délibère sur le sous-graphe activé | session enfant via `launch_subagent` (`src/chat/subagents.rs:659`), type `consult` |
| **Activation** | le sous-graphe atteint depuis la question | `ReasoningTreeEngine::build` (3 phases, `engine.rs:245/351/584`) |
| **Déduction de consultation** | une affirmation d'une voix, à prémisses = nœuds activés, règle = `consult:<voix>`, provenance = la voix | `Deduction` + `DERIVED_FROM` élargi |
| **Digest** | la projection bornée renvoyée au parent : conclusion, affirmations avec leur état, contradictions ouvertes, pointeurs, identifiant de trace | nouveau, structuré, plafonné |
| **Trace** | le `ConsultRun` + son arbre persisté + ses déductions + ses voix + ses coûts, adressable par id | `PersistedReasoningTree` + `ConsultRun` |

### 3.2 Flux d'une consultation

```mermaid
%% cible (pas encore verified) : entrera dans INDEX.yml avec le code qu'il decrit
flowchart TD
  Q["conversation : question sur un perimetre"] --> SCOPE["resoudre le perimetre<br/>persona (find_for_file / KNOWS) > projet > workspace"]
  SCOPE --> ACT["activation : ReasoningTreeEngine::build<br/>graines restreintes au perimetre"]
  ACT --> TREE[("PersistedReasoningTree<br/>ecrit AVANT toute voix")]
  ACT --> BUDGET{"budget : voix max, jetons/voix, temps<br/>defaut 1 voix"}
  BUDGET -->|"1 voix (mono-provider)"| V1["voix : session enfant type consult<br/>lecture seule, pas de delegation"]
  BUDGET -->|"N voix (Auto, pool >= 2, question complexe)"| VN["voix i : routage cognitive_decision"]
  V1 --> DED["Deduction par affirmation<br/>premisses = noeuds actives<br/>PRODUCED_BY voix, MOTIVATED_BY parent"]
  VN --> DED
  DED --> CONTRA["desaccords entre voix<br/>CONTRADICTS, jamais moyennes"]
  CONTRA --> STAND["etat recalcule : epistemic_standing"]
  STAND --> DIG["digest borne : conclusion, affirmations + etat,<br/>contradictions ouvertes, pointeurs, trace_id, cout"]
  DIG --> PARENT["parent : task-notification compacte"]
  DIG --> MCP["MCP reasoning : trace / expand / reason_feedback"]
  MCP --> FB["retour : synapses renforcees (reason_feedback),<br/>persona energy / success_rate"]
```

Étapes, dans l'ordre, avec ce qui est écrit à chaque pas :

1. **Résolution du périmètre.** Si la question cite des fichiers, `find_personas_for_file` (`src/neo4j/persona.rs:904`) propose une persona ; sinon la meilleure persona du projet par recouvrement des graines activées ; à défaut, le projet ; à défaut, le workspace (union de ses projets). Le périmètre choisi et la raison sont écrits sur le `ConsultRun`.
2. **Activation bornée.** `ReasoningTreeEngine::build` avec les graines **restreintes au périmètre** (pour une persona : les nœuds à distance ≤ 1 de ses `KNOWS`). L'arbre est **persisté immédiatement** (pas seulement au feedback) et lié au run : c'est la première moitié de la trace, et c'est ce qui rend la consultation rejouable.
3. **Décision de budget.** Défaut : **une voix**. Fan-out à N voix seulement si (a) la session parente est en Auto avec un pool ≥ 2 (même condition que `take_over_subagent_tool`), (b) la classe de question est complexe, (c) le budget restant le permet. Un budget épuisé **refuse** la consultation avec la raison ; il ne dégrade jamais en silence.
4. **Délibération.** Chaque voix est une session enfant ouverte par `launch_subagent` avec un type `consult` ajouté au registre (`resolve_subagent_type`, `subagents.rs:~140`) : `SessionAccess::ReadOnly`, outils refusés `Edit`, `Write`, `NotebookEdit`, `Bash`, et **pas de délégation** (profondeur 1 déjà imposée). La voix reçoit la question, le sous-graphe activé rendu (pointeurs + extraits bornés) et une consigne de sortie structurée : des affirmations numérotées, chacune citant les pointeurs qu'elle utilise.
5. **Écriture dans le graphe.** Chaque affirmation devient une `Deduction` : `rule = "consult:<provider>/<model>"`, `rule_version` = version du prompt de consultation, `premises` = les nœuds activés cités. Deux relations nouvelles : `PRODUCED_BY → ChatSession` (la voix) et `MOTIVATED_BY → ChatSession` (le parent, relation existante). Entre deux voix, une affirmation incompatible est enregistrée par `CONTRADICTS` (détection : même pointeurs, conclusions opposées — en v1 c'est la voix de synthèse qui la nomme, pas une heuristique).
6. **État et sélection.** `epistemic_standing` recalcule l'état de chaque déduction sur son soutien. Le digest retient en « conclusion » les affirmations `Valid` sans contradiction ouverte ; il **liste** les contradictions ouvertes au lieu de les trancher.
7. **Digest.** Un objet structuré, plafonné (défaut 2 000 caractères rendus, réglable), qui tient : une conclusion, les affirmations retenues avec leur id de déduction et leur nombre de prémisses, les contradictions ouvertes, les pointeurs dépliables (type, id, label, pertinence), le `trace_id`, le coût par voix. Il est rendu dans la `task-notification` du parent (chemin existant, `subagents.rs:997`) et exposé par MCP.
8. **Retour.** `reason_feedback` existant renforce ou cicatrise les synapses de l'arbre (`reason_handlers.rs:222-390`). Nouveau : le même retour met à jour `energy`, `success_rate` et `activation_count` de la persona qui a parlé. C'est ce qui ferme la boucle organique : une persona qui répond juste gagne de l'énergie ; une qui se trompe en perd et finit dormante.

### 3.3 Surface MCP : étendre `reasoning`, pas un 35e méga-outil

Décision : les actions vont sur le méga-outil **`reasoning`** existant. Un nouvel outil ajouterait un schéma à chaque session (à rebours du lot CTX2 « moins de définitions d'outils ») et toucherait toutes les listes de `tool_profile.rs:81`.

| Action | Paramètres | Rend |
|---|---|---|
| `consult` | `question` (req), `scope` (`workspace`/`project`/`persona`), `scope_id`, `max_voices` (défaut 1), `max_chars` (défaut 2 000), `budget_tokens` | `consult_id`, périmètre résolu, `status: launched` — la réponse arrive en `task-notification` comme pour `run_subagent` |
| `consult_status` | `consult_id` | état, voix lancées/terminées, coût courant |
| `trace` | `consult_id` | le run, l'arbre persisté, les déductions avec leur état, les contradictions, les voix (provider/modèle/jetons) |
| `expand` | `entity_type`, `entity_id`, `max_chars` | le contenu d'un pointeur du digest, borné |
| `reason_feedback` (existant) | `tree_id`, `followed_nodes`, `outcome` | inchangé ; propage en plus à la persona |

Ce que l'ajout touche (cartographie §7) : `src/mcp/tools.rs` (schéma, test des 34 outils inchangé), `MEGA_TOOL_ACTIONS` (`handlers.rs:343`) et un arm `try_handle_http`, routes + handlers REST, classification lecture/écriture dans `tool_profile.rs:462` (`consult` écrit ; `trace`, `expand`, `consult_status` lisent) sous peine d'échec de `every_action_of_the_tool_list_is_classified` (`:1525`), référence de prompt `chat/prompt.rs` gardée par `tests/prompt_completeness.rs`, `docs/api/mcp-tools.md`.

### 3.4 Modèle de données (additif)

Nœud **`ConsultRun`** : `id`, `question`, `scope_kind`, `scope_id`, `scope_reason`, `status` (`launched`/`deliberating`/`completed`/`refused`/`failed`), `budget` (voix, jetons, temps), `spent` (par voix), `digest` (JSON borné), `created_at`, `completed_at`.

Relations : `ConsultRun -MOTIVATED_BY-> ChatSession` (parent) ; `ConsultRun -ACTIVATED-> PersistedReasoningTree` ; `ConsultRun -VOICED_BY-> ChatSession` (chaque voix) ; `ConsultRun -CONSULTED-> Persona|Project|Workspace` ; `Deduction -PRODUCED_BY-> ChatSession` ; `Deduction -DERIVED_FROM-> Note|Decision|Observation|Deduction` (élargissement : aujourd'hui `Observation|Deduction` seulement).

Tout est additif : aucun champ existant ne change de sens, aucun `ChatEvent` n'est modifié en v1 (le digest voyage dans la `task-notification` et par REST/MCP), donc pas de fixture `chat-contract` à régénérer.

Contrats de stockage à écrire dans `NoteStore` (`src/neo4j/traits.rs:1747-1776`) : `create_consult_run`, `update_consult_run`, `get_consult_trace`, élargissement de `create_deduction` (prémisses Note/Decision acceptées, provenance `PRODUCED_BY`). **Deux implémentations** à tenir en parité : `Neo4jClient` (`src/neo4j/epistemic.rs`, délégation `impl_graph_store.rs`) et `MockGraphStore` (`src/neo4j/mock.rs:12308+`). `tests/store_conformance.rs` reçoit ses premiers cas épistémiques (il n'en a aucun aujourd'hui).

### 3.5 Garde-fous (durs, même dans un système organique)

- **Lecture seule, sans élargissement.** Une voix ne peut ni écrire du code, ni déléguer, ni dépasser les permissions de la session parente. Le consentement projet du parent s'applique (même chemin que `run_subagent`).
- **Budget explicite, refus explicite.** Voix, jetons par voix, temps. Dépassement = `refused` avec la raison dans le run ; jamais une réponse tronquée présentée comme complète.
- **Pas d'opacité émergente.** Chaque déduction dit sa règle, ses prémisses, sa voix ; chaque run dit pourquoi ce périmètre. Un digest ne contient jamais une affirmation sans id de déduction derrière.
- **Mono-provider d'abord.** N=1 est le défaut et le cas testé en premier ; N>1 est gardé par la même condition que la prise en main du sous-agent (Auto, pool ≥ 2).
- **La trace est écrite avant la réponse.** Arbre persisté à l'étape 2, déductions à l'étape 5, digest à l'étape 7 : un crash entre deux laisse un run `failed` avec ce qui a été fait, pas un trou.

### 3.6 Mesure avant activation par défaut

La consultation n'est **pas** branchée dans le pipeline d'enrichissement en v1 : elle est appelée explicitement (MCP `reasoning consult`, ou par le modèle quand la question le justifie). Elle ne devient une option par défaut que si la mesure le montre.

Grandeurs mesurées, par consultation, dans le run puis agrégées (même esprit que `docs/parity/measurements`) :

- **Contexte évité** : caractères qu'aurait injectés le chemin actuel (arbre de raisonnement rendu + `rendered_context` de la persona + notes/décisions activées) **moins** la taille du digest.
- **Dépense des voix** : jetons entrée/sortie par voix (`chat usage` sur la session enfant), en cache et hors cache.
- **Réutilisation** : nombre de fois où une déduction de consultation est relue (activation) par une conversation ultérieure — c'est la mesure de « cognition conservée ».
- **Justesse** : `reason_feedback` `success`/`partial`/`failure` sur les consultations.

Seuil d'activation par défaut proposé : contexte évité > dépense des voix sur un banc de 20 questions réelles, et réutilisation non nulle à 7 jours. Avant ce résultat, rien n'est activé par défaut.

## 4. Alternatives écartées

| Alternative | Pourquoi non |
|---|---|
| **Agents déclarés par projet/workspace** (configuration explicite) | Duplique la persona en plus rigide ; ne s'adapte pas quand le code bouge ; ajoute une entité à administrer alors que `detect_personas` fait déjà émerger les régions. |
| **Nouveau méga-outil `consult`** | 35e schéma dans chaque session, à rebours de CTX2 ; touche toutes les listes de profils ; `reasoning` est déjà « penser sur le graphe ». |
| **Rendre le texte de la voix tel quel** (comportement `run_subagent`) | 64 KiB de texte libre, aucune prémisse, aucune réutilisation ; c'est exactement le problème. |
| **Voter ou moyenner entre providers** | Efface la dissidence ; un consensus par moyenne n'est pas une déduction qui a survécu à une contradiction. |
| **Stocker le digest comme Note** | Pollue le corpus de notes avec des conclusions sans prémisses ; la Note n'a ni `DERIVED_FROM` ni état recalculé. |
| **Brancher la consultation dans le pipeline d'enrichissement dès v1** | Ajoute un tour de modèle à chaque tour utilisateur sans preuve d'économie ; la mesure doit précéder. |
| **Nouveau `ChatEvent` pour le digest en v1** | Change le contrat filaire (fixtures) pour un gain d'affichage ; la `task-notification` existante suffit, un événement additif pourra venir avec le front. |

## 5. Impact

### Fichiers (implémentation, pas cette PR)

- Nouveau : `src/reasoning/consult.rs` (résolution de périmètre, budget, orchestration des voix, digest), `src/api/consult_handlers.rs`.
- Modifiés : `src/epistemic/model.rs` (provenance de `Deduction`, prémisses élargies), `src/neo4j/epistemic.rs`, `src/neo4j/traits.rs` (NoteStore), `src/neo4j/impl_graph_store.rs`, `src/neo4j/mock.rs`, `src/chat/subagents.rs` (type `consult`), `src/api/reason_handlers.rs`, `src/api/routes.rs`, `src/mcp/tools.rs`, `src/mcp/handlers.rs`, `src/auth/tool_profile.rs`, `src/chat/prompt.rs`, `tests/store_conformance.rs`, `docs/api/mcp-tools.md`.

### Diagrammes (règle du propriétaire unique)

`src/reasoning/**` est **réservé** par l'entrée `planned` `po-skills-reasoning` (`INDEX.yml:401-408`). Une entrée `planned` ne possède rien : un `src/reasoning/consult.rs` nouveau compterait comme orphelin contre le plafond `orphan-ceiling-backend: 450`. La PR d'implémentation doit donc **arbitrer** : soit retirer `src/reasoning/consult*.rs` de la réservation de `po-skills-reasoning` et créer une entrée `verified` `po-consult` (couvrant `src/reasoning/consult*.rs`, `src/api/consult_handlers.rs`), soit livrer `po-skills-reasoning` en `verified` d'un coup. La première option est recommandée : elle est petite et prouvable dans la même PR.

### Couverture

`codecov/patch` à 95 % sans seuil. `neo4j/persona.rs`, `note.rs`, `impl_graph_store.rs` sont exclus nominativement (`docs/COVERAGE_EXCLUSIONS.md`) ; **aucune nouvelle exclusion**. Le mock et les tests de conformité couvrent les contrats ; les handlers sont testés avec le mock comme `rfc_handlers.rs` le fait déjà.

### Rupture

Aucune. Tout est additif ; `reason`/`reason_feedback` gardent leur contrat ; les personas existantes ne changent pas de forme ; une installation sans Auto (un seul provider) a le comportement complet à une voix.

## 6. Plan d'implémentation (esquisse, détaillé par la tâche ESP-3)

1. **Contrats de stockage** : `ConsultRun`, `PRODUCED_BY`, `DERIVED_FROM` élargi, conformité Mock/Neo4j. Rouge-sans/vert-avec sur `store_conformance`.
2. **Type de voix `consult`** dans le registre des sous-agents : lecture seule, outils refusés, pas de délégation. Test de refus.
3. **Orchestration** `consult.rs` : périmètre → activation persistée → budget → voix → déductions → état → digest. Test mono-voix sur le mock ; test de refus de budget ; test « crash entre deux étapes laisse un run `failed` cohérent ».
4. **Surface** REST + MCP (`consult`, `consult_status`, `trace`, `expand`), profils, prompt, doc, diagramme `po-consult`.
5. **Retour** : `reason_feedback` propage à la persona.
6. **Banc de mesure** : 20 questions réelles, contexte évité vs dépense, réutilisation à 7 jours. Décision d'activation par défaut sur chiffres.

Chaque PR passe le portillon des sept portes (critères = tâche ; rouge-sans/vert-avec rejoué ; revue indépendante non ancrée ; contrat/doc ; à jour de main ; CI verte sur le SHA de tête ; fusion en série) ; ouverte en draft, passée en ready par l'orchestrateur seul.

## 7. Questions ouvertes

- **Détection des contradictions entre voix** : en v1, c'est la voix de synthèse (ou la seule voix) qui nomme les désaccords. Une heuristique sur les prémisses partagées viendra si la mesure montre des contradictions manquées.
- **Persona de workspace** : les personas sont aujourd'hui par projet (`project_id: Option<Uuid>`, `None` = globale). Une consultation `workspace` sans persona tombe sur l'union des projets ; faut-il faire émerger des personas inter-projets ? Hors v1.
- **Durée de vie des déductions de consultation** : elles partagent le cycle des croyances (révision, rétractation) ; faut-il un `valid_to` par défaut ? Proposé : non en v1, la mesure de réutilisation dira si elles s'accumulent sans être relues.
