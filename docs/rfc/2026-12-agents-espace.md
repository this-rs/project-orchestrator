# RFC — Agents d'espace : consulter le graphe, garder la cognition dans le graphe, ne remonter que des pointeurs

- Statut : **draft** (note PO de type `rfc`, cycle draft → proposed → accepted → implemented)
- Dépôt de référence : `backend` à `e3aa0c767` (toutes les citations `fichier:ligne` sont relues à ce sha)
- Plan PO : « Agents d'espace — le graphe pense, les personas sont ses zones de pensée, la conversation ne porte que des pointeurs activés »
- Portée de cette PR : conception seule. Aucun code, aucun diagramme `verified` (un diagramme `verified` prouve du code à un sha ; il n'y a pas encore de code à prouver). Le diagramme ci-dessous est la cible, il entrera dans `docs/diagrams/INDEX.yml` avec la PR d'implémentation qu'il décrit.

## 1. Problème

Une conversation qui a besoin de comprendre un projet (ou un coin du workspace) paie aujourd'hui de trois façons :

1. **Elle charge elle-même le contexte.** Mesuré sur le plan « Gouvernance économique du contexte » : 92 % de la dépense est côté entrée, 66–82 % vient de la sortie d'outil. L'enrichissement par tour est plafonné (`turn_enrichment_cap`, `src/chat/composer.rs:247` : 15 % de la fenêtre, borné 5 000–40 000 caractères, défaut 10 000) et découpé en stages parallèles, huit inconditionnels plus `McpFederationStage` sous condition (`build_enrichment_pipeline`, `src/chat/manager.rs:4140`). Ce qui ne tient pas dans le plafond est perdu pour le tour ; ce qui tient est relu à chaque tour.

2. **La cognition faite en route ne survit pas.** L'arbre de raisonnement (`ReasoningTreeEngine::build`, `src/reasoning/engine.rs:166`) vit en cache mémoire 300 s (`src/reasoning/cache.rs`) et n'est écrit dans le graphe que sur un retour positif ou, par corrélation temporelle, quand une note est créée dans les 60 s qui suivent (`src/api/note_handlers.rs:612-624`, lien `REASONING_FOR → Note`) ; dans les deux cas par `persist_reasoning_tree` (`src/neo4j/reasoning.rs:42`, un blob JSON) et jamais à la construction. Un sous-agent rend un **texte libre** coupé à 64 KiB (`MAX_ANSWER_CHARS`, `src/chat/subagents.rs:524`), sans structure, sans prémisses, sans provenance : le parent le relit, l'enfant est fermé, rien n'est réutilisable par la conversation suivante.

3. **Les experts du graphe existent mais ne répondent jamais.** Une persona est un « profil d'expert » (`src/neo4j/models.rs:2976`) avec `model_preference`, `timeout_secs`, `max_cost_usd` ; aucun appelant ne lit ces champs. `PersonaStage` (`src/chat/stages/persona.rs:59`) ne se déclenche que si le message contient un chemin de fichier et n'injecte que le nom et la description (l. 121-130). Le `rendered_context` n'est pas un champ de `PersonaNode` : c'est un DTO calculé à la demande par `activate_persona` (`src/api/persona_handlers.rs`), non borné, que le chat n'injecte jamais.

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
| **Déduction de consultation** | une affirmation d'une voix, à prémisses = des `Observation` (une par nœud activé cité), règle = `consult:<voix>`, provenance = la voix | `Deduction` + `Observation` existantes, `DERIVED_FROM` inchangé |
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
  BUDGET -->|"N voix (route + non epingle + routage actif, places libres, question complexe)"| VN["voix i : routage cognitive_decision"]
  V1 --> SINK["puits de completion du ConsultRun<br/>reponse brute interceptee, un seul reveil du parent"]
  VN --> SINK
  SINK --> DED["Observation par noeud cite (source = noeud du graphe)<br/>Deduction par affirmation, premisses = ces observations<br/>PRODUCED_BY voix, run MOTIVATED_BY parent"]
  DED --> CONTRA["desaccords entre voix<br/>CONTRADICTS, jamais moyennes"]
  CONTRA --> STAND["etat recalcule : epistemic_standing"]
  STAND --> DIG["digest borne : conclusion, affirmations + etat,<br/>contradictions ouvertes, pointeurs, trace_id, cout"]
  DIG --> PARENT["parent : task-notification compacte"]
  DIG --> MCP["MCP reasoning : trace / expand / reason_feedback"]
  MCP --> FB["retour : synapses renforcees (reason_feedback),<br/>persona energy / success_rate"]
```

Étapes, dans l'ordre, avec ce qui est écrit à chaque pas :

1. **Résolution du périmètre.** Si la question cite des fichiers, `find_personas_for_file` (`src/neo4j/persona.rs:904`) propose une persona. Sinon, **c'est aujourd'hui impossible** : `detect_personas` ne propose que des communautés de fichiers (`persona.rs:1460`), et rien ne relie une note ou une décision à une persona. La requête `personas_for_entities(ids)` (§3.4) comble ce manque : à partir des graines vectorielles de la question, elle remonte `Note/Decision → File/Function → KNOWS → Persona` et classe les personas par poids cumulé. À défaut de persona au-dessus d'un seuil, le projet ; à défaut, le workspace (union de ses projets). Le périmètre choisi et la raison sont écrits sur le `ConsultRun`. Tant que cette requête n'existe pas, une question sans fichier se résout au projet : le design reste complet, la persona est un raffinement.
2. **Activation bornée.** Le moteur ne sait pas se restreindre aujourd'hui : la phase 1 sème **uniquement** par recherche vectorielle de notes et de décisions filtrée par `project_id` (`src/reasoning/engine.rs:256-275`), la phase 2 ne marche que sur les synapses Note↔Note/Decision (`:360-440`), et `ReasoningTreeConfig` (`src/reasoning/models.rs:372`) n'a aucun filtre d'ids. Une persona, elle, ne connaît que des `File` (`KNOWS`). Il faut donc **deux ajouts** : (a) un ensemble d'ids autorisés `ReasoningTreeConfig::scope_ids`, appliqué aux graines et à la propagation ; (b) une requête de store `scope_entities(scope)` qui le remplit : pour une persona, les notes et décisions liées (`LINKED_TO`, `AFFECTS`) aux fichiers et fonctions qu'elle `KNOWS` (distance ≤ 1) ; pour un projet, ses notes et décisions ; pour un workspace, l'union de ses projets **moins** ceux que le consentement de la session parente exclut. L'arbre est construit **en contournant le cache** `(request, project)` (`engine.rs:174-180`, 300 s) : sinon deux consultations de même question partageraient un `tree.id` et un `MERGE … ON CREATE` (`src/neo4j/reasoning.rs:54`) les ferait pointer vers un arbre construit pour un autre périmètre. L'arbre est ensuite **persisté immédiatement** et lié au run : c'est la première moitié de la trace, et c'est ce qui rend la consultation rejouable.
3. **Décision de budget.** Défaut : **une voix**. Fan-out à N voix seulement si (a) la conversation route (`conversation_routes` : Auto `full` ou pool > 1), **et** la voix n'est pas épinglée, **et** le routage cognitif est actif — c'est la condition exacte de `take_over_subagent_tool` (`src/chat/provider/cognitive/mode.rs`, `parent_routes && !pinned && cognitive_routing_active`) —, (b) la classe de question est complexe, (c) le budget restant le permet, (d) **assez de places d'enfants** : `MAX_LIVE_CHILDREN` (4 par défaut, `src/chat/delegation_limits.rs`) est partagé avec tous les sous-agents du parent, et la consultation est **tout ou rien** (si les N places ne sont pas libres, elle refuse avant d'ouvrir la première voix). Un budget ou une place manquante **refuse** la consultation avec la raison ; il ne dégrade jamais en silence, et ne se confond pas avec l'absence de candidat (un seul moteur éligible → une voix, jamais « aucun candidat »).
4. **Délibération.** Chaque voix est une session enfant ouverte par `launch_subagent` avec un type `consult` ajouté au registre (`resolve_subagent_type`, `subagents.rs:~140`, et `known_subagent_type_list`, `subagents.rs:191`) : `SessionAccess::ReadOnly`. Ce niveau refuse déjà `Bash`, `BashOutput`, `KillShell`, `Task` et `Agent` (`src/chat/provider/policy.rs:159-166`) ; la liste `denied_tools` ne garde que `Edit`, `Write`, `NotebookEdit`. **La non-délégation vient de ce profil lecture seule, pas de la profondeur** : `chat.run_subagent` est classé écriture (`src/auth/tool_profile.rs:376`) et `filter_tools` retire les actions d'écriture de l'enum d'un profil `read_only` — une voix ne voit donc **ni `run_subagent` ni `reasoning consult`**, donc aucune récursion. Cette propriété est un test, pas une hypothèse. La voix reçoit la question, le sous-graphe activé rendu (pointeurs + extraits bornés, secrets masqués) et une consigne de sortie structurée : des affirmations numérotées, chacune citant les pointeurs qu'elle utilise.
5. **Écriture dans le graphe.** Une déduction ne peut pas reposer sur une `Note` ou une `Decision` : le mock et le réseau de croyances refusent toute prémisse qui n'est pas une `Observation` ou une `Deduction` (`src/neo4j/mock.rs:12356`, `src/epistemic/revision.rs:139`), et `epistemic_standing` (`src/neo4j/epistemic.rs:328`) ne verrait jamais une note archivée ou supprimée comme retirée. **On n'élargit donc pas `DERIVED_FROM`.** Pour chaque nœud activé qu'une affirmation cite, le run écrit une `Observation` (statut `Relu`, source = le nœud du graphe cité avec son hash de contenu, ingestion = le run) ; ces observations sont les prémisses. Une note qui change ou disparaît invalide alors son observation, et `epistemic_standing` fait remonter la révision jusqu'aux affirmations : l'état « recalculé sur le soutien » reste vrai. Chaque affirmation devient une `Deduction` : `rule = "consult:<provider>/<model>"`, `rule_version` = version du prompt de consultation. Relations nouvelles : `PRODUCED_BY → ChatSession` (la voix) et `ConsultRun -MOTIVATED_BY→ ChatSession` (le parent) ; `MOTIVATED_BY` n'existe aujourd'hui que pour `(Source)→(ChatSession)` (`src/neo4j/epistemic.rs:7`), la paire du run est nouvelle, à écrire dans les deux magasins. Entre deux voix, une affirmation incompatible est enregistrée par `CONTRADICTS` ; en v1 c'est la voix de synthèse (ou la seule voix) qui la nomme, pas une heuristique.
6. **État et sélection.** `epistemic_standing` recalcule l'état de chaque déduction sur son soutien. `CONTRADICTS` est non orienté et rend les **deux** côtés `ToRevalidate`, sans expiration : le digest ne met en « conclusion » que les affirmations `Valid` hors de toute contradiction ouverte, **liste** les contradictions ouvertes avec leurs deux côtés, et ne les tranche pas. Qui les résout : le parent, ou une personne, par `epistemic_resolve` (déjà exposé) ; une contradiction ouverte reste visible dans `trace` tant qu'elle n'est pas résolue.
7. **Digest et complétion.** Un objet structuré, plafonné (défaut 2 000 caractères rendus, réglable), qui tient : une conclusion, les affirmations retenues avec leur id de déduction et leur nombre de prémisses, les contradictions ouvertes, les pointeurs dépliables (type, id, label, pertinence), le `trace_id`, le coût par voix. **Le chemin de complétion existant ne convient pas** : `launch_subagent` force `run_in_background = true` (`subagents.rs:666`) et la tâche détachée injecte la réponse brute de l'enfant telle quelle dans la `task-notification` (`subagents.rs:985-999`), une par `tool_use_id`, sans agrégation. Il faut un **puits de complétion propre au `ConsultRun`** : la réponse brute de chaque voix est interceptée avant notification, les observations, déductions et contradictions sont écrites, le digest est composé, puis **un seul réveil du parent** par run, quel que soit N. Si le parent a été fermé entre-temps (`notification_lifetime` annulé, `subagents.rs:988-996`, la notification est alors abandonnée en silence), le run passe quand même `completed` et son digest reste lisible par `trace` : la trace ne dépend jamais de la livraison.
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

Ce que l'ajout touche (cartographie §7) : `src/mcp/tools.rs` (schéma, test des 34 outils inchangé), `MEGA_TOOL_ACTIONS` (`handlers.rs:343`) et un arm `try_handle_http`, routes + handlers REST, classification lecture/écriture dans `tool_profile.rs:462` — la ligne `("reasoning", &["reason"], &["reason_feedback"])` et le test qui énumère les lectures (`:1633`) — (`consult` écrit ; `trace`, `expand`, `consult_status` lisent) sous peine d'échec de `every_action_of_the_tool_list_is_classified` (`:1525`), référence de prompt `chat/prompt.rs` gardée par `tests/prompt_completeness.rs` (`every_action_has_a_row_in_its_tool_reference_section`), `known_subagent_type_list` (`subagents.rs:191`), `docs/api/mcp-tools.md`. Un test dédié prouve qu'une session `read_only` ne voit pas `consult` dans l'enum de `reasoning` (`filter_tools`), ce qui empêche la récursion.

### 3.4 Modèle de données (additif)

Nœud **`ConsultRun`** : `id`, `question`, `scope_kind`, `scope_id`, `scope_reason`, `status` (`launched`/`deliberating`/`completed`/`refused`/`failed`), `budget` (voix, jetons, temps), `spent` (par voix), `digest` (JSON borné), `created_at`, `completed_at`.

Relations : `ConsultRun -MOTIVATED_BY-> ChatSession` (parent, **nouvelle paire**) ; `ConsultRun -ACTIVATED-> PersistedReasoningTree` ; `ConsultRun -VOICED_BY-> ChatSession` (chaque voix) ; `ConsultRun -CONSULTED-> Persona|Project|Workspace` ; `Deduction -PRODUCED_BY-> ChatSession` ; `Observation (source = nœud du graphe cité) <-DERIVED_FROM- Deduction` (relation existante, **inchangée**). Il faut une nouvelle valeur de `Source::kind` (aujourd'hui `Page | Summary | Document`, `src/epistemic/model.rs`) pour « nœud du graphe » : variante additive, à vérifier contre les lecteurs de `kind` dans la PR d'implémentation.

Tout est additif : aucun champ existant ne change de sens, aucun `ChatEvent` n'est modifié en v1 (le digest est rendu dans l'unique réveil du parent et lisible par REST/MCP), donc pas de fixture `chat-contract` à régénérer.

Contrats de stockage à écrire dans `NoteStore` (`src/neo4j/traits.rs:1747-1776`) : `create_consult_run`, `update_consult_run`, `get_consult_trace`, `scope_entities` (§3.2 étape 2), `personas_for_entities`, `record_persona_outcome` (aujourd'hui seul `increment_persona_activation` existe, `src/neo4j/persona.rs:484` ; `success_rate` n'est écrit que par un `update_persona` complet), provenance `PRODUCED_BY` sur `create_deduction`. **Deux implémentations** à tenir en parité : `Neo4jClient` (`src/neo4j/epistemic.rs`, délégation `impl_graph_store.rs`) et `MockGraphStore` (`src/neo4j/mock.rs:12308+`). `tests/store_conformance.rs` reçoit ses premiers cas épistémiques (il n'en a aucun aujourd'hui). `consult.rs` ne passe que par `GraphStore` (`cargo xtask storage-boundary --strict`).

**Accès et fuite.** `trace` et `expand` rendent des pointeurs Note/Decision et des ids de `ChatSession`. Ils sont filtrés par appartenance au projet et au workspace de l'appelant **et** par le consentement de la session parente (un `ConsultRun` de portée `workspace` n'expose jamais un projet exclu) ; le digest, la `task-notification` et le contenu cité sont soumis au masquage de secrets fail-closed. Ce sont des critères d'acceptation de la tâche d'implémentation, avec un test chacun.

### 3.5 Garde-fous (durs, même dans un système organique)

- **Lecture seule, sans élargissement.** Une voix ne peut ni écrire du code, ni déléguer, ni dépasser les permissions de la session parente. Le consentement projet du parent s'applique (même chemin que `run_subagent`).
- **Budget explicite, refus explicite.** Voix, jetons par voix, temps. Dépassement = `refused` avec la raison dans le run ; jamais une réponse tronquée présentée comme complète.
- **Pas d'opacité émergente.** Chaque déduction dit sa règle, ses prémisses, sa voix ; chaque run dit pourquoi ce périmètre. Un digest ne contient jamais une affirmation sans id de déduction derrière.
- **Mono-provider d'abord.** N=1 est le défaut et le cas testé en premier ; N>1 est gardé par la condition exacte de `take_over_subagent_tool` (conversation qui route, non épinglée, routage cognitif actif) **et** par des places d'enfants libres (tout ou rien).
- **La trace est écrite avant la réponse.** Arbre persisté à l'étape 2, déductions à l'étape 5, digest à l'étape 7 : un crash entre deux laisse un run `failed` avec ce qui a été fait, pas un trou.

### 3.6 Mesure avant activation par défaut

La consultation n'est **pas** branchée dans le pipeline d'enrichissement en v1 : elle est appelée explicitement (MCP `reasoning consult`, ou par le modèle quand la question le justifie). Elle ne devient une option par défaut que si la mesure le montre.

Grandeurs mesurées, par consultation, dans le run puis agrégées (même esprit que `docs/parity/measurements`) :

- **Contexte évité, mesuré en A/B et non supposé.** Le digest arrive par le réveil du parent, **hors** plafond d'enrichissement (`wake_with_notification_in_lifetime`, `manager.rs:12644`) : il est **additif**, et le pipeline d'enrichissement (stages d'enrichissement, `turn_enrichment_cap`) continue de tourner. Le gain n'existe donc que si le parent n'a pas à lire lui-même. Le banc pose chacune des 20 questions deux fois, à une session identique : (A) le parent explore seul (lectures, recherches, relecture) ; (B) le parent consulte. On compare les **jetons d'entrée du parent** (`chat usage`, entrée hors cache et cache) et la **justesse** de la réponse finale. Le « contexte évité » est la différence A−B, observée, jamais un compteur hypothétique.
- **Dépense des voix** : jetons entrée/sortie par voix (`chat usage` sur chaque session enfant), en cache et hors cache. Le coût total de B est parent + voix ; B ne gagne que si parent(B) + voix < parent(A).
- **Coûts silencieux surveillés** : N voix relisent chacune le sous-graphe rendu ; un `PersistedReasoningTree` (blob JSON) par run ; une marche `DERIVED_FROM*0..` par affirmation à chaque calcul d'état. Chacun a un compteur dans le run.
- **Réutilisation, mesurée honnêtement.** Une `Deduction` n'a pas d'embedding et la phase 1 ne sème que notes et décisions : une déduction de consultation **ne sera jamais activée d'elle-même** par une conversation ultérieure. La réutilisation mesurable en v1 est donc explicite : lectures de `trace`/`expand` sur d'anciens runs, et hits sur une consultation identique. Rendre les déductions activables (embedding + graine de phase 1) est une décision séparée, hors v1, à prendre sur ces chiffres.
- **Justesse** : `reason_feedback` `success`/`partial`/`failure` sur les consultations.

Seuil d'activation par défaut proposé : sur le banc de 20 questions réelles, parent(B) + voix < parent(A) **et** justesse(B) ≥ justesse(A). Pas de critère de réutilisation à 7 jours (inatteignable en v1, voir ci-dessus). Avant ce résultat, rien n'est activé par défaut.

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
- Modifiés : `src/epistemic/model.rs` (variante `Source::kind` « nœud du graphe », provenance de `Deduction`), `src/neo4j/epistemic.rs`, `src/neo4j/traits.rs` (NoteStore), `src/neo4j/impl_graph_store.rs`, `src/neo4j/mock.rs`, `src/chat/subagents.rs` (type `consult`), `src/api/reason_handlers.rs`, `src/api/routes.rs`, `src/mcp/tools.rs`, `src/mcp/handlers.rs`, `src/auth/tool_profile.rs`, `src/chat/prompt.rs`, `tests/store_conformance.rs`, `docs/api/mcp-tools.md`.

### Diagrammes (règle du propriétaire unique)

`src/reasoning/**` est **réservé** par l'entrée `planned` `po-skills-reasoning` (`INDEX.yml:401-408`). Le vérificateur indexe **toutes** les entrées, `planned` comprises, dans sa table des propriétaires (`scripts/diagrams/check-index.mjs:385`) et échoue dès qu'un fichier a deux propriétaires ; son moteur de globs n'a **pas de négation**. « Retirer `consult*.rs` » exige donc de **remplacer** le glob `src/reasoning/**` par la **liste explicite** des fichiers actuels de `src/reasoning/` (hors `consult*.rs`), avant de créer l'entrée `po-consult`. C'est faisable, mais ce n'est pas un détail : la PR d'implémentation le fait dans son premier commit. De plus, une entrée `planned` ne possède rien : si `po-consult` n'est pas **`verified` dans la même PR que le code**, `consult.rs` compte comme orphelin contre le plafond `orphan-ceiling-backend: 450` et `--check-orphans` exige `ORPHANS.md` régénéré. Le diagramme `verified` est donc livrable de la PR de code, pas d'une PR ultérieure. Seconde option, plus lourde : livrer `po-skills-reasoning` en `verified` d'un coup (tout `src/reasoning/**` et `src/skills/**` à prouver) ; écartée.

### Couverture

`codecov/patch` à 95 % sans seuil. `neo4j/persona.rs`, `note.rs`, `impl_graph_store.rs` figurent dans `docs/COVERAGE_EXCLUSIONS.md` comme exclusions **partielles de classe R, « à retirer »** (`:176-178`), pas comme exclusions permanentes ; **aucune nouvelle exclusion**, et le code nouveau qu'on y ajoute reste mesuré. Le mock et les tests de conformité couvrent les contrats ; les handlers sont testés avec le mock comme `rfc_handlers.rs` le fait déjà.

### Rupture

Aucune. Tout est additif ; `reason`/`reason_feedback` gardent leur contrat ; les personas existantes ne changent pas de forme ; une installation sans Auto (un seul provider) a le comportement complet à une voix.

## 6. Plan d'implémentation (esquisse, détaillé par la tâche ESP-3)

1. **Contrats de stockage** : `ConsultRun`, `PRODUCED_BY`, `Source::kind` nœud-du-graphe, `scope_entities`, `personas_for_entities`, `record_persona_outcome`, conformité Mock/Neo4j. Rouge-sans/vert-avec sur `store_conformance`.
2. **Type de voix `consult`** dans le registre des sous-agents : lecture seule, outils refusés, pas de délégation. Test de refus.
3. **Orchestration** `consult.rs` : périmètre → activation persistée → budget → voix → déductions → état → digest. Test mono-voix sur le mock ; test de refus de budget ; test « crash entre deux étapes laisse un run `failed` cohérent ».
4. **Surface** REST + MCP (`consult`, `consult_status`, `trace`, `expand`), profils, prompt, doc, diagramme `po-consult`.
5. **Retour** : `reason_feedback` propage à la persona.
6. **Banc de mesure** : 20 questions réelles, A/B parent seul contre parent + consultation (jetons d'entrée du parent, coût des voix, justesse). Décision d'activation par défaut sur chiffres.

Chaque PR passe le portillon des sept portes (critères = tâche ; rouge-sans/vert-avec rejoué ; revue indépendante non ancrée ; contrat/doc ; à jour de main ; CI verte sur le SHA de tête ; fusion en série) ; ouverte en draft, passée en ready par l'orchestrateur seul.

## 7. Questions ouvertes

- **Détection des contradictions entre voix** : en v1, c'est la voix de synthèse (ou la seule voix) qui nomme les désaccords. Une heuristique sur les prémisses partagées viendra si la mesure montre des contradictions manquées.
- **Persona de workspace** : les personas sont aujourd'hui par projet (`project_id: Option<Uuid>`, `None` = globale). Une consultation `workspace` sans persona tombe sur l'union des projets ; faut-il faire émerger des personas inter-projets ? Hors v1.
- **Durée de vie des déductions de consultation** : elles partagent le cycle des croyances (révision, rétractation) ; faut-il un `valid_to` par défaut ? Proposé : non en v1, la mesure des lectures de `trace`/`expand` dira si elles s'accumulent sans être relues.

## 8. Amendements après challenge indépendant (14/12/2026)

Un relecteur neuf, sans mes conclusions, a ouvert 27 citations et attaqué le design. Chaque point ci-dessous a été **relu par moi dans le code** avant d'être accepté ; aucun n'a été réfuté.

| # | Point | Verdict | Où c'est traité |
|---|---|---|---|
| B1 | L'activation ne peut pas être restreinte à une persona : la phase 1 ne sème que par recherche vectorielle de notes et décisions, la phase 2 ne suit que des synapses, `ReasoningTreeConfig` n'a aucun filtre d'ids (`engine.rs:256-275`, `:360-440`, `models.rs:372`) | CONFIRMÉ | §3.2 étape 2 : `scope_ids` + `scope_entities` |
| B2 | Le « chemin existant » de la `task-notification` n'existe pas : `launch_subagent` force l'arrière-plan et la tâche injecte la réponse brute (`subagents.rs:666`, `:985-999`), une notification par enfant | CONFIRMÉ | §3.2 étape 7 : puits de complétion du `ConsultRun`, un seul réveil du parent |
| B3 | Des prémisses Note/Decision sont refusées par le mock et par `BeliefNetwork`, et `epistemic_standing` ne verrait pas une note archivée (`mock.rs:12356`, `revision.rs:139`, `epistemic.rs:328`) | CONFIRMÉ | §3.2 étape 5 et §3.4 : une `Observation` par nœud cité ; `DERIVED_FROM` n'est pas élargi |
| B4 | L'arbitrage d'index est mal décrit : le vérificateur compte les entrées `planned`, les globs n'ont pas de négation (`check-index.mjs:385`) | CONFIRMÉ | §5 : liste explicite de fichiers, `po-consult` `verified` dans la même PR que le code |
| S1 | La réutilisation par activation est inatteignable : une `Deduction` n'a pas d'embedding et n'est jamais graine | CONFIRMÉ | §3.6 : critère retiré, remplacé par lectures de `trace`/`expand` ; embedding des déductions = décision séparée |
| S2 | Le digest est additif au contexte du parent, le « contexte évité » était un compteur hypothétique | CONFIRMÉ | §3.6 : mesure A/B observée, coûts silencieux surveillés |
| S3 | Persona « émergente » : aucune relation Note/Decision→Persona, aucune sélection sans fichier, `success_rate` non écrivable seul | CONFIRMÉ | §3.2 étape 1 et §3.4 : `personas_for_entities`, `record_persona_outcome` ; repli au projet |
| S4 | `CONTRADICTS` est non orienté : deux voix qui se contredisent gèlent les deux côtés, sans expiration ni résolveur | CONFIRMÉ | §3.2 étape 6 : listées, résolues par `epistemic_resolve` |
| S5 | `MAX_LIVE_CHILDREN` partagé ; parent fermé = notification abandonnée en silence | CONFIRMÉ | §3.2 étapes 3 et 7 : tout ou rien, run `completed` lisible par `trace` |
| S6 | Le cache de l'arbre (300 s, clé `(request, project)`) et `MERGE … ON CREATE` fusionneraient deux runs | CONFIRMÉ | §3.2 étape 2 : contournement du cache pour les runs |
| M1 | Liste MCP incomplète (`known_subagent_type_list`, ligne et test `tool_profile.rs`, test de récursion) | CONFIRMÉ | §3.3 |
| M3 | `storage-boundary` : `consult.rs` ne passe que par `GraphStore` | CONFIRMÉ | §3.4 |
| M4 | Masquage des secrets non vérifié sur le digest et le contenu cité | NON VÉRIFIÉ, exigé | §3.4 : critère d'acceptation avec test |
| M5 | Filtrage par projet/workspace/consentement de `trace` et `expand` non établi | NON VÉRIFIÉ, exigé | §3.4 : critère d'acceptation avec test |
| M6 | Mono-provider : pas de conflit, le refus porte sur budget et places, jamais sur l'absence de candidat | CONFIRMÉ (sans conflit) | §3.2 étape 3 |

Citations corrigées : l'arbre est aussi persisté à la création d'une note (`note_handlers.rs:612-624`) ; `rendered_context` est un DTO d'`activate_persona`, pas un champ de `PersonaNode` ; la condition de prise en main est `parent_routes && !pinned && cognitive_routing_active` (`mode.rs`) ; `MOTIVATED_BY` n'existe que pour `(Source)→(ChatSession)` ; huit stages inconditionnels et un conditionnel ; la non-délégation vient du profil lecture seule (`policy.rs:159-166`, `tool_profile.rs:376`), pas de la profondeur ; `Bash` est déjà refusé par `ReadOnly` ; les exclusions de couverture sont partielles, classe R « à retirer ».

**Verdict du relecteur** : design sain dans son intention, mais reposant sur trois briques qui n'existaient pas sous la forme supposée (moteur scopable, puits de complétion, prémisses Note/Decision). Ce n'est pas une refonte : les trois correctifs (une `Observation` par nœud cité, puits de complétion, `scope_ids`) sont intégrés ci-dessus.

