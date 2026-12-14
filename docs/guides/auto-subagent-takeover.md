# Auto : délégation et contre-expertise inter-modèles

État : **brouillon, non déployé**. Références PO :
`96e4d822-7530-4eda-b6fd-ce32b27677ec` (qualification),
`b19b058e-8b3e-4d34-9ae2-fbf5fc21bc81` (Codex),
`79733555-3b0d-4427-a8d0-95f7bc947718` (composition).

## Délégation routée

Les pilotes Claude Code historique, Claude Code via AgentSession et Codex utilisent
le même substitut MCP `chat(action: "run_subagent")` en Auto, non épinglés,
avec au moins **deux instances** éligibles. Un seul provider ou une conversation
stricte conserve sa délégation native. Les enfants et runners ne font pas l'objet
de cette prise en main ; leurs propres restrictions de délégation restent applicables. Un substitut
non câblé ne retire jamais l'outil natif. Les interdictions préexistantes restent.

Le lancement retourne le provider, le modèle et la session enfant ; le rapport
revient par notification au parent, pas comme nouveau message humain. Le plafond
signé de l'appel et le pool choisi sont conservés. Une fermeture ne doit jamais
relancer une session ni réinjecter un ancien résultat dans sa vie suivante.

### Éligibilité de l'installation : distincte d'un smoke

Un login ou un health OK ne suffit pas : Auto applique aussi le consentement du
projet, la liste personnelle (ou le pool de la conversation), le quota et la
fenêtre de contexte connue. Le built-in Claude Code ne demande pas le consentement
d'une instance tierce ; cela ne supprime pas les autres filtres. Garder les portes
humaines : ne pas activer auto_consent global pour obtenir un résultat de recette.

Pour Codex, la fenêtre explicite stockée dans l'instance est un **plancher pour
TOUS ses modèles**, pas une valeur déduite d'un nom ni lue implicitement depuis un
cache local. La branche recopie cette déclaration vers CodexConfig ; la vue API
partagée get/update/list l'expose en nombre ou null (le format compact MCP omet
null). Une ancienne vue qui omettait même une valeur déclarée ne permettait pas
de conclure à l'échec de sa sauvegarde. Ces deux coutures sont distinctes : une
valeur enregistrée n'atteste pas encore la capacité effectivement construite.

Avant livraison, relier la lecture de cette métadonnée et les capacités effectives
à la **version en service**. Les fenêtres configured et consentements injectés
dans un banc isolé ne qualifient pas la configuration du backend vivant.

### Compatibilité des agents Claude

Avec les sources SDK par défaut vides (CLI 2.1.337 mesuré), les agents projet/user
ne sont pas chargés. Les plugins explicitement chargés le sont. Si des agents,
plugins ou sources filesystem explicites ont une sémantique inconnue, PO garde
la délégation native et l'annonce ; il ne prétend pas interpréter leur YAML.
Les types PO restent fermés : les noms arbitraires ne sont pas inventés.

Les types connus `Explore`, `Plan` et `claude-code-guide` reçoivent un plafond
readonly persistant (sans changer leur classe de routage). RELU dans le binaire
Claude Code 2.1.337 : Explore/Plan excluent Edit/Write/NotebookEdit ; le guide
utilise une liste d'outils de lecture/recherche et `dontAsk`. Le Bash natif peut
encore être offert : cette lecture n'atteste pas un confinement OS natif complet.
PO applique donc conservativement le plafond readonly, shell compris, sur tous
les moteurs. Le type d'agent `Plan` n'est pas le mode plan du parent : aucun droit
d'écrire un fichier de plan n'est ajouté. Cette traduction est plus restrictive
et ne prétend préserver ni tous les built-ins, ni les agents personnalisés.

### Codex

SDK requis : commit `7230b1ea3841aaccbeefd07c8eb6bb9594932346` (PR Nexus #170).
Le retrait natif exige Codex >= 0.174.0 et les deux contrôles de session
`agents.enabled=false` + `features.multi_agent_v2.disable_native_tools=true`.
Les vieux flags `multi_agent=false` seuls ne suffisent pas. L'ouverture et la
reprise utilisent la même construction de spec ; MCP reste disponible.
Les sessions ordinaires sans contrôle gardent leur compatibilité antérieure.
Les sessions Codex readonly retirent aussi la collaboration native : une simple
interdiction de nom Agent ne bloque pas son dispatch. Elles exigent donc le même
CLI qualifié, et les anciens CLI refusent explicitement ce contrôle.

## Contre-expertise optionnelle

Aucun appel supplémentaire n'est activé implicitement. Opt-in opérateur :

```sh
CHAT_AUTO_REVIEW='{"enabled":true,"min_complexity":6,"timeout_secs":120,"max_input_chars":24000,"max_report_chars":8000}'
```

Une production Auto complexe réussie peut déclencher **une seule** revue par
une autre instance du pool initial encore autorisé. Le reviewer est un frère
`code-reviewer` en lecture seule, sans délégation récursive. Le slot d'origine
est réutilisé : la composition fonctionne aussi avec un seul enfant simultané.
Le pilote reçoit production et assertions/désaccords du reviewer ; sa synthèse
reste une décision du modèle, pas un verdict de vérification de l'hôte.

La complexité vient ici de TaskSignature.from_subagent : classe du type demandé
plus un bonus de longueur, pas une analyse sémantique du travail. Sans
subagent_type, la base Simple vaut 2 et le bonus ne dépasse pas 2 : le seuil
opérateur par défaut 6 ne déclenche donc pas de revue. research, code-reviewer
et consult (voix de consultation, lecture seule) sont toujours exclus. Le smoke
live abaisse le seuil à 1 et demande explicitement general-purpose : il vérifie
le câblage, pas cette classification par défaut.

La réservation physique reste tenue jusqu'à l'admission de la notification
background, sans garder un ticket d'ouverture fictif. Une revue ne dit completed
qu'après relecture de son résultat terminal persisté. Cela ne constitue pas un
outbox transactionnel : la récupération d'une notification après crash n'est pas
qualifiée. Si l'appel est annulé ou si la phase optionnelle panique, le résultat
primaire reste disponible sans garantie d'un compte rendu de revue supplémentaire.

Les clés inconnues ou bornes invalides de CHAT_AUTO_REVIEW désactivent la fonction.
max_input_chars compte tâche et résultat avant échappement JSON, pas les tokens
ni le prompt complet ; max_report_chars peut tronquer les assertions du reviewer.

La phase optionnelle n'efface jamais le résultat primaire. Épinglage, pool devenu
vide, absence de provider indépendant, budget hérité non réservable, erreur ou
fermeture donnent un motif explicite. La durée de réponse est bornée, mais une
ouverture déjà engagée est attendue puis nettoyée, jamais abandonnée sans son id.
Le nettoyage conserve les bornes existantes du manager. Ce n'est pas une garantie
USD Codex : un coût d'abonnement/inconnu n'est pas un coût nul. Les plafonds agrégés
parent/frères non réservables interdisent la revue au lieu d'inventer une réserve.

`research`, `code-reviewer` et `consult` ont un accès durable readonly. Les noms
d'outils interdits seuls ne suffisent pas : Codex reçoit un sandbox readonly immuable,
avec veto des élargissements natifs **avant Trust**. Les lectures MCP restent
régies par leur propre politique, sans bascule globale en PlanOnly.

## Preuves et limites

- SDK local : **55/55** `codex_conformance`, format et clippy workspace verts.
- Vrais CLI offline : spawn V1/V2 bloqué au dispatch, MCP et reprise seedée
  conservés. Fixtures reproductibles dans Nexus. V3 non exécuté.
- Backend local (10/12/2026) : **3538 tests chat passent, 0 échec, 6 ignorés**.
  Les six exclusions comprennent le live payant et cinq exclusions préexistantes ;
  elles ne comptent pas comme preuves. Quatre tests exacts de fenêtre Codex passent
  aussi (dont trois hors filtre chat). Tests de câblage, readonly, plafond signé,
  pool, fermeture/reprise, admission busy et persistance de la revue inclus.
  Quatre régressions supplémentaires (sept cas) couvrent les refus/erreurs du
  reviewer, une sélection invalide ou expirée et le plafond global de tokens :
  primaire intact, aucun retry/repli, réservations libérées, coûts comptés une fois.
  Qualification par faux providers/serveurs locaux, pas par modèles payants.
  Format et clippy workspace/all-targets/all-features (-D warnings, desktop exclu)
  passent, ainsi que l'index de diagrammes backend. La CI reste à qualifier avant
  livraison. L'index n'est pas une validation sémantique Mermaid.
- Reproduction : SDK épinglé ci-dessus, huit exécutables Nexus construits
  (les sept fake_* plus nexus-tools), NEXUS_FAKES_DIR vers leur répertoire ;
  cargo test --locked --offline --lib chat:: -- --test-threads=2. Cette recette
  nécessite loopback et sous-processus : les restrictions du bac à sable ne sont
  pas des échecs fonctionnels du code. Localement ORT_LIB_PATH a désigné une
  bibliothèque statique 1.28.0 dont API24 est mesurée disponible, sans changer
  le pin natif de release ; information de debug des seuls tests backend réduite
  à line-tables-only. Aucun module ML n'a été désactivé.
- Aucune recette payante Claude → Codex → Claude ou inverse encore qualifiée.
- Aucun gain de qualité/coût/latence n'est établi. Plusieurs modèles ne prouvent
  pas une amélioration ; il faut un banc pilote seul/composition et un évaluateur
  indépendant, pas seulement la réponse enthousiaste des modèles.
- Le repli supervisé **en cours de vie** vers l'outil natif si le substitut n'est
  pas utilisé reste hors de ce lot : il demande une reconstruction de processus
  sous les mêmes gardes de fermeture/bascule, sans rejouer un tour.

Ne pas redémarrer le backend vivant sans accord humain. Une branche ou une PR
fusionnée ne prouve pas quelle version est en service.
