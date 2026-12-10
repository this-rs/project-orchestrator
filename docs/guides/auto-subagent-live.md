# Recette live Auto — opt-in, non exécutée par défaut

Références : PO `96e4d822-7530-4eda-b6fd-ce32b27677ec` (qualification),
`b19b058e-8b3e-4d34-9ae2-fbf5fc21bc81` (Codex),
`79733555-3b0d-4427-a8d0-95f7bc947718` (contre-expertise).
Relais : `auto-sdk-20261210-5e4924d2`.

**État : recette préparée ; une présence dans le dépôt ne signifie ni compilation
qualifiée ni exécution live. Aucune dépense n'est autorisée par ce document seul.**

## Ce qui est exercé

`src/chat/auto_sub_live_tests.rs` construit un **vrai ChatManager**, un vrai router
HTTP/MCP authentifié et les vrais adaptateurs Claude Code/Codex. Les seuls faux
sont le stockage graphe/recherche en mémoire : ni Neo4j, ni Meili, ni backend
vivants ne sont démarrés, arrêtés ou modifiés. Le listener est réservé sur
`127.0.0.1:0` avant la construction de `ChatConfig.server_port` ; sa clé JWT de
test concorde avec le serveur privé.

Le parent reçoit une demande de délégation et doit **émettre lui-même** un appel
MCP `chat(run_subagent)`. Le banc ne lance pas l'enfant à sa place, n'injecte
aucune notification et ne remplace pas le décideur. Le routeur Auto standard
choisit dans un pool de deux modèles explicitement déclaré, sans provider/modèle
épinglé. Après la production, la contre-expertise **automatique de l'hôte**,
activée seulement pour ce test, doit ouvrir un reviewer readonly sur l'autre
provider. Un enfant simultané suffit : production puis reviewer sont séquentiels.
Le même parent doit recevoir le rapport et terminer la synthèse.

Le banc ne force donc **ni Claude → Codex, ni Codex → Claude**. Le chemin effectif
est enregistré. Il ne faut pas transformer un smoke à choix forcé en preuve
d'Auto. La demande initiale est guidée par prompt ; le déclenchement de la revue
est, lui, une action de l'hôte, pas une deuxième délégation demandée au modèle.

## Isolation et autorisation

- Nouveau répertoire temporaire privé : artefact Python, règles et preuves.
  Les providers n'ouvrent aucun dépôt de développement existant comme cwd.
- Auth native existante utilisée **par le CLI/SDK seulement**. Le banc ne lit,
  copie ou affiche aucun jeton OAuth, clé, header, fichier d'auth ou environnement.
- Les homes natifs peuvent conserver l'historique normal des CLI : ce n'est pas
  une preuve que leur configuration ou leurs MCP globaux sont isolés. Pour un
  home entièrement jetable, la personne doit y établir une connexion native
  distincte ; ne jamais y copier un jeton. Ne pas changer le home d'un backend vivant.
- Le scénario refuse une permission à répondre manuellement ; le mode
  `acceptEdits` ne préautorise que les modifications permises par la politique
  de la recette. Aucun mode Trust/bypass ni politique persistante n’est activé. Le reviewer garde son plafond readonly.
- Les fenêtres de contexte sont des déclarations opérateur `configured`, pas
  des capacités inventées par le banc ni des mesures. Les modèles et binaires
  doivent être choisis et vérifiés avant autorisation.

## Bornes : pas de faux plafond financier

Un scénario, **un producteur et un reviewer maximum**, un enfant simultané,
180 secondes par défaut (30–300 configurables), puis au plus 60 secondes pour
la clôture des seules sessions du banc. Cinq ouvertures/reprises et six appels
`send_turn` au maximum ; cela ne borne pas le nombre de requêtes internes du CLI.
Auto-continue et retries backend sont désactivés ; le banc ne réessaie pas un
scénario raté. Les retries internes éventuels du CLI ne sont pas déclarés absents.

**Codex ne garantit pas de plafond USD.** Un coût `subscription`/`unknown` n'est
pas zéro : les sommes financières sont `null` dès qu'une composante n'est pas
connue. Une enveloppe indicative d'usage de 1 USD n'est pas un plafond garanti.
Ne pas lancer si l'autorisation humaine exige un plafond USD strict.

Une ouverture en cours n'est pas abandonnée : son propriétaire conserve le
résultat et ferme la session si le nettoyage a commencé. Le nettoyage utilise
les handles/ids possédés par le banc, jamais `pkill`, launchctl, Docker ni un PID
du backend vivant. Un nettoyage incomplet fait échouer la qualification.

## Préparation par le coordinateur

Le fichier est câblé pour compilation sur Unix, mais le smoke réel reste ignoré
par défaut. Déclaration dans `src/chat/mod.rs` :

```rust
#[cfg(all(test, unix))]
mod auto_sub_live_tests;
```

Compiler le test et un **nouveau** `mcp_server` de cette branche, puis vérifier
format/clippy et tests non live. Ne pas lancer le test payé pour vérifier simplement
qu'il compile. Aucun build ni test live n'est déclenché par cette documentation.

Après accord explicite, poser les entrées suivantes (aucune n'est un secret) :

```sh
export PO_AUTO_SUB_LIVE=I_AUTHORIZE_SUBSCRIPTION_USAGE
export PO_AUTO_SUB_LIVE_BUDGET_ACK=SUBSCRIPTION_AND_UNKNOWN_ARE_NOT_ZERO_NO_CODEX_USD_CAP
export PO_AUTO_SUB_LIVE_CLAUDE_BIN=/absolute/path/to/claude
export PO_AUTO_SUB_LIVE_CODEX_BIN=/absolute/path/to/codex
export PO_AUTO_SUB_LIVE_MCP_BIN=/absolute/path/to/newly-built/mcp_server
export PO_AUTO_SUB_LIVE_PYTHON_BIN=/absolute/path/to/python3
export PO_AUTO_SUB_LIVE_CLAUDE_MODEL=MODEL_ID_VERIFIED_FOR_THIS_ACCOUNT
export PO_AUTO_SUB_LIVE_CODEX_MODEL=MODEL_ID_VERIFIED_FOR_THIS_ACCOUNT
export PO_AUTO_SUB_LIVE_CLAUDE_WINDOW=CONTEXT_TOKENS_VERIFIED_FOR_THIS_MODEL
export PO_AUTO_SUB_LIVE_CODEX_WINDOW=CONTEXT_TOKENS_VERIFIED_FOR_THIS_MODEL
export PO_AUTO_SUB_LIVE_SECONDS=180

cargo test --lib chat::auto_sub_live_tests::live_auto_parent_delegation_counter_review_and_return \
  -- --ignored --exact --nocapture --test-threads=1
```

La garde manquante provoque un **échec**, pas un faux succès ignoré. Une exécution
inconclusive coûte éventuellement de l'usage et n'est jamais relancée automatiquement.

## Assertions et preuves

L'artefact `merge_intervals.py` doit passer un évaluateur déterministe gelé par
l'hôte : intervalles fermés, chevauchement/contact, gaps, doublons, entrée inchangée,
idempotence et permutation, avec 156 cas reproductibles. Le code généré est filtré
par AST avant exécution sous un jeu de builtins fermé, sans imports, I/O, dunder,
décorateurs ni appels arbitraires ; le sous-processus possède ses propres délais.
Ce filtre n'est pas présenté comme un sandbox Python généraliste.

Les assertions exigent aussi :

1. exactement un vrai appel MCP `run_subagent` par le parent ;
2. deux enfants de ce même parent, producteur et reviewer nommés dans le rapport
   automatique de l'hôte, avec providers distincts ;
3. reviewer readonly, hash de l'artefact identique **à son ouverture et à son
   événement terminal**, avant la notification au parent ;
4. résultat final du même parent après la notification, avec nonce unique ;
5. modèles effectifs renseignés et nettoyage terminé.

Le chemin du répertoire de preuves est le seul contenu imprimé. Il conserve :

- `manifest.json` : révision backend, pin Nexus extrait du Cargo.lock compilé,
  hash du binaire MCP, modèles/fenêtres déclarés, limites et avertissement coût ;
- `observations.jsonl` : versions/health CLI, ouvertures, modèles observés,
  appels d'outil projetés sans arguments bruts, usage/cache, coût avec sa base,
  durées et preuves readonly ;
- `routing.json` : décisions du vrai routeur standard ;
- `session-ledger.json` : ids/lineage, modèles et résultats par tour ; les sommes
  propre/enfants/agrégée ne sont numériques que si toutes leurs composantes
  financières le sont ;
- `summary.json`, évaluateur gelé et artefact final.

**Aucun gain cognitif n'est attesté par ce smoke.** Un comparatif pilote seul /
composition, tâches identiques et évaluateur indépendant reste un chantier distinct.
