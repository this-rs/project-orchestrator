# Auto : délégation inter-modèles — périmètre de cette branche

État : **brouillon, non déployé**. Référence PO :
`96e4d822-7530-4eda-b6fd-ce32b27677ec`.

## Ce que le code ajoute

- Pour un pilote **Claude Code historique** en Auto, non épinglé, avec au moins
  deux instances éligibles, PO retire `Task` et `Agent` et désigne son substitut
  MCP `chat(action: "run_subagent")`. Les interdictions existantes restent intactes.
- Le substitut lance une session enfant via le routage existant. La réponse de
  lancement indique son identifiant, son provider et son modèle ; le compte rendu
  arrive ensuite au parent, sans rejouer son transcript chez l'enfant.
- Le plafond signé du jeton MCP est conservé. Un pool explicitement choisi est
  transmis à l'enfant. Le retour utilise le chemin de notification, et non un
  nouveau message humain sur le moteur agent.
- Le chemin historique prend le verrou de file avant de décider si le tour est
  encore actif, pour ne pas abandonner un rapport derrière un tour déjà terminé.

Les tests utilisent des transports et providers factices : ils ne démontrent ni
la qualité d'un modèle réel ni une amélioration cognitive.

## Ce qui ne doit pas être annoncé comme terminé

- Prise en main de Codex et de Claude Code **via le moteur agent** : non câblée.
- Types personnalisés `.claude/agents` : le registre de types est encore fermé.
- Repli supervisé et annoncé vers l'outil natif si le substitut n'est pas utilisé :
  non implémenté dans cette branche.
- Relecture strictement sans écriture sur tous les moteurs : les interdictions
  `Edit`/`Write` seules ne constituent pas une isolation Codex ou shell.
- Chaîne automatique producteur → contre-expertise indépendante → synthèse :
  non implémentée. Les primitives de délégation ne prouvent pas cette chaîne.
- Gain de qualité, coût/cache et latence face au même travail avec un seul pilote :
  non mesurés. Plusieurs modèles ne sont pas, par définition, une amélioration.

## Qualification requise avant une annonce complète

1. Tests faux moteurs sur les plafonds, le pool, la livraison en fin de tour,
   la fermeture, les erreurs de lancement et le cas mono-provider.
2. Capture des outils réellement offerts par les CLI installés, sans supposer
   qu'un flag accepté prouve le retrait effectif de la délégation native.
3. Recette isolée Claude → Codex → Claude, puis Codex → Claude → Codex :
   artefact, assertions indépendantes, modèles effectifs, coût et durée.
4. Banc comparable pilote seul/composition et arbitrage explicite des désaccords.

Ne pas redémarrer le backend vivant pour cette recette sans accord humain.
Une branche ou une PR fusionnée ne prouve pas quelle version est en service.
