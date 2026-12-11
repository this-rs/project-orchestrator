# Codex : désactivation des features ≠ retrait des outils

Mesure locale du 10/12/2026, `/opt/homebrew/bin/codex` **0.174.0**.
Tâche PO : `b19b058e-8b3e-4d34-9ae2-fbf5fc21bc81`.

Les deux fichiers JSON conservent les résumés exacts du témoin et du cas avec
`features.multi_agent=false` et `features.multi_agent_v2=false`.

Le protocole `app-server` a ouvert un thread avec HOME isolé, clé factice,
endpoint HTTP local et serveur MCP factice. `experimentalFeature/list` confirme
les états effectifs dans le thread. Le MCP a réellement renvoyé `OFFLINE_MCP_OK`.
Le faux endpoint termine volontairement la requête par HTTP 400 après capture :
**aucune réponse de modèle ni aucun gain cognitif n'est mesuré**.

Résultat : `collaboration.spawn_agent` reste offert dans les deux cas, de même que
les autres outils de collaboration. Les flags acceptés ne prouvent donc pas une
substitution par PO. Le namespace MCP reste annoncé et son appel direct réussit.

Attention : les outils de cette version se trouvent dans
`request.input[type="additional_tools"].tools`. Inspecter seulement `request.tools`
aurait donné un faux succès, ce champ étant absent même dans le témoin.

Sonde conservée localement :
`/private/tmp/codex-auto-sub-offline/appserver_capture.py`.
SHA-256 : `0139a6ba2b25e28494921d6e3077a4e49881c363bb42be3ed6c16967f63c867e`.
Tous ses processus ont été terminés. Aucun vrai jeton ni provider externe utilisé.

Cette observation n'établit pas l'impossibilité générale de retirer ces outils :
elle réfute ces deux flags comme preuve suffisante sur le binaire testé.

## Exécution native contrôlée

Une seconde sonde, `native_spawn.json`, injecte un seul appel `spawn_agent`, puis
interroge réellement `list_agents`. Dans les trois cas (témoin, flags désactivés,
flags désactivés avec `agents.max_depth=0` fourni), l'accusé de lancement réussit
et le registre contient `/root/offline_child` en cours d'exécution. Le MCP réussit
également. Les leviers testés n'ont donc pas neutralisé l'exécution native.

Cette preuve repose sur le registre natif, pas sur un décompte exploratoire des
requêtes d'enfant : les requêtes incrémentales ne permettent pas ce classement.
Quatre requêtes au faux endpoint local par cas, zéro appel payant, processus clos.
Sonde : `/private/tmp/codex-auto-sub-offline/native_spawn_capture.py`, SHA-256
`6dda278ce0f257410b32b0986d7394a131d1bae7f07c7b5c127b29dd9122fa21`.
Synthèse originale : SHA-256
`0a8147e687387c20bd4a40a4cc748857e687f2a06249a0f96faf2f4b1bc3ac7c`.

## Contrôle effectif trouvé ensuite (même CLI)

Les mesures ci-dessus restent valides, mais ne décrivent pas le correctif final.
Le levier validé est `agents.enabled=false` **et**
`features.multi_agent_v2.disable_native_tools=true` : les outils natifs sont absents
et un appel `spawn_agent` forgé est refusé, tandis que MCP réussit toujours.
Les témoins V1 et V2 lancent réellement un enfant. L'unload/resume d'un thread
ayant effectivement fini un tour conserve le contrôle. V3 n'a pas été exécuté.

Les six captures et les scripts reproductibles sont versionnés dans Nexus :
`claude-code-sdk-rs/tests/transcripts/codex/0.174.0/native-control/`.
Le nouvel adaptateur impose CLI >= 0.174.0 uniquement quand PO demande ce contrôle ;
les sessions ordinaires conservent leur garde historique. Les 55 tests locaux
`codex_conformance` sont verts après ajout du veto natif readonly avant Trust.
Ces preuves restent offline : aucune amélioration de qualité ni recette
inter-provider payante n'en découle.
