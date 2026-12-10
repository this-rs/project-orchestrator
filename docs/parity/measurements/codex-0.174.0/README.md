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
