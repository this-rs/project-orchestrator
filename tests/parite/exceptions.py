"""Ce que l'oracle admet, et pourquoi. Une exception vaut pour une route, et sa raison paraît dans le rapport."""

# --- les routes qui ne parlent pas des données ---------------------------------------------------------------

PROCESSUS = "la mémoire du serveur qui répond, pas la base"
MACHINE = "ce qui est installé sur la machine du serveur, pas la base"
HORS_DONNEES = {
    "/api/activity/snapshot": PROCESSUS,
    "/api/agents/live": PROCESSUS,
    "/api/chat/cli/status": MACHINE,
    "/api/chat/live-activity": PROCESSUS,
    "/api/diagnostics/resources": PROCESSUS,
    "/api/feedback": PROCESSUS,
    "/api/feedback/stats": PROCESSUS,
    "/api/hooks/health": PROCESSUS,
    "/api/reactor/status": PROCESSUS,
    "/api/retrieval-ledger": PROCESSUS,
    "/api/version": "la version du serveur, et celle que GitHub publie, pas la base",
}

# --- les routes que ce monde ne remplit pas ------------------------------------------------------------------

SANS_AGENT = "aucun agent n'exécute de plan ici : `tests/store_conformance.rs` compare les deux adaptateurs là-dessus"
SANS_SERVEUR_MCP = "aucun serveur MCP n'est branché ici"
SANS_REGLAGE = "personne n'a réglé cela ici"
SANS_OBSERVATION = ("aucune route ne donne l'identifiant d'une observation : `tests/store_conformance.rs` compare les deux "
                    "adaptateurs là-dessus")
# La même réponse vide des deux côtés.
MUETTES = {
    "/api/chat/runs/{run_id}/costs": SANS_AGENT,
    "/api/chat/runs/{run_id}/sessions": SANS_AGENT,
    "/api/chat/search-engines": SANS_REGLAGE,
    "/api/chat/sessions/{id}/background-tasks": PROCESSUS,
    "/api/chat/sessions/{id}/children": SANS_AGENT,
    "/api/execution-places": SANS_AGENT,
    "/api/mcp-federation/servers": SANS_SERVEUR_MCP,
    "/api/plans/{plan_id}/run/status": SANS_AGENT,
    "/api/plans/{plan_id}/runs": SANS_AGENT,
    "/api/runs": SANS_AGENT,
    "/api/server/addresses": "les adresses de la machine du serveur, pas la base ; celui d'ici n'écoute que pour elle",
    "/api/trajectories": SANS_AGENT,
    "/api/trajectories/stats": SANS_AGENT,
    "/api/triggers/{trigger_id}/firings": SANS_AGENT,
    "/api/vault": "aucun coffre n'est ouvert ici, et il est dans un fichier, pas dans la base",
}
# Le même refus des deux côtés : son code, sa raison.
NEGATIFS = {
    "/api/chat/sessions/{id}/spilled/{key}": (404, "aucune réponse n'a été coupée ici : `modules::chats` lit la route"),
    "/api/chat/team": (403, "réservée à une conversation"),
    "/api/epistemic/{id}/journal": (404, SANS_OBSERVATION),
    "/api/epistemic/{id}/standing": (404, SANS_OBSERVATION),
    "/api/execution-places/{placement_id}": (404, SANS_AGENT),
    "/api/mcp-federation/servers/{id}": (404, SANS_SERVEUR_MCP),
    "/api/mcp-federation/servers/{id}/tools": (404, SANS_SERVEUR_MCP),
    "/api/runs/{run_id}": (404, SANS_AGENT),
    "/api/runs/{run_id}/agent-executions": (404, SANS_AGENT),
    "/api/runs/{run_id}/gates": (404, SANS_AGENT),
    "/api/runs/{run_id}/progress": (404, SANS_AGENT),
    "/api/tasks/{task_id}/execution-places": (404, SANS_AGENT),
    "/api/trajectories/{id}": (404, SANS_AGENT),
    "/api/vault/agent/available": (403, "réservée à un agent"),
}

# --- les listes que rien ne range ----------------------------------------------------------------------------

SANS_ORDRE = "la requête de Neo4j ne range pas ses réponses"
APRES_LA_PREMIERE = "deux moteurs de recherche rangent autrement ce qui suit la première réponse"
ORDRES = {
    "/api/chat/search": APRES_LA_PREMIERE,
    "/api/code/search": APRES_LA_PREMIERE,
    "/api/decisions/search": APRES_LA_PREMIERE,
    "/api/notes/search": APRES_LA_PREMIERE,
    "/api/notes/search-semantic": APRES_LA_PREMIERE,
    "/api/projects/{slug}/code/search": APRES_LA_PREMIERE,
    "/api/code/callgraph": SANS_ORDRE,
    "/api/code/dependencies/{*file_path}": SANS_ORDRE,
    "/api/code/impl-blocks": SANS_ORDRE,
    "/api/code/trait-impls": SANS_ORDRE,
    "/api/feature-graphs/compare": SANS_ORDRE,
    "/api/feature-graphs/{id}": SANS_ORDRE,
    "/api/milestones/{milestone_id}": SANS_ORDRE,
    "/api/notes/{note_id}": SANS_ORDRE,
    "/api/plans/{plan_id}/dependency-graph": SANS_ORDRE,
    "/api/plans/{plan_id}/tasks/{task_id}/context": APRES_LA_PREMIERE,
    "/api/plans/{plan_id}/tasks/{task_id}/prompt": APRES_LA_PREMIERE,
    "/api/plans/{plan_id}/waves": SANS_ORDRE,
    "/api/projects/{project}/roadmap": SANS_ORDRE,
    "/api/projects/{slug}/embeddings/projection": SANS_ORDRE,
    "/api/projects/{slug}/graph": SANS_ORDRE,
    "/api/releases/{release_id}": SANS_ORDRE,
    "/api/skills/{skill_id}/members": SANS_ORDRE,
    "/api/workspaces/{slug}/graph": SANS_ORDRE,
    "/api/workspaces/{slug}/topology": SANS_ORDRE,
}
# Les textes qui énumèrent ce qu'une recherche a trouvé : comparés ligne à ligne.
TEXTES = {"/api/plans/{plan_id}/tasks/{task_id}/prompt": {"prompt"}}
# Les listes classées : où elles sont, et le champ de leur note s'il y en a un. La première réponse est la même,
# et seule devant.
CLASSEES = {
    "/api/chat/search": {"": "best_score"},
    "/api/code/search": {".hits": "score", ".ranked.items": "score"},
    "/api/decisions/search": {"": None},
    "/api/decisions/search-semantic": {"": "score"},
    "/api/notes/search": {"": "score"},
    "/api/notes/search-semantic": {"": "score"},
    "/api/plans/{plan_id}/tasks/{task_id}/context": {".similar_code": "relevance"},
    "/api/projects/{slug}/code/search": {"": None},
}

# --- ce que la source ne voit qu'en partie -------------------------------------------------------------------

# La copie doit en dire au moins autant.
PARTIELLES = {"/api/graph/schema": {".edges": "Neo4j tire au sort les nœuds qu'il regarde, à chaque fois"}}

# --- ce que la source cherche à peu près ---------------------------------------------------------------------

# Là où les deux réponses diffèrent, les voisins que donne Obrain sont au moins aussi nombreux et aussi proches.
VOISINS = "l'index de vecteurs de Neo4j manque parfois un voisin, Obrain les compare tous"
APPROCHEES = {"/api/notes/neurons/search": VOISINS, "/api/notes/search-semantic": VOISINS}
# Les états des notes que l'on cherche.
CHERCHEES = {"active", "needs_review"}

# --- les nombres qui restent proches, à trois dix-millièmes --------------------------------------------------

USURE = "cette force s'use avec le temps, et les deux serveurs n'ont pas démarré à la même seconde"
PROCHES = {
    "/api/code/health": {".neural_metrics.avg_energy": USURE},
    "/api/graph/neighborhood": {".edges[].weight": USURE},
    "/api/notes/neurons/search": {".results[].activation_score": USURE},
    "/api/projects/{slug}/embeddings/projection": {".synapses[].weight": USURE},
    "/api/projects/{slug}/intelligence/summary": {".neural.avg_energy": USURE},
    "/api/workspaces/{slug}/intelligence/summary": {
        ".aggregated.neural.avg_energy": USURE, ".per_project[].summary.neural.avg_energy": USURE,
    },
}

# --- les champs qui ne peuvent pas être les mêmes ------------------------------------------------------------

# L'instant où l'on répond, et la durée de la réponse : ces noms-là, sur toutes les routes.
INSTANTS = {
    "age_secs", "checked_at", "elapsed_ms", "exported_at", "generated_at", "last_computed", "now_ms",
    "query_time_ms", "signed_at", "timing_ms",
}
ECHELLE = "chaque moteur de recherche a son échelle"
RANG = "le rang suit l'ordre de la liste"
ARRONDI = "l'index de vecteurs de Neo4j arrondit, celui d'Obrain compare les vecteurs tels qu'ils sont"
A_SON_HEURE = "chaque serveur lève ses alertes lui-même, à son heure"
AU_HASARD = "la projection part de positions tirées au hasard"
RECOMPOSE = "l'épisode d'un protocole est recomposé à chaque lecture"
SIGNEE = "la signature couvre l'instant de l'export"
FENETRE = "la période finit à l'instant de la lecture"
AU_DEMARRAGE = "chaque serveur vérifie de nouveau les assertions quand il démarre"
CHAMPS = {
    "/api/chat/search": {"[].best_score": ECHELLE, "[].hits[].score": ECHELLE},
    "/api/code/search": {".hits[].score": ECHELLE} | {
        f".ranked.{champ}": ECHELLE
        for champ in ("items[].score", "items[].margin_to_next", "items[].margin_to_prev", "items[].confidence",
                      "score_range", "natural_clusters")
    } | {".ranked.items[].rank": RANG},
    "/api/notes/search": {"[].score": ECHELLE},
    "/api/notes/search-semantic": {"[].score": ARRONDI},
    "/api/decisions/search-semantic": {"[].score": ARRONDI},
    "/api/plans/{plan_id}/tasks/{task_id}/context": {".similar_code[].relevance": ECHELLE},
    # Le battement de cœur de chaque serveur relit le dépôt, et lève ou relève ce qu'il y trouve.
    "/api/alerts": {
        ".items[].created_at": A_SON_HEURE, ".items[].first_seen": A_SON_HEURE, ".items[].id": A_SON_HEURE,
        ".items[].last_seen": A_SON_HEURE, ".items[].occurrence_count": A_SON_HEURE,
        # Elle suit `occurrence_count` et `last_seen` : `tests/store_conformance.rs` compare la règle.
        ".items[].priority": A_SON_HEURE,
    },
    "/api/attention": {".thinking[].id": A_SON_HEURE, ".thinking[].since": A_SON_HEURE},
    "/api/episodes": {".episodes[].id": RECOMPOSE, ".episodes[].collected_at": RECOMPOSE},
    "/api/projects/{slug}/embeddings/projection": {
        ".points[].x": AU_HASARD, ".points[].y": AU_HASARD,
        ".skills[].centroid_x": AU_HASARD, ".skills[].centroid_y": AU_HASARD,
    },
    "/api/admin/detect-stagnation/{project_id}": {".commits_48h": FENETRE},
    "/api/projects/{project_id}/notes": {".items[].last_assertion_result.checked_at": AU_DEMARRAGE},
    "/api/runner/cost-breakdown": {".from": FENETRE, ".to": FENETRE},
    "/api/skills/{skill_id}/export": {".signature.content_hash": SIGNEE, ".signature.signature_hex": SIGNEE},
}

# --- la forme de la base rendue (`formes.py`) ----------------------------------------------------------------

JAMAIS_LUE = "aucune requête ne la lit : Obrain ne l'écrit pas"
FORMES = {
    "Decision SYNAPSE Decision": "deux décisions assez proches pour être reliées : seul le second monde en a",
    "File analytics_updated_at": JAMAIS_LUE,
    "File churn_updated_at": JAMAIS_LUE,
    "File fabric_analytics_updated_at": JAMAIS_LUE,
    "File knowledge_density_updated_at": JAMAIS_LUE,
    "File risk_updated_at": JAMAIS_LUE,
    "File structural_dna_updated_at": JAMAIS_LUE,
    "File structural_fingerprint_updated_at": JAMAIS_LUE,
    "File uid": "l'adaptateur de Neo4j la donne à un fichier qui n'en a pas, à sa prochaine lecture (`upsert_file`)",
    "Persona updated_at": "l'adaptateur de Neo4j écrit cette date tantôt en texte, tantôt en date, et lit les deux",
}
