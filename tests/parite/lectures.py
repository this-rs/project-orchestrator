"""Lire toutes les routes d'un serveur : ce qu'on demande à chacune, et ce qu'elle a répondu."""
import json
import re
import statistics
import time
import urllib.parse
from collections import Counter
from pathlib import Path

import exceptions as admis
from monde import DANS_LE_CODE, DANS_LES_CONVERSATIONS, DANS_LES_DECISIONS, DANS_LES_NOTES, JOUR, avec_ses_notes, verifier_interprojets
from serveur_po import demander
from vecteurs_d_essai import CHIFFRE, chiffrer

# Toutes les routes de PO, tirées de son code et tenues à jour par `cargo xtask parity`.
INVENTAIRE = Path(__file__).resolve().parents[2] / "docs/parity/inventory.tsv"
PERSONNE = "00000000-0000-0000-0000-000000000000"
# La seule lecture qui écrit : elle renforce, sans l'attendre, les synapses des notes du chemin qu'elle montre.
ECRIVENT = {"/api/code/bridge"}
# D'où part une réponse, quand ce sont des voisins : la route qui les donne, et combien elle en prend.
VOISINS_DE = {"/api/notes/neurons/search": ("/api/notes/search-semantic", 20)}
# PO entoure un texte qui n'est pas de lui d'un identifiant tiré au hasard, pour qu'il ne puisse pas se fermer.
TIRAGE = re.compile(r'(untrusted_data id=\\?")[0-9a-f]{32}')


def routes_lues():
    for ligne in INVENTAIRE.read_text().splitlines():
        genre, route, methode, *_ = ligne.split("\t") + ["", ""]
        if genre == "R" and methode == "GET" and route.startswith("/api") and not route.endswith("/stream"):
            yield route


def parametres(monde):
    """Ce qui remplit les chemins des routes, et les paramètres de celles qui en exigent."""
    ids, depot, slug = monde["ids"], monde["depot"], monde["slug"]
    un, deux = monde["fichier"], f"{depot}/src/neo4j/models.rs"
    chemin = {
        "project_id": "projet", "project": "projet", "plan_id": "plan", "task_id": "tache", "step_id": "etape", "note_id": "note",
        "decision_id": "decision", "release_id": "release", "milestone_id": "jalon", "skill_id": "skill",
        "persona_id": "persona", "protocol_id": "protocole", "run_id": "run", "commit_sha": "commit",
        "profile_id": "profil", "constraint_id": "contrainte", "hook_id": "crochet", "rfc_id": "rfc",
        "document_id": "document", "trigger_id": "declencheur_de_plan",
    }
    chemin = {cle: ids[nom] for cle, nom in chemin.items()}
    cite = urllib.parse.quote(un, safe="")
    chemin |= {"*file_path": cite, "entity_type": "file", "entity_id": cite, "project_slug": slug}
    # Ce que `{id}` désigne, selon la route.
    de_id = {
        "/api/components": "composant", "/api/resources": "ressource", "/api/environments": "environnement",
        "/api/workspace-milestones": "jalon_espace", "/api/feature-graphs": "graphe",
        "/api/event-triggers": "declencheur", "/api/registry": "publie", "/api/chat/sessions": "conversation",
    }
    de_id = {debut: ids[nom] for debut, nom in de_id.items()}
    de_id |= {"/api/chat/providers": "essai", "/api/agent/providers": "essai"}
    # Les routes qui parlent d'une autre tâche, ou d'un autre skill, que les autres.
    suivante = {
        "/api/tasks/{task_id}/blockers": {"task_id": ids["tache_suivante"]},
        "/api/plans/{plan_id}/project": {"plan_id": ids["plan_multi"]},
        "/api/tasks/{task_id}/execution-project": {"task_id": ids["tache_execution"]},
        "/api/skills/{skill_id}/health": {"skill_id": ids["skill_recu"]},
    }

    projet = {"project_slug": slug, "project_id": ids["projet"]}
    cherches = [ids.get(mots, mots) for mots in (DANS_LE_CODE, DANS_LES_NOTES, DANS_LES_DECISIONS)]
    cherche = [{"q": mots, "query": mots, "limit": 5} for mots in cherches]
    code, notes, decisions = cherche
    # `/api/notes/search` compare ce que trouvent les mots. PO mêle les deux recherches par le rang que chacune donne : un
    # voisin que Neo4j manque y perd la moitié de sa note, et décale les autres. Ici, les vecteurs répondent seuls.
    voisines = notes | {cle: chiffrer(notes["q"]) for cle in ("q", "query")}
    entite = {"entity_type": "file", "entity_id": un}
    fichier = {"path": un, "file_path": un}
    requete = {
        "/api/alerts": {"project_slug": None, "project_id": None},
        "/api/chat/anchored-sessions": {"target_type": "plan", "target_id": ids["plan"]},
        "/api/chat/permission-rules": {"project_slug": None, "project_id": None, "project": slug},
        "/api/chat/search": {"q": ids[DANS_LES_CONVERSATIONS], "project_slug": None},
        "/api/code/bridge": {"source": un, "target": deux},
        "/api/code/callgraph": {"function": "create_router"},
        "/api/code/class-hierarchy": {"type_name": "BaseEssai"},
        "/api/code/context-card": fichier,
        "/api/code/fingerprint": fichier,
        "/api/code/impact": {"target": un},
        "/api/code/impact/multi": {"target": un},
        "/api/code/impl-blocks": {"type_name": "Orchestrator"},
        "/api/code/interface-implementors": {"interface_name": "PorteurEssai"},
        "/api/code/node-importance": {"node_path": un, "node_type": "file"},
        "/api/code/processes/detail": {"process_id": ids["processus"]},
        "/api/code/references": {"symbol": "Orchestrator"},
        "/api/code/search": code,
        "/api/code/subclasses": {"class_name": "BaseEssai"},
        "/api/code/trait-impls": {"trait_name": "PlanStore"},
        "/api/code/type-traits": {"type_name": "MockGraphStore"},
        "/api/day-plan": {"date": JOUR},
        "/api/decisions": {"status": "accepted"},
        "/api/decisions/affecting": {"entity_type": "File", "entity_id": un},
        "/api/decisions/search": decisions,
        "/api/decisions/search-semantic": decisions,
        "/api/execution-places": {"status": "pending"},
        "/api/feature-graphs/compare": {"id_a": ids["graphe"], "id_b": ids["graphe_main"]},
        "/api/files/co-changers": fichier,
        "/api/files/history": fichier,
        "/api/graph/neighborhood": {"center_type": "file", "center_id": un, "type": "file", "id": un, **entite},
        "/api/graph/path": {"from_label": "Task", "from_id": ids["tache"], "to_label": "Decision",
                            "to_id": ids["decision"], "from_type": "Task", "to_type": "Decision"},
        "/api/hooks/resolve-project": {"path": depot, "cwd": depot},
        "/api/hooks/session-context": {"path": depot, "cwd": depot},
        "/api/knowledge/pinned-notes": {"project_slug": None, "project_id": None},
        # Les notes qui servent, `/api/projects/{project_id}/notes` les donne.
        "/api/notes": {"status": "obsolete,archived"},
        "/api/notes/context": entite,
        "/api/notes/context-knowledge": entite,
        "/api/notes/neurons/search": voisines,
        "/api/notes/propagated": entite,
        "/api/notes/propagated-knowledge": entite,
        "/api/notes/search": notes,
        "/api/notes/search-semantic": voisines,
        "/api/personas/find-for-file": fichier,
        "/api/progress": {"kind": "plan", "ids": ids["plan"]},
        "/api/projects/{slug}/code/search": code,
        "/api/protocols/validate": {"protocol_id": ids["protocole"]},
        "/api/refs/search": {"q": "plan", "query": "plan", "kind": "plan"},
        "/api/registry/search": code | {"q": "domaine", "query": "domaine"},
    }

    def remplir(route):
        ici = chemin | suivante.get(route, {})
        ici["slug"] = monde["espace"] if route.startswith("/api/workspaces") else slug
        ici["id"] = next((qui for debut, qui in de_id.items() if route.startswith(debut)), PERSONNE)
        params = {cle: v for cle, v in (projet | requete.get(route, {})).items() if v is not None}
        plein = re.sub(r"\{([^}]+)\}", lambda trouve: str(ici.get(trouve.group(1), PERSONNE)), route)
        return plein + "?" + urllib.parse.urlencode(params)

    return remplir


def en_mots(adresse):
    """La question est dite en mots : PO mêle alors ce qu'ils trouvent aux voisins que donnent les vecteurs."""
    return CHIFFRE not in urllib.parse.unquote(adresse)


def voisins_de(url, route, adresse):
    """Les voisins dont part la réponse de cette route, pour la même question ; rien si elle ne part pas de voisins."""
    if route not in VOISINS_DE:
        return {}
    voisins, combien = VOISINS_DE[route]
    question = dict(urllib.parse.parse_qsl(adresse.partition("?")[2])) | {"limit": combien}
    code, lus, _ = demander("GET", f"{url}{voisins}?{urllib.parse.urlencode(question)}")
    return {"voisins": lisible(lus) if code == 200 else []}


def lisible(reponse):
    """La réponse, les nombres à six chiffres (l'ordre d'une somme change les derniers) et sans tirage au sort."""
    texte = TIRAGE.sub(r"\1…", json.dumps(reponse, ensure_ascii=False))
    return json.loads(texte, parse_float=lambda nombre: float(f"{float(nombre):.6g}"))


def trie(valeur):
    """La même valeur, chaque liste rangée."""
    if isinstance(valeur, dict):
        return {cle: trie(v) for cle, v in valeur.items()}
    if isinstance(valeur, list):
        return sorted((trie(v) for v in valeur), key=lambda v: json.dumps(v, sort_keys=True))
    return valeur


def variables(a, b, ou=""):
    """Où deux lectures d'une même réponse diffèrent, le rang dans une liste mis à part."""
    if a == b:
        return set()
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return {v for cle in a for v in variables(a[cle], b[cle], f"{ou}.{cle}")}
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        if trie(a) == trie(b):
            return {f"{ou}[] rangé autrement"}
        return {v for x, y in zip(a, b) for v in variables(x, y, f"{ou}[]")}
    return {ou}


def instants(reponse, ou=""):
    """Où une réponse dit l'instant où elle a été faite, un âge, ou le temps qu'elle a pris."""
    if isinstance(reponse, dict):
        for cle, valeur in reponse.items():
            yield from [f"{ou}.{cle}"] if cle in admis.INSTANTS else instants(valeur, f"{ou}.{cle}")
    elif isinstance(reponse, list):
        for valeur in reponse:
            yield from instants(valeur, f"{ou}[]")


# Au-delà, relire plusieurs fois de suite n'apprend rien de plus, et coûte des minutes.
LONGUE_MS = 5000


def relever(url, monde, sortie):
    """Chaque route cinq fois, en deux passages : un âge en secondes ne change pas entre deux lectures de suite, et un
    calcul prend parfois cinq fois le même temps. Celles qui écrivent sont lues après les autres. Une route qui prend plus de
    `LONGUE_MS` n'est lue qu'une fois par passage : sur Neo4j, quatre d'entre elles prenaient 85 % du temps."""
    monde = json.loads(Path(monde).read_text())
    verifier_interprojets(url, monde["ids"])
    avec_ses_notes(url, monde["ids"])
    remplir = parametres(monde)
    releve = {route: {"chemin": remplir(route), "codes": [], "durees": [], "variable": set()} for route in routes_lues()}
    for route, r in releve.items():
        r |= {"en_mots": en_mots(r["chemin"])} | voisins_de(url, route, r["chemin"])
    groupes = [[r for r in releve if r not in ECRIVENT], [r for r in releve if r in ECRIVENT]]
    for groupe in groupes:
        for r, encore in [(releve[route], n) for lectures in (3, 2) for route in groupe for n in range(lectures)]:
            if encore and r["durees"][-1] > LONGUE_MS:
                continue
            code, reponse, duree = demander("GET", url + r["chemin"], delai=300)
            reponse = lisible(reponse)
            r["codes"].append(code)
            r["durees"].append(duree)
            r["variable"] |= variables(r.setdefault("reponse", reponse), reponse) | set(instants(reponse))
        time.sleep(10)
    for r in releve.values():
        durees = r.pop("durees")
        r["mediane_ms"], r["max_ms"] = round(statistics.median(durees), 1), round(max(durees), 1)
        r["variable"] = sorted(r["variable"])
    Path(sortie).write_text(json.dumps(releve, ensure_ascii=False))
    print("codes :", dict(Counter(code for r in releve.values() for code in r["codes"])))
    for route, r in sorted(releve.items(), key=lambda r: -r[1]["mediane_ms"])[:20]:
        print(f"{r['mediane_ms']:9.1f} ms (max {r['max_ms']:.0f})  {r['codes'][0]}  {route}")
    for route, r in releve.items():
        if set(r["codes"]) != {200}:
            print(f"{r['codes']}  {route} : {str(r['reponse'])[:200]}")
    return 0
