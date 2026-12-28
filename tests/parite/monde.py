"""Le monde du banc : ce qui est écrit par les routes d'un serveur, et ce qu'on y cherchera."""
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

from serveur_po import demander

MODELE = "http://127.0.0.1:18182"
JOUR = "2026-12-24"
ECHEANCE = "2027-01-15T00:00:00Z"

# Ce qu'on cherche : deux mots chaque fois. Plusieurs textes disent le premier, un seul dit aussi le second,
# et aucun ne dit le second sans le premier. Deux moteurs de recherche trouvent alors les mêmes textes et
# mettent le même en tête, quelle que soit leur façon de ranger le reste.
DANS_LE_CODE = "shannon particle"
DANS_LES_NOTES = "boussole marine"
DANS_LES_DECISIONS = "moteur turbine"
DANS_LES_CONVERSATIONS = "journal boussole"

MOTS = (
    "journal index verrou reprise graphe session outil réponse fichier projet étape bascule lecture "
    "écriture porte copie arête nœud symbole vecteur canal jeton page file lot trace borne plan"
).split()


def dire(n):
    """Six mots, d'autres pour chaque texte."""
    return " ".join(random.Random(n).sample(MOTS, 6))


class Monde:
    """Ce qu'on écrit, et les identifiants que le serveur a donnés."""

    def __init__(self, url, suffixe):
        self.url, self.ids, self.refus, self.durees = url, {}, [], []
        self.nom = suffixe.strip("-")

    def cherches(self, deux_mots):
        """Les deux mots que l'on cherche. Celui qui désigne un seul texte est propre à chaque monde : le second le dit à
        l'envers."""
        commun, seul = deux_mots.split()
        seul = seul[::-1] if self.nom else seul
        self.ids[deux_mots] = f"{commun} {seul}"
        return commun, seul

    def dit(self, *mots):
        """Un texte de ce monde : le second y met son nom, pour que rien ne soit dit deux fois pareil."""
        return " ".join(mot for mot in (*mots, self.nom) if mot)

    def ecrire(self, methode, chemin, corps=None):
        code, lu, duree = demander(methode, self.url + chemin, corps or {})
        self.durees.append((duree, f"{methode} {chemin}"))
        if not 200 <= code < 300:
            self.refuser(f"{code} {methode} {chemin} : {str(lu)[:300]}")
            return {}
        return lu if isinstance(lu, dict) else {}

    def refuser(self, quoi):
        self.refus.append(quoi)
        print(quoi, file=sys.stderr)

    def creer(self, nom, chemin, corps):
        """Écrit une entité ; son identifiant est gardé sous ce nom."""
        self.ids[nom] = self.ecrire("POST", chemin, corps).get("id")
        return self.ids[nom]

    def lire(self, chemin, cle):
        """Une liste que le serveur donne, seule ou sous une clé."""
        lu = demander("GET", self.url + chemin)[1]
        return (lu if isinstance(lu, list) else lu.get(cle)) or [{}]

    def lire_le_code(self):
        """Au bout de 45 s, le serveur répond que la lecture continue ; le projet est daté quand elle est finie."""
        dit = self.ecrire("POST", f"/api/projects/{self.slug}/sync", self.de)
        fin = time.monotonic() + 1800
        while dit.get("status") == "running":
            if demander("GET", f"{self.url}/api/projects/{self.slug}")[1].get("last_synced"):
                return
            if time.monotonic() > fin:
                return self.refuser("le code n'a pas été lu en une demi-heure")
            time.sleep(2)

    def deposer(self, chemin, nom, texte, projet):
        """Envoie un fichier, comme un formulaire."""
        borne = "borne-du-banc"
        champ = f'--{borne}\r\ncontent-disposition: form-data; name='
        corps = f'{champ}"project_id"\r\n\r\n{projet}\r\n{champ}"file"; filename="{nom}"\r\n'
        corps += f"content-type: text/markdown\r\n\r\n{texte}\r\n--{borne}--\r\n"
        genre = f"multipart/form-data; boundary={borne}"
        code, lu, _ = demander("POST", self.url + chemin, corps.encode(), genre=genre)
        if code != 201:
            return self.refuser(f"{code} POST {chemin} : {str(lu)[:300]}")
        return (lu.get("document") or lu).get("id")

    def converser(self, projet, depot, *messages, **autres):
        """Une conversation, tenue jusqu'à la réponse au dernier message."""
        premier, *suite = messages
        demande = {"message": premier, "project_slug": projet, "cwd": depot, "provider": "essai"}
        demande |= {"model": "essai", "permission_mode": "bypassPermissions"} | autres
        ouverte = self.ecrire("POST", "/api/chat/sessions", demande).get("session_id")
        for tour, suivant in enumerate([*suite, None], 1):
            fin = time.monotonic() + 120
            while self.tours_finis(ouverte) < tour:
                if time.monotonic() > fin:
                    self.refuser(f"la conversation {ouverte} n'a pas fini son tour {tour}")
                    return ouverte
                time.sleep(0.5)
            if suivant:
                self.ecrire("POST", f"/api/chat/sessions/{ouverte}/messages", {"content": suivant})
        return ouverte

    def tours_finis(self, conversation):
        lu = demander("GET", f"{self.url}/api/chat/sessions/{conversation}/messages")[1]
        evenements = (lu.get("events") or lu.get("messages") or []) if isinstance(lu, dict) else []
        return sum((e.get("event_type") or e.get("type")) == "result" for e in evenements)


def peupler(url, depot, sortie, suffixe=""):
    """Un monde par les routes ; un second, sur la même base, prend un suffixe et son propre dépôt."""
    m = Monde(url, suffixe)
    m.slug, m.espace, m.depot = f"po{suffixe}", f"atelier{suffixe}", depot
    # Un fichier qui en importe d'autres et que d'autres importent.
    m.fichier = f"{depot}/src/notes/mod.rs"
    m.commit = m.ids["commit"] = ("b" if suffixe else "a") * 40
    # Les réglages avant le code : une fois lu et analysé, PO demande à un modèle quelles fonctionnalités il y voit, et un
    # accord donné entre-temps change qui répond.
    for domaine in (les_projets, les_reglages, le_code, l_espace, les_plans, les_notes, les_livraisons, les_competences,
                    les_protocoles, le_partage, le_reste, les_conversations):
        domaine(m)

    m.durees.sort(reverse=True)
    for duree, quoi in m.durees[:10]:
        print(f"{duree:10.0f} ms  {quoi}")
    monde = {"depot": depot, "slug": m.slug, "espace": m.espace, "fichier": m.fichier, "ids": m.ids}
    Path(sortie).write_text(json.dumps(monde, indent=1, ensure_ascii=False))
    print(f"{len(m.durees)} écritures, {len(m.refus)} refusées")
    return 1 if m.refus else 0


def attendre(url):
    """L'analyse du code de chaque projet a suivi sa dernière synchronisation : sinon un démarrage la refait."""
    lire = lambda chemin: demander("GET", f"{url}/api/workspaces{chemin}")[1]
    quand = lambda projet, cle: datetime.fromisoformat(projet.get(cle) or "1970-01-01T00:00:00Z")
    for _ in range(300):
        projets = [projet for espace in lire("?limit=100")["items"] for projet in lire(f"/{espace['slug']}/projects")]
        en_retard = [p["slug"] for p in projets if quand(p, "analytics_computed_at") < quand(p, "last_synced")]
        if not en_retard:
            return 0
        time.sleep(2)
    print(f"l'analyse n'a pas suivi : {', '.join(en_retard)}", file=sys.stderr)
    return 1


def avec_ses_notes(url, ids):
    """L'entretien fond parfois le skill du monde dans un autre, qui prend ses notes, ou le vide : on lit alors celui qui a la
    note du monde, et à défaut le premier qui tient quelque chose."""
    def membres(skill):
        dits = demander("GET", f"{url}/api/skills/{skill}/members")[1]
        return {membre["id"] for genre in ("notes", "decisions") for membre in dits.get(genre, [])}

    if ids["proche"] not in membres(ids["skill"]):
        skills = demander("GET", f"{url}/api/skills?project_id={ids['projet']}&limit=100")[1].get("items", [])
        tenus = {skill["id"]: membres(skill["id"]) for skill in skills}
        choix = [skill for skill, tient in tenus.items() if ids["proche"] in tient] + [skill for skill, tient in tenus.items() if tient]
        ids["skill"] = (choix or [ids["skill"]])[0]


def completer(url, monde):
    """Après le démarrage qui range : il a pu dissoudre le skill du monde, et sa décision n'est plus dans aucun. Celui qui
    tient maintenant les notes la reçoit."""
    ids = json.loads(Path(monde).read_text())["ids"]
    verifier_interprojets(url, ids)
    avec_ses_notes(url, ids)
    adresse = f"{url}/api/skills/{ids['skill']}/members"
    code, dit, _ = demander("POST", adresse, {"entity_type": "decision", "entity_id": ids["decision"]})
    if code >= 300:
        print(f"{code}  {adresse} : {dit}", file=sys.stderr)
    return int(code >= 300)


def les_projets(m):
    projet = {"name": m.slug.upper(), "slug": m.slug, "root_path": m.depot, "description": "le projet du banc"}
    m.projet = m.creer("projet", "/api/projects", projet)
    voisin = m.slug.replace("po", "voisin")
    m.creer("voisin", "/api/projects", {"name": voisin, "slug": voisin, "root_path": f"/tmp/{voisin}"})
    m.de = {"project_id": m.projet, "project_slug": m.slug}


def le_code(m):
    m.lire_le_code()
    # Deux fichiers qui changent ensemble plus que les autres : PO ne garde que les cinq cents premières paires.
    ensemble = [m.fichier, f"{m.depot}/src/notes/models.rs"]
    for n in range(10):
        corps = {"hash": f"{m.commit[0]}{n}" * 20, "message": f"feat: {n}", "author": "moi", "project_id": m.projet}
        m.ecrire("POST", "/api/commits", {**corps, "files_changed": ensemble})
    for chemin in (
        f"/api/projects/{m.slug}/backfill-touches",
        "/api/admin/update-fabric-scores",
        "/api/code/processes/detect",
        "/api/code/context-cards/refresh",
    ):
        m.ecrire("POST", chemin, m.de)
    m.ids["processus"] = m.lire(f"/api/code/processes?project_slug={m.slug}", "processes")[0].get("id")
    regles = [
        {"rule_type": "must_not_import", "source_pattern": "src/graph/**", "target_pattern": "src/api/**", "severity": "error"},
        {"rule_type": "no_circular", "source_pattern": "src/**", "severity": "warning"},
    ]
    for regle in regles:
        m.ecrire("POST", "/api/code/topology/rules", {"project_slug": m.slug, "description": "une règle", **regle})
    fusion = dict.fromkeys(("structural", "co_change", "knowledge", "pagerank", "bridge"), 0.2)
    poids = {"name": "mien", "description": "les imports", "edge_weights": {"IMPORTS": 1.0}, "fusion_weights": fusion}
    m.creer("profil", "/api/analysis-profiles", {"project_id": m.projet, **poids})


def l_espace(m):
    m.creer("espace", "/api/workspaces", {"name": m.espace.title(), "slug": m.espace, "metadata": {"tenu": "par le banc"}})
    m.ecrire("PATCH", f"/api/workspaces/{m.espace}", {"description": "ce qui va ensemble"})
    for un in (m.projet, m.ids["voisin"]):
        m.ecrire("POST", f"/api/workspaces/{m.espace}/projects", {"project_id": un})
    jalons = f"/api/workspaces/{m.espace}/milestones"
    bascule = {"title": "Bascule", "description": "Obrain sert", "target_date": ECHEANCE, "tags": ["obrain"]}
    m.creer("jalon_espace", jalons, bascule)
    clos = m.creer("jalon_espace_clos", jalons, {"title": "Copie"})
    m.ecrire("PATCH", f"/api/workspace-milestones/{clos}", {"status": "closed"})
    contrat = {"name": "API", "resource_type": "ApiContract", "file_path": "docs/api/reference.md", "version": "3.1"}
    contrat |= {"url": "https://example.org/api", "format": "openapi", "description": "ce que PO répond", "metadata": {"tenu": "à jour"}}
    contrat = m.creer("ressource", f"/api/workspaces/{m.espace}/resources", contrat)
    m.ecrire("POST", f"/api/resources/{contrat}/projects", {"project_id": m.projet, "relation": "implements"})
    composants = f"/api/workspaces/{m.espace}/components"
    serveur = {"name": "Serveur", "component_type": "Service", "tags": ["rust"], "description": "répond aux agents"}
    serveur = m.creer("composant", composants, serveur | {"runtime": "launchd", "config": {"port": 8080}})
    base = m.creer("base", composants, {"name": "Base", "component_type": "Database"})
    m.ecrire("PUT", f"/api/components/{serveur}/project", {"project_id": m.projet})
    lien = {"depends_on_id": base, "protocol": "embarquée", "required": True}
    m.ecrire("POST", f"/api/components/{serveur}/dependencies", lien)
    # Ce que les sources disent de l'architecture : PO le relève aussi de lui-même, mais plus tard.
    m.ecrire("POST", f"/api/workspaces/{m.espace}/topology/derive", {})


def les_reglages(m):
    """Un modèle de langage, et ce qu'une personne règle."""
    modele = {"id": "essai", "kind": "openai_compatible", "label": "Essai", "base_url": f"{MODELE}/v1"}
    modele |= {"default_model": "essai", "cost_source": "unknown", "credential_ref": "none", "context_window": 200000}
    if m.slug == "po":
        m.ecrire("POST", "/api/chat/providers", modele)
        m.ecrire("PUT", "/api/chat/llm-consents", {"provider_id": "essai", "origin": MODELE})
    m.ecrire("PUT", f"/api/projects/{m.slug}/llm-consent", {"provider_id": "essai", "origin": MODELE})
    m.ecrire("PUT", f"/api/projects/{m.slug}/llm-roles", {"executor": {"provider": "essai", "model": "essai"}})
    m.ecrire("PUT", f"/api/projects/{m.slug}/network-tools/origins", {"origin": "https://example.org"})
    plafonds = {"per_task_usd": 1.0, "per_run_usd": 9.0, "per_task_tokens": 100000, "per_run_tokens": 900000}
    essai = {"provider": "essai", "model": "essai"}
    m.ecrire("PUT", "/api/chat/model-aliases", [{"alias": "banc", **essai}])
    m.ecrire("PUT", "/api/chat/roles", {"executor": essai})
    regle = {"mode": "off", "rules": {"runner.simple": "banc"}, "fallback": ["banc"], "caps": plafonds}
    m.ecrire("PUT", "/api/chat/model-policy", regle)
    crochet = {"name": f"prévenir {m.slug}", "scope": "task", "on_status": "completed", "action_type": "emit_alert"}
    crochet |= {"description": "une alerte par tâche finie", "action_config": {"level": "warning"}}
    m.creer("crochet", "/api/lifecycle-hooks", {**crochet, "project_id": m.projet})
    # Une tâche ne dit pas son projet quand son état change : seul un crochet de tous les projets l'entend.
    m.creer("crochet_commun", "/api/lifecycle-hooks", crochet)


def cas_formulaires():
    return json.loads((Path(__file__).resolve().parents[1] / "fixtures/form-contract.json").read_text())


def plan_interprojets(m):
    """Deux tâches liées. On vérifie les valeurs initiales avant de tester les effacements."""
    plan = m.creer("plan_multi", "/api/plans", {
        "title": m.dit("Plan interprojets"), "description": "deux dépôts", "project_id": m.projet,
    })
    m.ecrire("PUT", f"/api/plans/{plan}/project", {"project_id": m.ids["voisin"]})
    route = f"/api/plans/{plan}/tasks"
    fixe = m.creer("tache_execution", route, {"description": "dépôt explicite", "tags": ["avant"]})
    herite = m.creer("tache_heritee", route, {"description": "dépôt du plan", "depends_on": [fixe]})
    for tache in (fixe, herite):
        m.ecrire("PUT", f"/api/tasks/{tache}/execution-project", {"project_id": m.projet})
    cas = cas_formulaires()
    route = f"/api/plans/{plan}/constraints"
    gardee = m.creer("contrainte_gardee", route, cas["constraint"])
    effacee = m.creer("contrainte_effacee", route, cas["constraint"])
    verifier_interprojets(m.url, m.ids, avant=True)

    # La présence d'un champ obsolète doit invalider toute l'écriture.
    for methode, chemin, corps in (
        ("POST", route, {**cas["constraint"], "severity": "critical"}),
        ("PATCH", f"/api/constraints/{gardee}", {"enforced_by": "ne doit pas être écrit", "severity": "high"}),
    ):
        code, _, _ = demander(methode, m.url + chemin, corps)
        if code != 422:
            m.refuser(f"{methode} avec severity : 422 attendu, reçu {code}")
    m.ecrire("DELETE", f"/api/tasks/{herite}/execution-project")
    m.ecrire("PATCH", f"/api/tasks/{fixe}", cas["task_tags_clear"])
    m.ecrire("PATCH", f"/api/constraints/{effacee}", cas["constraint_clear"])
    verifier_interprojets(m.url, m.ids)


def verifier_interprojets(url, ids, avant=False):
    """À chaque réouverture et après chaque copie, même si les deux serveurs se trompent de la même façon."""
    def exiger(ok, objet):
        if not ok:
            raise ValueError(f"{url} : contrat interprojets non respecté ({objet})")

    def lire(chemin, genre=dict):
        code, lu, _ = demander("GET", url + chemin)
        exiger(code == 200 and isinstance(lu, genre), f"GET {chemin} : {code}, {type(lu).__name__}")
        return lu

    projet, voisin = ids["projet"], ids["voisin"]
    plan, fixe, herite = ids["plan_multi"], ids["tache_execution"], ids["tache_heritee"]
    gardee, effacee = ids["contrainte_gardee"], ids["contrainte_effacee"]
    cles = (projet, voisin, plan, fixe, herite, gardee, effacee)
    exiger(all(isinstance(i, str) and i for i in cles) and len(set(cles)) == len(cles), "identifiants du monde")

    def membres(lus):
        exiger(isinstance(lus, list) and len(lus) == 2 and {p["id"] for p in lus} == {projet, voisin},
               "deux appartenances distinctes")

    detail = lire(f"/api/plans/{plan}")
    exiger(detail["plan"]["id"] == plan and detail["plan"]["project_id"] == voisin, "projet principal")
    membres(lire(f"/api/plans/{plan}/project", list))
    taches = {t["task"]["id"]: t for t in detail["tasks"]}
    exiger(len(detail["tasks"]) == 2 and taches.keys() == {fixe, herite}, "tâches du plan")
    for tache, explicite, dependances in ((fixe, projet, []), (herite, projet if avant else None, [fixe])):
        route = f"/api/tasks/{tache}"
        effectif = explicite or voisin
        choix = lire(route + "/execution-project")
        membres(choix["projects"])
        exiger(choix["project_id"] == explicite and choix["effective_project_id"] == effectif, f"cible de {tache}")
        lieu = lire(route + "/plan")
        exiger(lieu["task_id"] == tache and lieu["plan_id"] == plan and lieu["project"]["id"] == effectif,
               f"projet résolu de {tache}")
        for vue in (lire(route), taches[tache]):
            exiger(vue["task"]["id"] == tache and vue["depends_on"] == dependances, f"dépendances de {tache}")
            if tache == fixe:
                exiger(vue["task"]["tags"] == (["avant"] if avant else []), f"étiquettes de {tache}")

    contraintes = {c["id"]: c for c in detail["constraints"]}
    exiger(len(detail["constraints"]) == 2 and contraintes.keys() == {gardee, effacee}, "contraintes du plan")
    modele = cas_formulaires()["constraint"]
    for cle in (gardee, effacee):
        attendu = dict(modele, id=cle)
        if cle == effacee and not avant:
            attendu["enforced_by"] = None
        for vue in (lire(f"/api/constraints/{cle}"), contraintes[cle]):
            exiger(all(vue[k] == v for k, v in attendu.items()) and "severity" not in vue, f"contrainte {cle}")
    print(f"{url} : plan {plan}, tâches, dépendances et contraintes vérifiés (avant effacement : {avant})")


def les_plans(m):
    m.plans, m.taches = [], []
    for n in range(20):
        corps = {"title": f"Plan {n}", "description": "porter un domaine", "priority": n, "project_id": m.projet}
        contrainte = {"constraint_type": "performance", "description": "rien ne croît avec N", "enforced_by": "un banc"}
        corps["constraints"] = [contrainte]
        m.plans.append(m.creer("plan", "/api/plans", corps))
    # Le contexte d'une tâche cherche dans le code ce que disent son titre et sa description.
    cherche = dict(zip(("title", "description"), DANS_LE_CODE.split()))
    for n in range(200):
        corps = {
            "title": f"Tâche {n}",
            "description": "écrire, tester, relire",
            "priority": n % 10,
            "tags": ["obrain", f"t{n % 7}"],
            "acceptance_criteria": ["les tests passent"] * ((n + 1) % 3),
            "affected_files": [m.fichier],
            "estimated_complexity": n % 10 + 1,
            "estimated_minutes": 30,
            "due_date": ECHEANCE[:10],
            "steps": [{"description": "un", "verification": "relu"}, {"description": "deux"}],
            "depends_on": [m.taches[n - 20]] if n >= 20 else None,
        }
        corps |= cherche if n == 0 else {}
        m.taches.append(m.creer("tache", f"/api/plans/{m.plans[n % 20]}/tasks", corps))
    m.ids |= {"plan": m.plans[0], "tache": m.taches[0], "tache_suivante": m.taches[20]}
    plan_interprojets(m)

    m.ids["etape"] = m.lire(f"/api/tasks/{m.taches[0]}/steps", "steps")[0].get("id")
    m.ecrire("PATCH", f"/api/steps/{m.ids['etape']}", {"status": "completed"})
    for n, tache in enumerate(m.taches[:60]):
        m.ecrire("PATCH", f"/api/tasks/{tache}", {"status": "in_progress", "assigned_to": f"agent-{n % 3}"})
        fini = {"status": "completed" if n % 9 else "failed", "actual_complexity": n % 10 + 1}
        m.ecrire("PATCH", f"/api/tasks/{tache}", fini)
    # Un plan en cours, sur une tâche : ce que dit le contexte d'une session.
    m.ecrire("PATCH", f"/api/plans/{m.plans[1]}", {"status": "in_progress"})
    m.ecrire("PATCH", f"/api/tasks/{m.taches[61]}", {"status": "in_progress"})
    contrainte = {"constraint_type": "security", "description": "rien en clair", "enforced_by": "la relecture"}
    m.creer("contrainte", f"/api/plans/{m.plans[0]}/constraints", contrainte)
    m.creer("declencheur_de_plan", f"/api/plans/{m.plans[0]}/triggers", {"trigger_type": "webhook", "config": {}})
    m.ecrire("PUT", "/api/day-plan", {"date": JOUR, "ids": m.taches[:3]})

    commun, seul = m.cherches(DANS_LES_DECISIONS)
    choix = [
        ("Un index par domaine", f"les lectures ne touchent pas le {commun}", ["tout relire"]),
        (f"Un {commun} et sa {seul}", "le premier d'une recherche", []),
        ("Un seul écrivain", f"le {commun} finit ce qui est coupé, {DANS_LE_CODE} compris", ["un verrou"]),
    ]
    m.decisions = []
    for n, (dite, raison, autres) in enumerate(choix):
        corps = {"description": m.dit(dite), "rationale": raison, "alternatives": autres, "chosen_option": dite}
        m.decisions.append(m.creer("decision", f"/api/tasks/{m.taches[n]}/decisions", corps))
        touche = {"entity_type": "File", "entity_id": m.fichier, "impact_description": "le socle"}
        m.ecrire("POST", f"/api/decisions/{m.decisions[n]}/affects", touche)
    for decision in m.decisions[:2]:
        m.ecrire("PATCH", f"/api/decisions/{decision}", {"status": "accepted"})
    m.ids["decision"] = m.decisions[0]


def les_notes(m):
    genres = ["gotcha", "guideline", "pattern", "context", "tip"]
    sources = ["src/notes/mod.rs", "src/lib.rs", "src/main.rs", "src/plan/mod.rs", "src/chat/mod.rs"]
    commun, seul = m.cherches(DANS_LES_NOTES)
    m.notes = []
    for n in range(300):
        corps = {
            "project_id": m.projet,
            "note_type": genres[n % 5],
            "content": m.dit(f"Note {n} :", dire(n), commun * (n % 60 == 7), seul * (n == 127)),
            "importance": ["low", "medium", "high", "critical"][n % 4],
            "tags": ["obrain", f"n{n % 11}"],
        }
        m.notes.append(m.creer("note", "/api/notes", corps))
    m.ids["note"] = m.notes[0]
    for n, note in enumerate(m.notes[:80]):
        lien = {"entity_type": "file", "entity_id": f"{m.depot}/{sources[n % 5]}"}
        m.ecrire("POST", f"/api/notes/{note}/links", lien)
    for porteur in (("task", m.taches[0]), ("plan", m.plans[0])):
        m.ecrire("POST", f"/api/notes/{m.notes[1]}/links", dict(zip(("entity_type", "entity_id"), porteur)))
    for n in range(10, 14):
        m.ecrire("PATCH", f"/api/notes/{m.notes[n]}", {"status": "needs_review"})
    # Presque le même texte : des synapses les relient, et l'entretien garde la compétence qui les réunit.
    m.proches = []
    for n in range(6):
        corps = {"project_id": m.projet, "note_type": "pattern", "content": m.dit("Porter :", dire(500), str(n)), "importance": "high"}
        m.proches.append(m.creer("proche", "/api/notes", corps))
    # Un skill dit à quel code tiennent ses notes, et se réveille sur ces fichiers.
    for note in m.proches:
        m.ecrire("POST", f"/api/notes/{note}/links", {"entity_type": "file", "entity_id": m.fichier})
    # Une affirmation sur le code, et une note qui en remplace une autre, attachée au code qu'elle a lu.
    regle = {"check_type": "exists", "target": f"file:{m.fichier}"}
    affirmation = {"project_id": m.projet, "note_type": "assertion", "content": m.dit("Le module des notes existe.")}
    m.creer("affirmation", "/api/notes", affirmation | {"assertion_rule": regle})
    lue = {"entity_type": "file", "entity_id": m.fichier, "signature_hash": "5" * 64, "body_hash": "b" * 64}
    revue = {"project_id": m.projet, "note_type": "tip", "content": m.dit("Note 14, revue :", dire(14)), "anchors": [lue]}
    m.creer("note", f"/api/notes/{m.notes[14]}/supersede", revue | {"importance": "high", "tags": ["obrain", "revue"]})
    m.ecrire("POST", f"/api/notes/{m.notes[15]}/confirm")
    m.ecrire("POST", f"/api/notes/{m.notes[16]}/invalidate", {"reason": "le code a changé"})
    # Des notes de personne : elles valent pour tous les projets.
    communes = []
    for n in range(4):
        corps = {"note_type": "guideline", "content": f"Partout, {m.slug} {n} : {dire(400 + n)}.", "importance": "high"}
        communes.append(m.creer("commune", "/api/notes", corps))
    m.ecrire("PUT", "/api/knowledge/pinned-notes", {"note_ids": communes[:2]})
    m.ecrire("PUT", f"/api/knowledge/pinned-notes?project={m.slug}", {"note_ids": m.notes[2:4]})


def les_livraisons(m):
    release = {"version": "1.0.0", "title": "Première", "description": "tout ce qui est porté", "target_date": ECHEANCE}
    release = m.creer("release", f"/api/projects/{m.projet}/releases", release)
    jalons = f"/api/projects/{m.projet}/milestones"
    jalon = m.creer("jalon", jalons, {"title": "Jalon", "description": "une étape", "target_date": ECHEANCE})
    clos = m.creer("jalon_clos", jalons, {"title": "Fini"})
    m.ecrire("PATCH", f"/api/milestones/{clos}", {"status": "closed", "closed_at": f"{JOUR}T08:30:00Z"})
    for tache in m.taches[:30]:
        for porteur in (f"releases/{release}", f"milestones/{jalon}", f"workspace-milestones/{m.ids['jalon_espace']}"):
            m.ecrire("POST", f"/api/{porteur}/tasks", {"task_id": tache})
    for porteur in (f"milestones/{jalon}", f"workspace-milestones/{m.ids['jalon_espace']}"):
        m.ecrire("POST", f"/api/{porteur}/plans", {"plan_id": m.plans[0]})
    corps = {"hash": m.commit, "message": "feat: un", "author": "moi", "project_id": m.projet, "files_changed": [m.fichier]}
    m.ecrire("POST", "/api/commits", corps)
    for porteur in (f"tasks/{m.taches[0]}", f"plans/{m.plans[0]}", f"releases/{release}"):
        m.ecrire("POST", f"/api/{porteur}/commits", {"commit_hash": m.commit})
    m.ecrire("PATCH", f"/api/releases/{release}", {"status": "released", "released_at": f"{JOUR}T09:00:00Z"})
    recette = {"name": "recette", "kind": "staging", "url": "https://recette.example.org", "description": "avant la production"}
    recette["config"] = {"replicas": 2}
    recette = m.creer("environnement", f"/api/projects/{m.projet}/environments", recette)
    for etat in ("failed", "succeeded"):
        corps = {"version": "1.0.0", "commit_sha": m.commit, "status": etat, "notes": etat}
        m.ecrire("POST", f"/api/environments/{recette}/deployments", corps)


def les_competences(m):
    """Les skills, les personas et les graphes de fonctionnalités."""
    corps = {"project_id": m.projet, "name": "Porter un domaine", "tags": ["obrain"], "description": "d'un moteur à l'autre"}
    m.skill = m.creer("skill", "/api/skills", corps)
    motif = {"pattern_type": "regex", "pattern_value": "porter", "confidence_threshold": 0.5}
    m.ecrire("PUT", f"/api/skills/{m.skill}", {"trigger_patterns": [motif]})
    membres = [("note", note) for note in m.proches] + [("decision", m.decisions[0])]
    for genre, membre in membres:
        m.ecrire("POST", f"/api/skills/{m.skill}/members", {"entity_type": genre, "entity_id": membre})
    m.creer("publie", "/api/registry/publish", {"skill_id": m.skill, "project_id": m.projet})
    # Le même, reçu par un autre projet.
    paquet = demander("GET", f"{m.url}/api/skills/{m.skill}/export")[1]
    recu = m.ecrire("POST", "/api/skills/import", {"project_id": m.ids["voisin"], "package": paquet})
    m.ids["skill_recu"] = recu.get("skill_id")

    corps = {"name": "démarrage", "project_id": m.projet, "entry_function": "start_server", "depth": 3}
    graphe = m.creer("graphe", "/api/feature-graphs/auto-build", corps)
    main = {"name": "à la main", "description": "ce que quelqu'un y met", "project_id": m.projet}
    main = m.creer("graphe_main", "/api/feature-graphs", main)
    for genre, entite in (("file", m.fichier), ("function", "start_server"), ("struct", "AssertionRule")):
        m.ecrire("POST", f"/api/feature-graphs/{main}/entities", {"entity_type": genre, "entity_id": entite})

    ancien = m.creer("persona_mere", "/api/personas", {"project_id": m.projet, "name": "Ancienne", "description": "d'avant"})
    m.creer("persona_commune", "/api/personas", {"name": f"De partout {m.slug}", "description": "sans projet"})
    corps = {"project_id": m.projet, "name": "Porteur", "description": "porte les domaines", "complexity_default": "medium"}
    corps |= {"timeout_secs": 600, "max_cost_usd": 1.5, "model_preference": "essai", "system_prompt_override": "Tu portes."}
    m.persona = persona = m.creer("persona", "/api/personas", corps)
    m.ecrire("POST", f"/api/personas/{persona}/files", {"file_path": m.fichier, "weight": 0.8})
    m.ecrire("POST", f"/api/personas/{persona}/functions", {"function_name": "start_server", "weight": 0.7})
    for lien, poids in ((f"notes/{m.notes[0]}", 0.5), (f"decisions/{m.decisions[0]}", 0.6), (f"skills/{m.skill}", 0.4),
                        (f"extends/{ancien}", 0.3), (f"feature-graphs/{graphe}", 0.2)):
        m.ecrire("POST", f"/api/personas/{persona}/{lien}", {"weight": poids})


def les_protocoles(m):
    debut = {"name": "debut", "state_type": "start", "description": "on ouvre", "action": "lire le diff"}
    debut |= {"prompt_fragment": "Lis d'abord.", "available_tools": ["Read"], "forbidden_actions": ["Bash"]}
    etats = [debut, {"name": "fin", "state_type": "terminal"}]
    passage = [{"from_state": "debut", "to_state": "fin", "trigger": "ok", "guard": "tout est lu"}]
    relire = {"project_id": m.projet, "name": "Relire", "description": "une relecture", "states": etats, "transitions": passage}
    relire["relevance_vector"] = {"phase": 0.7, "structure": 0.4, "domain": 0.5, "resource": 0.6, "lifecycle": 0.8}
    relire = m.ids["protocole"] = m.ecrire("POST", "/api/protocols/compose", relire).get("protocol_id")
    fini = m.creer("run_fini", f"/api/protocols/{relire}/runs", {"task_id": m.taches[0]})
    m.ecrire("POST", f"/api/protocols/runs/{fini}/transition", {"trigger": "ok"})
    # Un protocole dont une étape en ouvre un autre : son passage a un enfant.
    etats = [etats[0], {"name": "relecture", "sub_protocol_id": relire}, etats[1]]
    passages = [{"from_state": "debut", "to_state": "relecture", "trigger": "relire"},
                {"from_state": "relecture", "to_state": "fin", "trigger": "ok"}]
    publier = {"project_id": m.projet, "name": "Publier", "states": etats, "transitions": passages}
    publier = m.ecrire("POST", "/api/protocols/compose", publier).get("protocol_id")
    m.creer("run", f"/api/protocols/{publier}/runs", {"plan_id": m.plans[0], "task_id": m.taches[1]})
    m.ecrire("POST", f"/api/protocols/runs/{m.ids['run']}/transition", {"trigger": "relire"})
    m.ecrire("POST", f"/api/personas/{m.persona}/protocols/{relire}", {"weight": 0.9})
    m.ecrire("PUT", f"/api/protocols/{relire}", {
        "trigger_mode": "event", "trigger_config": {"events": ["post_import"], "conditions": ["toujours"]}})
    corps = {"name": f"à la relecture {m.slug}", "protocol_id": relire, "entity_type_pattern": "Task", "project_scope": m.projet}
    corps |= {"action_pattern": "StatusChanged", "payload_conditions": {"new_status": "blocked"}}
    m.creer("declencheur", "/api/event-triggers", corps)


def le_partage(m):
    """Une note partagée, une que l'on propose, une retirée."""
    m.ecrire("POST", f"/api/projects/{m.slug}/sharing/enable")
    m.ecrire("PUT", f"/api/projects/{m.slug}/sharing/policy", {"mode": "suggest", "min_shareability_score": 0.1})
    m.ecrire("PUT", f"/api/notes/{m.notes[4]}/sharing/consent", {"consent": "explicit_allow"})
    m.ecrire("POST", f"/api/projects/{m.slug}/sharing/retract", {"note_id": m.notes[5], "reason": "trop précise"})


def le_reste(m):
    # Le protocole que PO cherche par son nom : une RFC y ouvre un passage.
    etats = [{"name": "draft", "state_type": "start"}, {"name": "accepted", "state_type": "terminal"}]
    passage = [{"from_state": "draft", "to_state": "accepted", "trigger": "accept"}]
    vie = {"project_id": m.projet, "name": "rfc-lifecycle", "states": etats, "transitions": passage}
    m.ecrire("POST", "/api/protocols/compose", vie)
    corps = {"title": "Un index par domaine", "tags": ["obrain"], "project_id": m.projet}
    corps["sections"] = [{"title": "Pourquoi", "content": "lire sans toucher la base"}]
    m.creer("rfc", "/api/rfcs", corps)
    m.ids["document"] = m.deposer("/api/documents", "lisez.md", "# Lisez\n\nLe journal, puis les index.\n", m.projet)
    for chemin in (
        "/api/notes/update-staleness",
        "/api/notes/update-energy",
        "/api/admin/backfill-synapses",
        "/api/admin/detect-skills",
        "/api/admin/skill-maintenance",
        f"/api/admin/deep-maintenance/{m.projet}",
        f"/api/personas/detect?project_id={m.projet}",
        f"/api/personas/maintain?project_id={m.projet}",
    ):
        m.ecrire("POST", chemin, m.de)


def les_conversations(m):
    commun, seul = m.cherches(DANS_LES_CONVERSATIONS)
    ouverte = m.ids["conversation"] = m.converser(m.slug, m.depot, m.dit(f"Où est écrit le {commun} ?"), "Et les index ?")
    ailleurs = {"workspace_slug": m.espace, "add_dirs": [f"{m.depot}/src/plan"]}
    autre = m.dit(f"La {seul} dit-elle où est le {commun} ?")
    m.ids["autre_conversation"] = m.converser(m.slug, m.depot, autre, **ailleurs)
    # Ce qui est fini, et ce qui est en cours : une conversation dit sur quoi elle travaille.
    porteurs = [("Plan", m.plans[0]), ("Task", m.taches[0]), ("Plan", m.plans[1]), ("Task", m.taches[61])]
    for genre, porteur in porteurs:
        m.ecrire("POST", f"/api/chat/sessions/{ouverte}/associate", {"entity_type": genre, "entity_id": porteur})
    parle_de = [{"entity_type": "File", "entity_id": m.fichier}, {"entity_type": "Function", "entity_id": "start_server"}]
    m.ecrire("POST", f"/api/chat/sessions/{ouverte}/discussed", {"entities": parle_de})
    for genre, cible, roles in (("plan", m.plans[0], ["focus"]), ("note", m.notes[0], ["mention"])):
        ancre = {"target_type": genre, "target_id": cible, "roles": roles, "snapshot_name": genre}
        ancre |= {"snapshot_path": m.fichier, "snapshot_type": "gotcha", "rev": m.commit}
        m.ecrire("POST", f"/api/chat/sessions/{ouverte}/anchors", ancre)
