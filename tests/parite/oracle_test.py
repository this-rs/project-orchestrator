#!/usr/bin/env python3
"""L'oracle refuse ce qui n'est pas une preuve : chaque test abîme un relevé, et la route doit devenir rouge.

    python3 tests/parite/oracle_test.py
"""
import contextlib
import copy
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import exceptions as admis
import lectures
from depot import git, preparer
from formes import formes, schema
from lectures import lisible, trie
from monde import Monde, avec_ses_notes, cas_formulaires, plan_interprojets, verifier_interprojets
from oracle import ecarts, juger, rapprocher, vides
from rejouer import adresses, relever_deux_fois, routeur, verdict

ROUTE = "/api/tasks"
RECHERCHE = "/api/code/search"
MOTEURS = {"[].score": "une échelle"}


def lu(reponse, codes=(200,) * 5, variable=()):
    return {"codes": list(codes), "reponse": reponse, "variable": list(variable), "mediane_ms": 1.0}


def trouves(*notes_et_chemins):
    """La réponse d'une recherche dans le code : ses résultats, à plat et classés."""
    hits = [{"document": {"path": chemin, "imports": ["b", "a"]}, "score": note} for note, chemin in notes_et_chemins]
    classes = [{"path": chemin, "rank": n, "score": note} for n, (note, chemin) in enumerate(notes_et_chemins, 1)]
    return {"hits": hits, "ranked": {"items": classes, "total_candidates": len(hits)}}


class DepotDuBanc(unittest.TestCase):
    def test_amont_local_sur_un_checkout_partiel_en_retard(self):
        with tempfile.TemporaryDirectory() as temporaire:
            racine = Path(temporaire) / "dossier avec espaces"
            racine.mkdir()
            source = racine / "source"
            checkout = racine / "checkout"
            git(racine, "init", "-q", "--initial-branch=main", str(source))

            def ajouter(n):
                (source / "preuve").write_text(str(n))
                git(source, "add", "preuve")
                git(source, "-c", "user.name=Banc", "-c", "user.email=banc@example.org",
                    "commit", "-qm", str(n))

            for n in range(4):
                ajouter(n)
            git(racine, "clone", "-q", "--no-local", "--depth=3", str(source), str(checkout))
            git(checkout, "checkout", "-q", "--detach", "HEAD~1")
            self.assertEqual(git(checkout, "rev-list", "--count", "HEAD..origin/main"), "1")
            premier = preparer(checkout, racine)
            ajouter(4)
            second = preparer(checkout, racine, retour=True)
            self.assertNotEqual(premier, second)
            for depot in (premier, second):
                git(depot, "fetch", "--quiet")
                self.assertEqual(git(depot, "rev-list", "--count", "HEAD..origin/main"), "0")
                self.assertEqual(git(depot, "rev-list", "HEAD"), git(checkout, "rev-list", "HEAD"))
                self.assertEqual((depot / "preuve").read_text(), "2")
            self.assertEqual(git(checkout, "rev-list", "--count", "HEAD..origin/main"), "1")
            git(checkout, "checkout", "-q", "--detach", "origin/main")
            with self.assertRaises(RuntimeError):
                preparer(checkout, racine, retour=True)

    def test_une_alerte_qui_change_reste_un_ecart(self):
        alerte = {"id": "a", "alert_type": "git_drift", "last_seen": "2026-12-27T02:25:30Z"}
        for champ in ("id", "last_seen"):
            gauche = lu({"items": [alerte]})
            droite = lu({"items": [{**alerte, champ: "autre"}]})
            route = "/api/alerts"
            verdicts = list(juger({route: gauche}, {route: droite}, [route]))
            self.assertEqual(verdicts[0][1:3], ("valeur", None))

    def test_alertes_et_attention_comparent_aussi_les_dates_et_les_identifiants(self):
        date = "2026-12-27T02:25:30Z"
        for route, liste, entree in (
            ("/api/alerts", "items", dict(id="a", alert_type="git_drift", created_at=date,
                                         first_seen=date, last_seen=date, occurrence_count=3, priority=1.25)),
            ("/api/attention", "thinking", dict(id="a", since=date)),
        ):
            def verdict(avant, apres):
                a, b = (lu({liste: [valeur]}) for valeur in (avant, apres))
                return next(juger({route: a}, {route: b}, [route]))[1:3]

            self.assertEqual(verdict(entree, entree), ("identique", ""))
            for champ, valeur in entree.items():
                with self.subTest(route=route, champ=champ):
                    autre = 4 if isinstance(valeur, (int, float)) else "2026-12-28T02:25:30Z" if valeur == date else "b"
                    modifiee = {**entree, champ: autre}
                    incomplete = {cle: v for cle, v in entree.items() if cle != champ}
                    for variante in (modifiee, incomplete):
                        self.assertEqual(verdict(entree, variante), ("valeur", None))
                        self.assertEqual(verdict(variante, entree), ("valeur", None))


class Interprojets(unittest.TestCase):
    ids = dict(projet="a", voisin="b", plan_multi="p", tache_execution="x", tache_heritee="y",
               contrainte_gardee="c", contrainte_effacee="d")

    def reponses(self, avant=False):
        membres = [{"id": "b"}, {"id": "a"}]
        r = {"/api/plans/p/project": membres}
        for tache, choix, liens in (("x", "a", []), ("y", "a" if avant else None, ["x"])):
            route = "/api/tasks/" + tache
            r[route] = {"task": {"id": tache, "tags": ["avant"] if avant and tache == "x" else []}, "depends_on": liens}
            r[route + "/execution-project"] = {"project_id": choix, "effective_project_id": choix or "b",
                                                 "projects": list(reversed(membres))}
            r[route + "/plan"] = {"task_id": tache, "plan_id": "p", "project": {"id": choix or "b"}}
        for cle in ("c", "d"):
            r["/api/constraints/" + cle] = dict(cas_formulaires()["constraint"], id=cle)
        if not avant:
            r["/api/constraints/d"]["enforced_by"] = None
        r["/api/plans/p"] = dict(plan={"id": "p", "project_id": "b"},
                                 tasks=copy.deepcopy([r["/api/tasks/y"], r["/api/tasks/x"]]),
                                 constraints=copy.deepcopy([r["/api/constraints/c"], r["/api/constraints/d"]]))
        return r

    def verifier(self, reponses, avant=False, code=200):
        def get(methode, adresse):
            self.assertEqual(methode, "GET")
            return code, reponses[adresse.removeprefix("http://serveur")], 1.0

        with mock.patch("monde.demander", side_effect=get) as lire, contextlib.redirect_stdout(io.StringIO()):
            verifier_interprojets("http://serveur", self.ids, avant)
            self.assertEqual(lire.call_count, len(reponses))

    def test_chaque_etat_a_ses_propres_attendus(self):
        for avant in (True, False):
            with self.subTest(avant=avant):
                self.verifier(self.reponses(avant), avant)
                with self.assertRaises(ValueError):
                    self.verifier(self.reponses(avant), not avant)

    def test_les_ecritures_attendent_le_refus_de_severity(self):
        for recu in (422, 200):
            monde = Monde("http://serveur", "")
            monde.projet, monde.ids = "a", {"projet": "a", "voisin": "b"}
            crees = iter("pxycd")
            etats = [self.reponses(True), self.reponses(False)]
            effacements = []

            def echange(methode, adresse, corps=None):
                chemin = adresse.removeprefix(monde.url)
                if methode == "GET":
                    return 200, etats[bool(effacements)][chemin], 1.0
                if "severity" in corps:
                    return recu, {}, 1.0
                if methode == "POST":
                    return 201, {"id": next(crees)}, 1.0
                if methode in ("DELETE", "PATCH"):
                    effacements.append((methode, chemin, corps))
                return 204, {}, 1.0

            with mock.patch("monde.demander", side_effect=echange), contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                plan_interprojets(monde)
            self.assertEqual(monde.ids, self.ids)
            self.assertEqual(len(monde.refus), 0 if recu == 422 else 2)
            self.assertEqual(effacements, [
                ("DELETE", "/api/tasks/y/execution-project", {}),
                ("PATCH", "/api/tasks/x", {"tags": []}),
                ("PATCH", "/api/constraints/d", {"enforced_by": ""}),
            ])

    def test_la_meme_perte_sur_deux_serveurs_reste_une_perte(self):
        for chemin, abimer in (
            ("/api/plans/p/project", lambda v: v.append({"id": "a"})),
            ("/api/plans/p", lambda v: v["plan"].update(project_id="a")),
            ("/api/tasks/x/execution-project", lambda v: v.update(project_id=None, effective_project_id="b")),
            ("/api/tasks/y/execution-project", lambda v: v.update(project_id="b")),
            ("/api/tasks/y/execution-project", lambda v: v.pop("project_id")),
            ("/api/tasks/y/plan", lambda v: v["project"].update(id="a")),
            ("/api/tasks/y", lambda v: v.update(depends_on=[])),
            ("/api/tasks/x", lambda v: v["task"].update(tags=["avant"])),
            ("/api/constraints/c", lambda v: v.update(enforced_by=None)),
            ("/api/constraints/d", lambda v: v.pop("enforced_by")),
            ("/api/constraints/d", lambda v: v.update(enforced_by="")),
            ("/api/plans/p", lambda v: v["constraints"][0].update(severity="high")),
        ):
            with self.subTest(chemin=chemin):
                r = self.reponses()
                abimer(r[chemin])
                with self.assertRaises((ValueError, KeyError)):
                    self.verifier(r)
        with self.assertRaises(ValueError):
            self.verifier(self.reponses(), code=500)


class Oracle(unittest.TestCase):
    def jugement(self, source, copie, route=ROUTE):
        """La classe de cette route, et si elle passe."""
        ((_, classe, raison, _),) = juger({route: source}, {route: copie}, [route])
        return classe, raison is not None

    def refuse(self, classe, source, copie, route=ROUTE):
        self.assertEqual(self.jugement(source, copie, route), (classe, False))

    def admet(self, classe, source, copie, route=ROUTE):
        self.assertEqual(self.jugement(source, copie, route), (classe, True))

    def test_les_memes_reponses_passent(self):
        dites = lu({"items": [{"id": "a", "note": 0.3}], "total": 1})
        self.admet("identique", dites, copy.deepcopy(dites))

    def test_une_reponse_est_lue_a_six_chiffres_et_sans_tirage(self):
        cite = '<untrusted_data id="{}" source="note">'
        dite = {"note": 0.1 + 0.2, "prompt": cite.format("0123456789abcdef" * 2), "total": 1234567890}
        relue = {"note": 0.3, "prompt": cite.format("fedcba9876543210" * 2), "total": 1234567890}
        self.assertEqual(lisible(dite), lisible(relue))
        self.assertNotEqual(lisible({"note": 0.300001}), lisible({"note": 0.3}))
        self.assertNotEqual(lisible(cite.format("a" * 32)), lisible(cite.format("a" * 31)))

    def test_ce_qui_manque_a_une_reponse_se_voit(self):
        entier = {"types": ["CALLS", "DEPENDS_ON"], "volumes": {"CALLS": 7, "DEPENDS_ON": 4}}
        perdu = copy.deepcopy(entier)
        del perdu["volumes"]["DEPENDS_ON"]
        self.refuse("valeur", lu(entier), lu(perdu), "/api/graph/schema")
        perdu["volumes"]["DEPENDS_ON"] = 3
        self.refuse("valeur", lu(entier), lu(perdu), "/api/graph/schema")

    def test_deux_pannes_ne_sont_pas_un_accord(self):
        panne = lu({"error": "la même"}, (500,) * 5)
        self.refuse("panne", panne, panne)
        self.refuse("panne", lu(["a"]), panne)

    def test_un_code_qui_change_se_voit(self):
        self.refuse("instable", lu(["a"]), lu(["a"], (200, 408, 200, 200, 200)))
        self.refuse("instable", lu(["a"], (200, 200, 200, 200, 503)), lu(["a"]))

    def test_un_refus_doit_etre_celui_qui_est_ecrit(self):
        absente = lu({"error": "absente"}, (404,) * 5)
        self.refuse("état", absente, absente)
        attendue = next(route for route, (code, _) in admis.NEGATIFS.items() if code == 404)
        self.admet("refus attendu", absente, absente, attendue)
        self.refuse("valeur", absente, lu({"error": "autre"}, (404,) * 5), attendue)
        self.refuse("état", lu(["a"]), lu(["a"]), attendue)
        self.refuse("état", lu(["a"]), absente)

    def test_deux_reponses_vides_ne_prouvent_rien(self):
        vide = lu({"items": [], "total": 0, "limit": 50, "offset": 0, "has_more": False})
        self.refuse("muette", vide, vide)
        dite_muette = next(iter(admis.MUETTES))
        self.admet("muette", vide, vide, dite_muette)
        self.refuse("exception", lu(["a"]), lu(["a"]), dite_muette)
        self.refuse("valeur", lu(["a"]), vide, dite_muette)

    def test_une_route_qui_n_est_pas_lue_se_voit(self):
        ((_, classe, raison, _),) = juger({}, {ROUTE: lu(["a"])}, [ROUTE])
        self.assertEqual((classe, raison), ("manque", None))

    def test_un_ordre_n_est_admis_que_la_ou_rien_ne_range(self):
        dans_l_ordre, dans_l_autre = lu({"edges": ["a", "b"]}), lu({"edges": ["b", "a"]})
        self.refuse("ordre", dans_l_ordre, dans_l_autre)
        self.admet("ordre", dans_l_ordre, dans_l_autre, "/api/projects/{slug}/graph")

    def test_ce_qui_change_d_une_lecture_a_l_autre_se_voit(self):
        self.admet("identique", lu([{"age_secs": 1, "id": "a"}], variable=["[].age_secs"]), lu([{"age_secs": 9, "id": "a"}]))
        self.refuse("instable", lu([{"id": "a"}], variable=["[].id"]), lu([{"id": "a"}]))
        self.refuse("instable", lu(["a"]), lu(["a"], variable=["[] rangé autrement"]))

    def test_la_premiere_reponse_d_une_recherche_est_la_meme(self):
        source = lu(trouves((0.99, "a"), (0.4, "b"), (0.4, "c")))
        self.admet("identique", source, lu(trouves((1.0, "a"), (0.5, "b"), (0.3, "c"))), RECHERCHE)
        self.admet("ordre", source, lu(trouves((1.0, "a"), (0.5, "c"), (0.3, "b"))), RECHERCHE)
        self.refuse("classement", source, lu(trouves((1.0, "b"), (0.5, "a"), (0.3, "c"))), RECHERCHE)
        self.refuse("classement", source, lu(trouves((0.5, "a"), (0.5, "b"), (0.3, "c"))), RECHERCHE)
        self.refuse("classement", source, lu(trouves((0.5, "a"), (0.3, "b"), (0.4, "c"))), RECHERCHE)
        self.refuse("valeur", source, lu(trouves((1.0, "a"), (0.5, "b"))), RECHERCHE)
        seule = lu(trouves((1.0, "a")))
        self.refuse("classement", seule, seule, RECHERCHE)

    def test_la_copie_dit_tout_ce_que_neo4j_a_vu(self):
        route = "/api/graph/schema"
        une, deux = {"edge": "CALLS", "from": "Function"}, {"edge": "IMPORTS", "from": "File"}
        source = lu({"types": ["CALLS"], "edges": [une]}, variable=[".edges", ".edges[].edge"])
        self.admet("identique", source, lu({"types": ["CALLS"], "edges": [deux, une]}), route)
        self.refuse("valeur", source, lu({"types": ["CALLS"], "edges": [deux]}), route)
        self.refuse("valeur", source, lu({"types": ["CALLS"]}), route)

    def test_d_autres_voisins_sont_admis_s_ils_sont_au_moins_aussi_proches(self):
        route, a, b, c, d = "/api/notes/search-semantic", ("a", 0.9), ("b", 0.8), ("c", 0.7), ("d", 0.6)

        def voisins(*proches, **autres):
            note = {"project_id": "p", "status": "active"} | autres
            return lu([{"note": {"id": qui, "content": f"note {qui}", **note}, "score": score} for qui, score in proches])

        source, mieux = voisins(a, b, d), voisins(a, b, c)
        self.admet("identique", source, source, route)
        self.admet("approchée", source, mieux, route)
        self.admet("approchée", source, voisins(a, b, c, d), route)
        self.refuse("valeur", mieux, source, route)
        self.refuse("valeur", source, voisins(a, b), route)
        self.refuse("valeur", source, mieux)
        for dite in (source, mieux):
            for champ, autre in (("content", "autre"), ("project_id", "q"), ("status", "archived")):
                for rang in (0, 2):
                    autrement = copy.deepcopy(dite)
                    autrement["reponse"][rang]["note"][champ] = autre
                    admise = (dite, champ, rang) == (mieux, "content", 2)
                    self.assertEqual(self.jugement(source, autrement, route)[1], admise, (champ, rang))
        # Neo4j arrondit un peu la note d'un voisin, pas beaucoup.
        self.admet("approchée", source, voisins(("a", 0.899), ("b", 0.801), c), route)
        self.refuse("valeur", source, voisins(("a", 0.95), b, c), route)
        # Ce qui part de voisins ne diffère que s'ils diffèrent.
        route, une, autre = "/api/notes/neurons/search", lu({"results": ["a"]}), lu({"results": ["b"]})
        self.refuse("valeur", *(dite | {"voisins": source["reponse"]} for dite in (une, autre)), route)
        self.refuse("valeur", une | {"voisins": mieux["reponse"]}, autre | {"voisins": source["reponse"]}, route)
        self.admet("approchée", une | {"voisins": source["reponse"]}, autre | {"voisins": mieux["reponse"]}, route)

    def test_a_une_question_en_mots_seule_la_premiere_note_dit_une_distance(self):
        route = "/api/notes/search-semantic"

        def reponse(*proches, projet="p"):
            note = {"project_id": projet, "status": "active"}
            return lu([{"note": {"id": qui, **note}, "score": score} for qui, score in proches]) | {"en_mots": True}

        # `b` et `c` portent les mots. Neo4j a manqué `b` parmi les voisins : il y perd la moitié de sa note.
        source = reponse(("a", 0.74), ("c", 0.72), ("b", 0.37))
        mieux = reponse(("b", 0.74), ("c", 0.73), ("d", 0.36))
        self.admet("approchée", source, mieux, route)
        self.refuse("valeur", source | {"en_mots": False}, mieux, route)
        self.refuse("valeur", source, reponse(("b", 0.74), ("d", 0.73)), route)
        self.refuse("valeur", source, reponse(("b", 0.70), ("c", 0.69), ("d", 0.36)), route)
        self.refuse("valeur", source, reponse(("b", 0.74), ("c", 0.73), ("d", 0.36), projet="q"), route)

    def test_une_force_qui_s_use_reste_proche(self):
        route = "/api/code/health"
        source, copie, loin = (lu({"neural_metrics": {"avg_energy": e}, "files": 3}) for e in (0.741572, 0.741588, 0.742026))
        self.admet("identique", source, copie, route)
        self.refuse("valeur", source, loin, route)
        self.refuse("valeur", source, copie, ROUTE)

    def test_moins_zero_n_est_pas_zero(self):
        # Le coût de deux projets sans conversation : l'énergie de leurs liens, elle, a le droit d'être proche.
        route = "/api/workspaces/{slug}/intelligence/summary"
        source, copie, usee = (
            lu({"per_project": [
                {"project_id": projet, "summary": {"chat": {"total_cost_usd": cout}, "neural": {"avg_energy": energie}}}
                for projet in "ab"
            ]})
            for cout, energie in ((0.0, 0.746203), (-0.0, 0.746203), (0.0, 0.746209))
        )
        self.admet("identique", source, usee, route)
        self.refuse("valeur", source, copie, route)
        dits = set(ecarts(source["reponse"], copie["reponse"]))
        self.assertEqual(dits, {".per_project[].summary.chat.total_cost_usd : 0.0 / -0.0"})

    def test_ce_qui_differe_est_montre(self):
        lue = {"id": 1, "liste": [{"nom": "a", "tags": ["x", "y"]}, {"nom": "b", "tags": []}]}
        self.assertEqual(list(ecarts(lue, copy.deepcopy(lue))), [])
        autre = {"id": 1, "liste": [{"nom": "a", "tags": ["y", "x"]}, {"nom": "b", "tags": []}]}
        self.assertEqual(list(ecarts(lue, autre)), [".liste[].tags : les mêmes éléments, dans un autre ordre"])
        sans = {"id": 1, "liste": lue["liste"][:1]}
        self.assertEqual(list(ecarts(lue, sans)), ['.liste : 2 éléments / 1 éléments, dont {"nom": "b", "tags": []} / rien'])

    def test_deux_elements_qui_different_sont_montres_chacun_ou_il_differe(self):
        source = {"items": [{"id": "a", "n": 1, "total": 3}, {"id": "b", "n": 2, "total": 3}]}
        copie = {"items": [{"id": "b", "n": 5, "total": 3}, {"id": "a", "n": 4, "total": 3}]}
        self.assertEqual(list(ecarts(source, copie)), [".items[].n : 1 / 4", ".items[].n : 2 / 5"])
        # Sans identité commune, ils sont montrés en entier.
        copie["items"][0]["id"] = "c"
        (dit,) = ecarts(source, copie)
        self.assertIn(".items : 2 éléments / 2 éléments, dont", dit)

    def test_une_force_est_rapprochee_de_celle_du_meme_lien(self):
        route, proches = "/api/graph/neighborhood", admis.PROCHES["/api/graph/neighborhood"]
        source, usee, autre = (
            {"edges": [{"source": de, "weight": force} for de, force in liens]}
            for liens in ((("a", 0.7), ("b", 0.8), ("c", 0.9)), (("b", 0.80001), ("c", 0.90001), ("a", 0.70001)), (("b", 0.80001), ("c", 0.90001), ("d", 0.70001)))
        )
        self.assertEqual(trie(rapprocher(source, usee, proches)), trie(source))
        self.refuse("valeur", lu(source), lu(autre), route)
        dits = list(ecarts(source, rapprocher(source, autre, proches)))
        self.assertEqual(dits, ['.edges[].source : "a" / "d"', ".edges[].weight : 0.7 / 0.70001"])

    def test_un_texte_qui_enumere_est_lu_ligne_a_ligne(self):
        route = "/api/plans/{plan_id}/tasks/{task_id}/prompt"
        source, copie, autre = (lu({"prompt": "\n".join(dites)}) for dites in (["# Code", "a", "b"], ["# Code", "b", "a"], ["# Code", "a", "c"]))
        self.admet("identique", source, source, route)
        self.admet("ordre", source, copie, route)
        self.refuse("valeur", source, autre, route)
        self.refuse("valeur", source, copie)

    def test_un_champ_tu_est_la_des_deux_cotes(self):
        route = "/api/skills/{skill_id}/export"
        source, copie, sans = (lu({"nom": "a", "signature": s}) for s in ({"content_hash": 1}, {"content_hash": 2}, {}))
        self.admet("identique", source, copie, route)
        self.refuse("valeur", source, sans, route)

    def test_la_vue_classee_est_comparee_aussi(self):
        source, copie = (lu(trouves((0.99, "a"), (0.4, "b"))) for _ in range(2))
        copie["reponse"]["ranked"]["items"][1]["path"] = "c"
        self.refuse("valeur", source, copie, RECHERCHE)

    def test_chaque_exception_a_sa_raison(self):
        raisons = [raison for table in (admis.HORS_DONNEES, admis.MUETTES, admis.ORDRES, admis.APPROCHEES) for raison in table.values()]
        raisons += [raison for _, raison in admis.NEGATIFS.values()]
        tables = (admis.CHAMPS, admis.PROCHES, admis.PARTIELLES)
        raisons += [raison for table in tables for champs in table.values() for raison in champs.values()]
        self.assertTrue(all(raisons))
        self.assertFalse(admis.MUETTES.keys() & admis.NEGATIFS.keys() | admis.HORS_DONNEES.keys() & admis.MUETTES.keys())

    def test_un_champ_vide_partout_est_nomme(self):
        notes = [{"ancres": [], "titre": "a"}, {"ancres": [{"id": "x"}], "titre": ""}, {"tags": []}]
        self.assertEqual(vides({"total": 0, "clos": False, "notes": notes}), [".notes[].tags"])
        self.assertEqual(vides([{"tags": None}, {"tags": ""}]), ["[].tags"])


class Formes(unittest.TestCase):
    SOURCE = [
        "noeuds|Function|2000|", "noeuds|Note|2|", "propriete|Note created_at|2|ZONED DATETIME", "propriete|Note owner|1|STRING",
        "lien|Function CALLS Function|9|", "lien|Note SYNAPSE Note|1|", "liens|SYNAPSE|1|",
        "propriete-de-lien|SYNAPSE weight|1|FLOAT",
    ]

    def jugement(self, juge, source, autre):
        with tempfile.TemporaryDirectory() as dossier, contextlib.redirect_stdout(io.StringIO()):
            chemins = [Path(dossier, nom) for nom in ("source", "autre")]
            for chemin, texte in zip(chemins, ("\n".join(source), autre)):
                chemin.write_text(texte)
            return juge(*chemins)

    def rendue(self, *changes):
        """La source, où ceci prend la place de cela."""
        texte = "\n".join(self.SOURCE)
        for cela, ceci in changes:
            self.assertIn(cela, texte)
            texte = texte.replace(cela, ceci)
        return self.jugement(formes, self.SOURCE, texte)

    def test_ce_qui_manque_a_la_base_rendue_et_ce_que_l_adaptateur_n_ecrit_pas_se_voient(self):
        self.assertEqual(self.rendue(), 0)
        # Un nœud de plus, qui a ce que tous ont, et pas ce qui peut manquer.
        self.assertEqual(self.rendue(("Note|2|", "Note|3|"), ("created_at|2|", "created_at|3|")), 0)
        for change in (
            ("ZONED DATETIME", "STRING"),
            ("owner|1|STRING", "owner|2|STRING,VIDE"),
            ("Note|2|", "Note|3|"),
            ("propriete|Note owner|1|STRING\n", ""),
            ("propriete|Note owner|1|STRING", "propriete|Note owner|1|STRING\npropriete|Note autre|1|STRING"),
            ("lien|Note SYNAPSE Note|1|", "lien|Note SYNAPSE Note|1|\nlien|Note SYNAPSE Function|1|"),
            ("lien|Function CALLS Function|9|", "noeuds|Autre|1|"),
            ("lien|Function CALLS Function|9|", "lien|Function CALLS Function|8|"),
            ("noeuds|Function|2000|\n", ""),
            ("noeuds|Function|2000|", "noeuds|Function|1999|"),
            ("FLOAT", "INTEGER"),
        ):
            with self.subTest(change):
                self.assertEqual(self.rendue(change), 1)

    def test_la_copie_dit_ses_liens_et_rien_de_plus(self):
        synapse, appel, invente = (
            {"from": de, "edge": lien, "to": vers}
            for de, lien, vers in (("Note", "SYNAPSE", "Note"), ("Function", "CALLS", "Function"), ("Note", "CALLS", "Note"))
        )
        for dits, etat in (([synapse, appel], 0), ([synapse], 0), ([appel], 1), ([synapse, invente], 1)):
            releve = json.dumps({"/api/graph/schema": lu({"edges": dits})})
            self.assertEqual(self.jugement(schema, self.SOURCE, releve), etat, dits)


class Rejeu(unittest.TestCase):
    def test_le_journal_dit_ses_lectures_et_leur_route(self):
        lignes = ["\x1b[3mmethod\x1b[0m\x1b[2m=\x1b[0mGET \x1b[3muri\x1b[0m\x1b[2m=\x1b[0m/api/plans/a?limit=5 version", "method=GET uri=/health v",
                  "method=POST uri=/api/plans v", "method=GET uri=/api/plans/a?limit=5 v", "method=GET uri=/api/notes/search?q=x v"]
        with tempfile.NamedTemporaryFile("w", suffix=".log") as journal:
            journal.write("\n".join(lignes))
            journal.flush()
            lues = adresses(journal.name)
        self.assertEqual(lues, ["/api/notes/search?q=x", "/api/plans/a?limit=5"])
        route_de = routeur()
        self.assertEqual([route_de(lue) for lue in lues], ["/api/notes/search", "/api/plans/{plan_id}"])
        self.assertEqual(route_de("/api/code/symbols/src/lib.rs"), "/api/code/symbols/{*file_path}")
        self.assertIsNone(route_de("/api/inconnue"))

    def test_un_vrai_trafic_a_des_refus_et_des_reponses_vides(self):
        absent, autre = (lu({"error": quoi}, codes=(404, 404)) for quoi in ("absent", "autre"))
        vide, un, deux = lu([]), lu([{"id": 1}]), lu([{"id": 2}])
        for source, copie, daccord in ((absent, absent, True), (absent, autre, False), (vide, vide, True), (un, un, True),
                                       (un, deux, False), (un, vide, False), (un, absent, False)):
            self.assertEqual(verdict(ROUTE, source, copie)[1], daccord, (source, copie))
        egales, premiere = lu(trouves((0.9, "a"), (0.9, "b"))), lu(trouves((0.9, "b"), (0.9, "a")))
        self.assertTrue(verdict(RECHERCHE, egales, copy.deepcopy(egales))[1])
        self.assertFalse(verdict(RECHERCHE, egales, premiere)[1])

    def test_ce_qui_part_de_voisins_est_rejoue_avec_eux(self):
        posees = []

        def demander(_, adresse, delai=0):
            posees.append(adresse)
            return 200, [{"id": adresse}], 1.0

        with mock.patch("rejouer.demander", demander), mock.patch("lectures.demander", demander):
            lue = relever_deux_fois("", "/api/notes/neurons/search", "/api/notes/neurons/search?query=vent+marin&limit=5")
            seule = relever_deux_fois("", ROUTE, "/x?query=%E2%89%88irag")
        self.assertEqual(posees[2], "/api/notes/search-semantic?query=vent+marin&limit=20")
        self.assertEqual((lue["voisins"], lue["en_mots"]), ([{"id": posees[2]}], True))
        self.assertEqual((len(posees), "voisins" in seule, seule["en_mots"]), (5, False, False))

    def test_le_skill_lu_est_celui_qui_a_la_note_du_monde(self):
        note, autre = ({"notes": [{"id": qui}]} for qui in ("n", "m"))
        vide = {"notes": [], "decisions": []}
        for tenus, choisi in (
            ({"a": note, "b": note}, "a"), ({"a": vide, "b": autre, "c": note}, "c"),
            ({"a": autre, "b": vide, "c": {"decisions": [{"id": "d"}]}}, "a"), ({"a": vide, "b": vide, "c": autre}, "c"),
            ({"a": vide, "b": vide}, "a"),
        ):
            def demander(_, adresse, tenus=tenus):
                skill = re.search("/skills/(.)/", adresse)
                return 200, tenus[skill[1]] if skill else {"items": [{"id": qui} for qui in tenus]}, 1.0

            ids = {"skill": "a", "projet": "p", "proche": "n"}
            with mock.patch("monde.demander", demander):
                avec_ses_notes("", ids)
            self.assertEqual(ids["skill"], choisi, tenus)

    def test_un_instant_qui_n_a_pas_change_entre_deux_lectures_est_tu(self):
        dites = {"source": {"now_ms": 7, "enfants": [{"age_secs": 3, "nom": "a"}]},
                 "copie": {"now_ms": 8, "enfants": [{"age_secs": 4, "nom": "a"}]},
                 "autre": {"now_ms": 8, "enfants": [{"age_secs": 4, "nom": "b"}]},
                 "muette": {"enfants": [{"age_secs": 4, "nom": "a"}]}}
        with mock.patch("rejouer.demander", lambda _, adresse, delai: (200, dites[adresse], 1.0)):
            source, copie, autre, muette = (relever_deux_fois(url, ROUTE, "") for url in dites)
        self.assertEqual(source["variable"], [".enfants[].age_secs", ".now_ms"])
        for lue, daccord in ((copie, True), (autre, False), (muette, False)):
            self.assertEqual(verdict(ROUTE, source, lue)[1], daccord, lue)

    def test_un_calcul_qui_prend_chaque_fois_le_meme_temps_est_tu(self):
        releves = []
        for duree in (13, 3):
            dite = {"elapsed_ms": duree, "signes": 2}
            monde_vide = {"parametres": lambda _: str, "avec_ses_notes": lambda *_: None, "routes_lues": lambda: [ROUTE]}
            with (tempfile.NamedTemporaryFile("w+") as monde, tempfile.NamedTemporaryFile("w+") as sortie,
                  mock.patch("lectures.verifier_interprojets"),
                  mock.patch.multiple(lectures, demander=lambda *_, **__: (200, dite, 1.0), **monde_vide),
                  mock.patch("time.sleep"), contextlib.redirect_stdout(io.StringIO())):
                monde.write('{"ids": {}}')
                monde.flush()
                lectures.relever("", monde.name, sortie.name)
                releves.append(json.load(sortie)[ROUTE])
        self.assertEqual(verdict(ROUTE, *releves)[:2], ("identique", True))


if __name__ == "__main__":
    unittest.main()
