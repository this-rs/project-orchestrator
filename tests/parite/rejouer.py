"""Rejouer un trafic réel (porte G9) : les lectures qu'un PO a servies, posées à deux serveurs qui ont les mêmes données,
et comparées comme celles du banc (`oracle.py`, `exceptions.py`)."""
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import exceptions as admis
from lectures import en_mots, instants, lisible, routes_lues, variables, voisins_de
from oracle import classer, juger
from serveur_po import demander

COULEUR = re.compile(r"\x1b\[[0-9;]*m")
LECTURE = re.compile(r"method=GET uri=(/api/\S+)")
# Les écarts que le rapport montre ; il les compte tous.
MONTRES = 200
# Au-delà, un serveur n'a pas répondu, en secondes.
PATIENCE = 300
A_LA_FOIS = 4


def adresses(journal):
    """Les lectures que le journal d'un PO a gardées (`RUST_LOG=info,tower_http=debug`), chacune une fois."""
    with open(journal, errors="replace") as lignes:
        dites = (LECTURE.search(COULEUR.sub("", ligne)) for ligne in lignes)
        return sorted({dite[1] for dite in dites if dite})


def routeur():
    """Ce qui donne la route de l'inventaire d'une adresse, comme le serveur la choisit : la plus précise."""
    motifs = []
    for route in sorted(routes_lues(), key=lambda route: (route.count("{"), -len(route))):
        motif = re.sub(r"\\\{(\\\*)?[^}]*\\\}", lambda trou: ".+" if trou[1] else "[^/]+", re.escape(route))
        motifs.append((re.compile(motif), route))
    return lambda adresse: next((r for motif, r in motifs if motif.fullmatch(adresse.split("?")[0])), None)


def verdict(route, source, copie):
    """La classe d'une lecture, si les deux serveurs sont d'accord, et ce qui le montre. Un vrai trafic a des réponses
    vides, des refus et des recherches sans premier : les mêmes des deux côtés, ils ne prouvent rien et ne gênent pas."""
    codes = set(source["codes"]) | set(copie["codes"])
    if len(codes) == 1 and 400 <= min(codes) < 500:
        memes = source["reponse"] == copie["reponse"]
        return "même refus" if memes else "refus", memes, [str(source["reponse"])[:120], str(copie["reponse"])[:120]]
    ((_, classe, raison, dits),) = juger({route: source}, {route: copie}, [route])
    if classe == "exception":
        # Muette sur la petite base du banc, elle a de quoi répondre sur une vraie.
        classe, dits = classer(route, source, copie)
        raison = "" if classe == "identique" else admis.ORDRES.get(route)
    sans_premier = classe == "classement" and not any(dit.startswith("première de") for dit in dits)
    return classe, raison is not None or classe == "muette" or sans_premier, dits


def relever_deux_fois(url, route, adresse):
    """Une lecture, deux fois de suite. Les deux tombent parfois dans la même seconde : un instant est dit variable, qu'il
    ait changé ou non."""
    codes, reponses, durees = [], [], []
    for _ in range(2):
        code, reponse, duree = demander("GET", url + adresse, delai=PATIENCE)
        codes.append(code)
        reponses.append(lisible(reponse))
        durees.append(duree)
    variable = variables(*reponses) | set(instants(reponses[0]))
    releve = {"codes": codes, "reponse": reponses[0], "variable": sorted(variable), "mediane_ms": min(durees)}
    return releve | {"en_mots": en_mots(adresse)} | voisins_de(url, route, adresse)


def relever(url, route, adresse):
    """La même, ou ce qui l'a empêchée : une lecture sans réponse n'arrête pas les autres."""
    try:
        return relever_deux_fois(url, route, adresse)
    except OSError as erreur:
        return f"pas de réponse ({erreur})"


def comparer(route, source, copie):
    """La classe, si les deux sont d'accord, ce qui le montre. Sans réponse de la source, il n'y a rien à comparer."""
    muets = [f"{qui} : {dit}" for qui, dit in (("source", source), ("copie", copie)) if isinstance(dit, str)]
    if muets:
        return "copie sans réponse" if isinstance(copie, str) else "source sans réponse", not isinstance(copie, str), muets
    return verdict(route, source, copie)


def rejouer(source, copie, journal, rapport=None):
    route_de, comptes, ecarts, durees = routeur(), Counter(), [], []
    lectures = [(adresse, route_de(adresse)) for adresse in adresses(journal)]
    sans_route = [adresse for adresse, route in lectures if route is None]
    lectures = [(adresse, route) for adresse, route in lectures if route is not None]
    with ThreadPoolExecutor(A_LA_FOIS) as fils:
        lues = fils.map(lambda lecture: [relever(url, lecture[1], lecture[0]) for url in (source, copie)], lectures)
        for (adresse, route), (une, autre) in zip(lectures, lues):
            classe, daccord, dits = comparer(route, une, autre)
            comptes[classe] += 1
            if not daccord:
                ecarts.append(f"| `{adresse}` | {classe} | {'<br>'.join(dits)} |")
            if isinstance(une, dict) and isinstance(autre, dict):
                durees.append((autre["mediane_ms"], une["mediane_ms"], adresse))
    lues = sum(comptes.values())
    texte = [f"{lues} lectures rejouées : " + ", ".join(f"{n} {classe}" for classe, n in comptes.most_common()) + ".", ""]
    texte += [f"**{len(ecarts)} divergences.**" if ecarts else "Aucune divergence.", ""]
    if ecarts:
        texte += ["| Lecture | Classe | Source / copie |", "|---|---|---|", *ecarts[:MONTRES], ""]
    if durees:
        de = {nom: [duree[rang] for duree in durees] for rang, nom in enumerate(("la copie", "la source"))}
        texte += [f"{A_LA_FOIS} à la fois, la meilleure de deux : " + " ; ".join(
            f"{nom} {sum(d) / 1000:.0f} s en tout, médiane {median(d):.1f} ms, pire {max(d):.0f} ms" for nom, d in de.items()) + ".", ""]
        texte += ["| Les plus lentes sur la copie | copie, ms | source, ms |", "|---|---|---|"]
        texte += [f"| `{adresse}` | {ici:.0f} | {la:.0f} |" for ici, la, adresse in sorted(durees, reverse=True)[:15]] + [""]
    if sans_route:
        texte += [f"{len(sans_route)} adresses que l'inventaire ne connaît pas, comme `{sans_route[0]}`.", ""]
    texte = "\n".join(texte)
    if rapport:
        Path(rapport).write_text(texte)
    print(texte)
    return 1 if ecarts or not lues else 0
