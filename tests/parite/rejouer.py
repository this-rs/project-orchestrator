"""Rejouer un trafic réel (porte G9) : les lectures qu'un PO a servies, posées à deux serveurs qui ont les mêmes données,
et comparées comme celles du banc (`oracle.py`, `exceptions.py`)."""
import re
from collections import Counter
from pathlib import Path

import exceptions as admis
from lectures import en_mots, lisible, routes_lues, variables, voisins_de
from oracle import juger
from serveur_po import demander

COULEUR = re.compile(r"\x1b\[[0-9;]*m")
LECTURE = re.compile(r"method=GET uri=(/api/\S+)")
# Les écarts que le rapport montre ; il les compte tous.
MONTRES = 200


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
    sans_premier = classe == "classement" and not any(dit.startswith("première de") for dit in dits)
    return classe, raison is not None or classe == "muette" or sans_premier, dits


def instants(reponse, ou=""):
    """Où une réponse dit l'instant où elle a été faite, ou un âge."""
    if isinstance(reponse, dict):
        for cle, valeur in reponse.items():
            yield from [f"{ou}.{cle}"] if cle in admis.INSTANTS else instants(valeur, f"{ou}.{cle}")
    elif isinstance(reponse, list):
        for valeur in reponse:
            yield from instants(valeur, f"{ou}[]")


def relever_deux_fois(url, route, adresse):
    """Une lecture, deux fois de suite. Les deux tombent parfois dans la même seconde : un instant est dit variable, qu'il
    ait changé ou non."""
    codes, reponses = [], []
    for _ in range(2):
        code, reponse, _ = demander("GET", url + adresse, delai=300)
        codes.append(code)
        reponses.append(lisible(reponse))
    variable = variables(*reponses) | set(instants(reponses[0]))
    releve = {"codes": codes, "reponse": reponses[0], "variable": sorted(variable), "mediane_ms": 0}
    return releve | {"en_mots": en_mots(adresse)} | voisins_de(url, route, adresse)


def rejouer(source, copie, journal, rapport=None):
    route_de, comptes, ecarts, sans_route = routeur(), Counter(), [], []
    for adresse in adresses(journal):
        route = route_de(adresse)
        if route is None:
            sans_route.append(adresse)
            continue
        classe, daccord, dits = verdict(route, *(relever_deux_fois(url, route, adresse) for url in (source, copie)))
        comptes[classe] += 1
        if not daccord:
            ecarts.append(f"| `{adresse}` | {classe} | {'<br>'.join(dits)} |")
    lues = sum(comptes.values())
    texte = [f"{lues} lectures rejouées : " + ", ".join(f"{n} {classe}" for classe, n in comptes.most_common()) + ".", ""]
    texte += [f"**{len(ecarts)} divergences.**" if ecarts else "Aucune divergence.", ""]
    if ecarts:
        texte += ["| Lecture | Classe | Source / copie |", "|---|---|---|", *ecarts[:MONTRES], ""]
    if sans_route:
        texte += [f"{len(sans_route)} adresses que l'inventaire ne connaît pas, comme `{sans_route[0]}`.", ""]
    texte = "\n".join(texte)
    if rapport:
        Path(rapport).write_text(texte)
    print(texte)
    return 1 if ecarts or not lues else 0
