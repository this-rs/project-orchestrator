"""Dire si deux serveurs ont donné les mêmes réponses, et refuser ce qui n'en est pas une preuve.

Une route passe quand ses réponses sont les mêmes et disent quelque chose. Tout le reste est rouge, sauf ce qui
est écrit dans `exceptions.py` avec sa raison. Chaque exception vaut pour une route, et chacune paraît dans le
rapport : moins d'écarts parce que plus d'exceptions n'est pas un progrès.
"""
import json
from collections import Counter
from pathlib import Path

import exceptions as admis
from lectures import routes_lues, trie

# Deux nombres sont proches quand ils ne diffèrent pas de plus que cela, en proportion : les deux serveurs démarrent à
# quelques secondes l'un de l'autre, et ce qui en vient additionne l'usure de plusieurs liens.
PROCHE = 3e-4
# De combien, au plus, Neo4j arrondit la note d'un voisin.
ARRONDI = 0.01
# Une route est dite plus lente quand la copie met plus du double, et au moins tant de millisecondes.
LENTE_MS = 20
PAGE = {"limit", "offset", "page", "page_size"}
# Ce qui dit d'un élément d'une liste lequel il est, dans l'ordre où on le cherche.
IDENTITES = ("id", "project_id", "path", "slug", "name")


def dit(valeur):
    """Une réponse dit quelque chose : un texte, un nombre qui n'est pas zéro, un vrai, ailleurs que dans sa page."""
    if isinstance(valeur, dict):
        return any(dit(v) for cle, v in valeur.items() if cle not in PAGE)
    if isinstance(valeur, list):
        return any(dit(v) for v in valeur)
    return bool(valeur)


def ecrite(valeur):
    """La réponse telle qu'elle est écrite. Un compte de `-0.0` n'y est pas `0.0`, que Python dit égaux."""
    return json.dumps(valeur, ensure_ascii=False, sort_keys=True)


def comparable(valeur, tus, vus, ou=""):
    """La réponse sans les champs tus ; `vus` prend le nom de ceux qu'elle a."""
    if isinstance(valeur, dict):
        ici = {f"{ou}.{cle}": cle for cle in valeur}
        vus |= ici.keys() & tus
        return {cle: comparable(valeur[cle], tus, vus, chemin) for chemin, cle in ici.items() if chemin not in tus}
    if isinstance(valeur, list):
        return [comparable(v, tus, vus, f"{ou}[]") for v in valeur]
    return valeur


def lignes(reponse, textes):
    """La réponse, ces textes donnés ligne à ligne."""
    return {cle: v.split("\n") if cle in textes else v for cle, v in reponse.items()} if textes else reponse


def deux_a_deux(a, b):
    """Les éléments de deux listes que leur identité rapproche ; aucun, si l'un d'eux n'a pas le sien en face."""
    for cle in IDENTITES:
        identites = [[v.get(cle) if isinstance(v, dict) else None for v in cote] for cote in (a, b)]
        if None not in identites[0] and len(set(identites[0])) == len(a) and sorted(identites[0], key=str) == sorted(identites[1], key=str):
            en_face = dict(zip(identites[1], b))
            return [(v, en_face[identite]) for identite, v in zip(identites[0], a)]
    return []


def rapprocher(a, b, proches, ou=""):
    """La seconde réponse, avec les nombres de la première là où ils sont dits proches et le sont."""
    if ou in proches and isinstance(a, float) and isinstance(b, float):
        return a if abs(a - b) <= PROCHE * max(abs(a), abs(b)) else b
    if isinstance(a, dict) and isinstance(b, dict):
        return {cle: rapprocher(a.get(cle), v, proches, f"{ou}.{cle}") for cle, v in b.items()}
    if isinstance(a, list) and isinstance(b, list) and any(proche.startswith(f"{ou}[]") for proche in proches):
        # Le même élément, où qu'il soit : celui qui dit la même chose, ces nombres à part.
        sans = [[json.dumps(comparable(v, proches.keys(), set(), f"{ou}[]"), sort_keys=True) for v in liste] for liste in (a, b)]
        memes = {}
        for dit_sans, element in zip(sans[0], a):
            memes.setdefault(dit_sans, []).append(element)
        return [rapprocher((memes.get(dit_sans) or [None]).pop(0), v, proches, f"{ou}[]") for dit_sans, v in zip(sans[1], b)]
    return b


def ecarts(a, b, ou=""):
    """Où deux réponses diffèrent, et ce que dit chacune."""
    if isinstance(a, dict) and isinstance(b, dict):
        for cle in sorted(a.keys() | b.keys()):
            yield from ecarts(a.get(cle), b.get(cle), f"{ou}.{cle}")
    elif isinstance(a, list) and isinstance(b, list):
        comptes = [Counter(ecrite(v) for v in liste) for liste in (a, b)]
        seuls = [list((x - y).elements()) for x, y in (comptes, comptes[::-1])]
        lus = [[json.loads(v) for v in cote] for cote in seuls]
        paires = [(lus[0][0], lus[1][0])] if len(lus[0]) == len(lus[1]) == 1 else deux_a_deux(*lus)
        if paires:
            for x, y in paires:
                yield from ecarts(x, y, f"{ou}[]")
        elif seuls[0] or seuls[1]:
            dits = [" ".join(v[:160] for v in cote[:3]) or "rien" for cote in seuls]
            yield f"{ou or 'la réponse'} : {len(a)} éléments / {len(b)} éléments, dont {dits[0]} / {dits[1]}"
        elif ecrite(a) != ecrite(b):
            yield f"{ou or 'la réponse'} : les mêmes éléments, dans un autre ordre"
    elif ecrite(a) != ecrite(b):
        dits = [json.dumps(v, ensure_ascii=False) for v in (a, b)]
        # Un long texte est montré là où il change.
        change = next((n for n, (x, y) in enumerate(zip(*dits)) if x != y), 0)
        debut = max(0, change - 40)
        yield f"{ou or 'la réponse'} : {' / '.join('…' * (debut > 0) + dit[debut:debut + 120] for dit in dits)}"


def rangements(a, b, ou=""):
    """Les listes que deux réponses, les mêmes une fois rangées, ordonnent autrement."""
    if isinstance(a, dict):
        for cle in a:
            yield from rangements(a[cle], b[cle], f"{ou}.{cle}")
    elif isinstance(a, list) and [trie(v) for v in a] != [trie(v) for v in b]:
        yield ou or "la réponse"
    elif isinstance(a, list):
        for x, y in zip(a, b):
            yield from rangements(x, y, f"{ou}[]")


def sous(valeur, chemin):
    """Ce qu'une réponse a sous un chemin comme `.ranked.items`."""
    for cle in chemin.split(".")[1:]:
        valeur = valeur.get(cle, {})
    return valeur


def tetes(route, source, copie, tus):
    """Ce qui ne va pas dans une liste classée : sa première réponse est la même, seule devant, et des deux côtés
    les notes descendent."""
    for ou, note in admis.CLASSEES.get(route, {}).items():
        premieres = []
        for reponse in (source, copie):
            liste = sous(reponse, ou)
            if len(liste) < 2:
                yield f"{ou or 'la réponse'} : {len(liste)} réponse, il en faut deux pour un classement"
                return
            if note:
                notes = [element[note] for element in liste]
                if notes != sorted(notes, reverse=True) or notes[0] <= notes[1]:
                    yield f"{ou or 'la réponse'} : la première n'est pas seule devant : {notes[:5]}"
            premieres.append(comparable(liste[0], tus, set(), f"{ou}[]"))
        yield from (f"première de {ecart}" for ecart in ecarts(*premieres, ou or "la réponse"))


def pas_mieux(source, copie, en_mots):
    """Ce qui empêche d'admettre d'autres voisins que ceux de Neo4j. Ceux d'Obrain sont ce qu'on a demandé, au moins aussi
    nombreux et aussi proches, rang par rang, et ceux que les deux donnent sont dits pareil. À une question en mots, PO mêle
    ce qu'ils trouvent aux voisins : une note n'y dit plus que des rangs, sauf la première, la distance du plus proche."""
    source, copie = ({voisin["note"]["id"]: voisin for voisin in liste} for liste in (source, copie))
    if source.keys() == copie.keys():
        yield "les voisins sont les mêmes"
    projets = [{voisin["note"].get("project_id") for voisin in cote.values()} for cote in (source, copie)]
    etats = {voisin["note"].get("status") for voisin in copie.values()}
    if projets[1] - projets[0] or etats - admis.CHERCHEES:
        yield f"Obrain donne ce qu'on n'a pas demandé : {sorted(projets[1] - projets[0])} {sorted(etats - admis.CHERCHEES)}"
    # Neo4j arrondit : un voisin que les deux donnent compte pour la note qu'Obrain lui donne.
    juste = {} if en_mots else copie
    notes = [sorted((juste.get(qui, voisin)["score"] for qui, voisin in cote.items()), reverse=True) for cote in (source, copie)]
    comparees, pres = (notes, PROCHE) if not en_mots else ([cote[:1] for cote in notes], ARRONDI)
    if len(notes[0]) > len(notes[1]) or any(b < a - pres * abs(a) for a, b in zip(*comparees)):
        yield f"les voisins sont moins proches sur Obrain : {notes[0]} / {notes[1]}"
    for commun in sorted(source.keys() & copie.keys()):
        yield from ecarts(source[commun]["note"], copie[commun]["note"], "voisin")
        deux = [cote[commun]["score"] for cote in (source, copie)]
        if not en_mots and abs(deux[0] - deux[1]) > ARRONDI:
            yield f"voisin.score : {deux[0]} / {deux[1]}"


def classer(route, source, copie):
    """La classe d'une route, et ce qui la justifie."""
    codes = [sorted(set(r["codes"])) for r in (source, copie)]
    if len(codes[0]) != 1 or len(codes[1]) != 1:
        return "instable", [f"codes {source['codes']} / {copie['codes']}"]
    (avant,), (apres,) = codes
    if avant >= 500 or apres >= 500 or avant != apres:
        return "panne" if max(avant, apres) >= 500 else "état", [f"{avant} / {apres} : {str(copie['reponse'])[:200]}"]
    attendu, raison = admis.NEGATIFS.get(route, (200, ""))
    if avant != attendu:
        return "état", [f"{avant} des deux côtés, {attendu} attendu : {str(source['reponse'])[:200]}"]
    champs, proches, partielles = (table.get(route, {}) for table in (admis.CHAMPS, admis.PROCHES, admis.PARTIELLES))
    source, copie = (r | {"reponse": lignes(r["reponse"], admis.TEXTES.get(route, ()))} for r in (source, copie))
    attendus = tuple({**champs, **proches, **partielles})
    bougent = {v for r in (source, copie) for v in r["variable"]}
    bougent = {v for v in bougent if not v.startswith(attendus) and v.split(".")[-1] not in admis.INSTANTS}
    if bougent:
        return "instable", [f"d'une lecture à l'autre : {', '.join(sorted(bougent)[:8])}"]
    for ou in partielles:
        dite = list(sous(copie["reponse"], ou))
        manque = [v for v in sous(source["reponse"], ou) if v not in dite]
        if manque:
            return "valeur", [f"{ou} : Obrain ne dit pas {json.dumps(manque[:3], ensure_ascii=False)}"]

    # Un instant qui change d'une lecture à l'autre est tu où qu'il soit.
    instants = {v for r in (source, copie) for v in r["variable"] if v.split(".")[-1] in admis.INSTANTS}
    tus, vus = champs.keys() | partielles.keys() | instants, (set(), set())
    a, b = (comparable(r["reponse"], tus, v) for r, v in zip((source, copie), vus))
    if vus[0] != vus[1]:
        return "valeur", [f"un champ que l'on ne compare pas manque d'un côté : {sorted(vus[0] ^ vus[1])[:5]}"]
    b = rapprocher(a, b, proches)
    if ecrite(trie(a)) != ecrite(trie(b)):
        dits = list(ecarts(trie(a), trie(b)))
        if route not in admis.APPROCHEES:
            return "valeur", dits[:5]
        mal = list(pas_mieux(*(r.get("voisins", r["reponse"]) for r in (source, copie)), source.get("en_mots", False)))
        return "valeur" if mal else "approchée", (mal + dits)[:5]
    if attendu != 200:
        return "refus attendu", [f"{avant} : {raison}"]
    if not dit(source["reponse"]):
        return "muette", [json.dumps(source["reponse"], ensure_ascii=False)[:120]]
    mal = list(tetes(route, source["reponse"], copie["reponse"], tus))
    if mal:
        return "classement", mal[:5]
    return ("identique", []) if ecrite(a) == ecrite(b) else ("ordre", sorted(set(rangements(a, b)))[:5])


def champs(valeur, ou=""):
    """Chaque champ d'une réponse, et s'il y dit quelque chose : zéro et `false` en disent, une liste vide non."""
    if ou:
        yield ou, valeur not in (None, "", [], {})
    if isinstance(valeur, dict):
        for cle, v in valeur.items():
            yield from champs(v, f"{ou}.{cle}")
    elif isinstance(valeur, list):
        for v in valeur:
            yield from champs(v, f"{ou}[]")


def vides(reponse):
    """Les champs qu'une réponse laisse vides partout où ils paraissent : que l'autre les dise pareil n'y prouve rien."""
    dits = {}
    for ou, parle in champs(reponse):
        dits[ou] = dits.get(ou, False) or parle
    return [ou for ou, parle in dits.items() if not parle]


def durees(source, copie, lues):
    """Le temps des mêmes lectures sur les deux bases, et les routes où la copie est plus lente."""
    sommes = [sum(releve[r]["mediane_ms"] for r in lues) for releve in (source, copie)]
    yield f"Les {len(lues)} routes comparées, durées médianes cumulées : {sommes[0]:.0f} ms sur Neo4j, {sommes[1]:.0f} ms sur Obrain."
    lentes = [(copie[r]["mediane_ms"], source[r]["mediane_ms"], r) for r in lues]
    lentes = [d for d in lentes if d[0] >= LENTE_MS and d[0] > 2 * d[1]]
    if lentes:
        yield from ("", "| Plus lente sur Obrain | Neo4j | Obrain |", "|---|---|---|")
        yield from (f"| `{r}` | {avant:.1f} ms | {apres:.1f} ms |" for apres, avant, r in sorted(lentes, reverse=True))


def juger(source, copie, routes):
    """Pour chaque route : sa classe, sa raison d'être admise (`None` : elle ne l'est pas), et ce qui la montre."""
    for route in routes:
        if route in admis.HORS_DONNEES:
            yield route, "hors des données", admis.HORS_DONNEES[route], []
        elif route not in source or route not in copie:
            yield route, "manque", None, ["la route n'a pas été lue"]
        else:
            classe, dits = classer(route, source[route], copie[route])
            if classe in ("identique", "ordre") and route in admis.MUETTES:
                classe, dits = "exception", ["dite muette, elle répond : à retirer de MUETTES"]
            admises = {"muette": admis.MUETTES, "ordre": admis.ORDRES, "approchée": admis.APPROCHEES}
            raison = "" if classe in ("identique", "refus attendu") else admises.get(classe, {}).get(route)
            yield route, classe, raison, dits


def comparer(source, copie, rapport=None):
    source, copie = (json.loads(Path(p).read_text()) for p in (source, copie))
    routes = sorted(routes_lues())
    juges = list(juger(source, copie, routes))
    comptes = Counter(classe for _, classe, _, _ in juges)
    restent = [route for route, _, raison, _ in juges if raison is None]

    texte = [", ".join(f"{n} {classe}" for classe, n in comptes.most_common()) + f" ; {len(routes)} routes.", ""]
    texte.append(f"**{len(restent)} à expliquer.**" if restent else "Aucun écart sans raison écrite.")
    texte += ["", "| Route | Classe | Raison | Neo4j / Obrain |", "|---|---|---|---|"]
    for route, classe, raison, dits in sorted(juges, key=lambda j: (j[2] is not None, j[1], j[0])):
        if classe != "identique":
            texte.append(f"| `{route}` | {classe} | {'**à expliquer**' if raison is None else raison} | {'<br>'.join(dits)} |")
    comparees = {route for route, classe, _, _ in juges if classe not in ("hors des données", "manque")}
    tables = (("Champs qui ne sont pas comparés", admis.CHAMPS), ("Champs comparés à trois dix-millièmes", admis.PROCHES),
              ("Listes dont Obrain doit dire au moins autant", admis.PARTIELLES))
    for titre, table in tables:
        texte += ["", f"{titre} :", ""]
        for route in sorted(comparees & table.keys()):
            texte += [f"- `{route}` `{champ}` : {raison}" for champ, raison in sorted(table[route].items())]
    laisses = {route: vides(source[route]["reponse"]) for route in sorted(comparees)}
    texte += ["", f"Champs que ce monde laisse vides, et que la comparaison ne juge donc pas : {sum(map(len, laisses.values()))}.", ""]
    texte += [f"- `{route}` {', '.join(f'`{ou}`' for ou in ici)}" for route, ici in laisses.items() if ici]
    texte += ["", *durees(source, copie, sorted(comparees))]
    texte = "\n".join(texte)
    if rapport:
        Path(rapport).write_text(texte + "\n")
    print(texte)
    return 1 if restent else 0
