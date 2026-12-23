"""Comparer la forme de deux bases, comme `forme.cypher` la compte dans Neo4j : combien de nœuds de chaque étiquette,
ce qu'est chaque propriété et combien l'ont, et les étiquettes que chaque lien joint."""
import json
from pathlib import Path

import exceptions as admis

# Obrain lit en entier une étiquette d'au plus tant de nœuds, et un sur tant des autres (`src/obrain/causes.rs`).
LUE_EN_ENTIER = 1000


def lire(chemin):
    """Les lignes de `forme.cypher`, par genre : combien, et de quels types."""
    genres = {genre: {} for genre in ("noeuds", "propriete", "lien", "liens", "propriete-de-lien")}
    for ligne in Path(chemin).read_text().splitlines():
        genre, cle, combien, types = ligne.split("|", 3)
        genres[genre][cle] = int(combien), set(types.split(","))
    return genres


def dire(ecarts, sinon):
    print("\n".join(sorted(ecarts) or [sinon]))
    return 1 if ecarts else 0


def des_proprietes(source, rendue, genre, porteurs):
    """Ce qui change dans les propriétés de ce que les deux bases ont."""
    for cle in source[genre].keys() | rendue[genre].keys():
        porteur = cle.split(" ")[0]
        if porteur not in source[porteurs] or porteur not in rendue[porteurs]:
            continue
        avant, apres = (forme[genre].get(cle, (0, set())) for forme in (source, rendue))
        if avant[1] != apres[1]:
            yield cle, f"{' ou '.join(sorted(avant[1])) or 'rien'} / {' ou '.join(sorted(apres[1])) or 'rien'}"
        elif avant[0] == source[porteurs][porteur][0] and apres[0] != rendue[porteurs][porteur][0]:
            yield cle, f"toujours là / {apres[0]} fois sur {rendue[porteurs][porteur][0]}"


def formes(source, rendue):
    """La base rendue a un second monde, écrit sur Obrain seul. Il a la forme de ce que l'adaptateur de Neo4j écrit : les
    mêmes propriétés, des mêmes types, et vides, ou absentes, là où elles peuvent l'être dans la source ; les mêmes liens."""
    source, rendue = lire(source), lire(rendue)
    ecarts = [*des_proprietes(source, rendue, "propriete", "noeuds"),
              *des_proprietes(source, rendue, "propriete-de-lien", "liens")]
    for cle in source["lien"].keys() ^ rendue["lien"].keys():
        de, _, vers = cle.split(" ")
        if cle in source["lien"] or {de, vers} <= source["noeuds"].keys():
            ecarts.append((cle, "un lien de la source / rien" if cle in source["lien"] else "rien / un lien"))
    restent = [f"{cle} : {ecart}" for cle, ecart in ecarts if cle not in admis.FORMES]
    for cle, ecart in ecarts:
        if cle in admis.FORMES:
            print(f"{cle} : {ecart} (admis : {admis.FORMES[cle]})")
    lues = len(source["propriete"]) + len(source["propriete-de-lien"])
    return dire(restent, f"{lues} propriétés et {len(source['lien'])} liens, les mêmes")


def schema(source, releve):
    """La forme que la copie dit d'elle-même (`/api/graph/schema`), face à celle de la source, comptée : rien n'y est
    inventé, et rien n'y manque de ce qui part d'une étiquette que la copie lit en entier."""
    source = lire(source)
    reponse = json.loads(Path(releve).read_text())["/api/graph/schema"]["reponse"]
    dits = {f"{lien['from']} {lien['edge']} {lien['to']}" for lien in reponse["edges"]}
    entiers = {cle for cle in source["lien"] if source["noeuds"][cle.split(" ")[0]][0] <= LUE_EN_ENTIER}
    ecarts = [f"{cle} : la source ne l'a pas" for cle in dits - source["lien"].keys()]
    ecarts += [f"{cle} : la copie ne le dit pas" for cle in entiers - dits]
    dites = f"{len(dits)} liens sur {len(source['lien'])}, dont les {len(entiers)} qui partent d'une étiquette lue en entier"
    return dire(ecarts, f"la copie dit {dites}")
