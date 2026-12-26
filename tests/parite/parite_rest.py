#!/usr/bin/env python3
"""Parité des lectures REST (porte G6) : les mêmes requêtes, posées à deux serveurs PO qui portent les
mêmes données, rendent les mêmes réponses.

    parite_rest.py peupler  <url> <dépôt> <monde.json> [<suffixe>]
    parite_rest.py attendre <url>
    parite_rest.py completer <url> <monde.json>
    parite_rest.py relever  <url> <monde.json> <relevé.json>
    parite_rest.py comparer <relevé de la source> <relevé de la copie> [<rapport.md>]
    parite_rest.py formes   <forme de la source> <forme de la base rendue>
    parite_rest.py schema   <forme de la source> <relevé de la copie>
    parite_rest.py rejouer  <url de la source> <url de la copie> <journal> [<rapport.md>]
    parite_rest.py repeter  copie    <orchestrator> <dossier>
    parite_rest.py repeter  lectures <orchestrator> <dossier> <journal>
    parite_rest.py repeter  retour   <orchestrator> <dossier> [<journal>]

`peupler` écrit un monde par les routes du serveur (`monde.py`) : un projet dont le code est celui du dépôt
donné, ce qui l'entoure, et des conversations avec le modèle de `modele_d_essai.py`. Il échoue si une écriture
est refusée. Il parle au nom d'un compte que la configuration du serveur doit connaître (`serveur_po.py`).

`attendre` rend la main quand l'analyse du code de chaque projet a suivi sa dernière synchronisation.

`completer` remet au monde ce que l'entretien d'un démarrage a pu en défaire.

`relever` lit toutes les routes GET de `docs/parity/inventory.tsv`, avec leurs paramètres (`lectures.py`).

`comparer` classe chaque route (`oracle.py`), et finit en échec s'il reste un écart sans raison écrite
(`exceptions.py`) :

    identique         la même réponse, et elle dit quelque chose
    ordre             les mêmes éléments, dans un autre ordre
    approchée         d'autres voisins, au moins aussi proches : Neo4j les cherche à peu près
    valeur            une réponse différente
    classement        la première réponse d'une recherche n'est pas la même, ou n'est pas seule devant
    état, panne       deux codes HTTP différents, ou une erreur du serveur, même des deux côtés
    instable          un code ou un champ change d'une lecture à l'autre
    refus attendu     le même refus, celui qui est écrit
    muette            la même réponse vide
    manque            la route n'a pas été lue
    hors des données  la route ne parle pas de la base

`formes` compare deux bases Neo4j comme `forme.cypher` les compte, `schema` ce que la copie dit de sa forme à celle
de la source (`formes.py`).

`rejouer` pose aux deux serveurs les lectures qu'un journal de PO a gardées, celles d'un vrai jour par exemple
(`rejouer.py`), et finit en échec s'ils ne sont pas d'accord.

`repeter` joue la bascule entière sur une copie de la vraie base, et la mesure : la copie, un jour de lectures sur les
deux, le retour (`repetition.py`).
"""
import sys

from formes import formes, schema
from lectures import relever
from monde import attendre, completer, peupler
from oracle import comparer
from rejouer import rejouer
from repetition import repeter

COMMANDES = {
    "peupler": (peupler, 3, 4),
    "attendre": (attendre, 1, 1),
    "completer": (completer, 2, 2),
    "relever": (relever, 3, 3),
    "comparer": (comparer, 2, 3),
    "formes": (formes, 2, 2),
    "schema": (schema, 2, 2),
    "rejouer": (rejouer, 3, 4),
    "repeter": (repeter, 3, 4),
}

if __name__ == "__main__":
    commande, *args = sys.argv[1:] or [""]
    faire, moins, plus = COMMANDES.get(commande, (None, 0, 0))
    if faire is None or not moins <= len(args) <= plus:
        sys.exit(__doc__)
    sys.exit(faire(*args))
