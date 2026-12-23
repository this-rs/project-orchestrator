#!/usr/bin/env python3
"""Parité des lectures REST (porte G6) : les mêmes requêtes, posées à deux serveurs PO qui portent les
mêmes données, rendent les mêmes réponses.

    parite_rest.py peupler  <url> <dépôt> <monde.json> [<suffixe>]
    parite_rest.py relever  <url> <monde.json> <relevé.json>
    parite_rest.py comparer <relevé de la source> <relevé de la copie> [<rapport.md>]

`peupler` écrit un monde par les routes du serveur (`monde.py`) : un projet dont le code est celui du dépôt
donné, ce qui l'entoure, et des conversations avec le modèle de `modele_d_essai.py`. Il échoue si une écriture
est refusée. Il parle au nom d'un compte que la configuration du serveur doit connaître (`serveur_po.py`).

`relever` lit toutes les routes GET de `docs/parity/inventory.tsv`, avec leurs paramètres (`lectures.py`).

`comparer` classe chaque route (`oracle.py`), et finit en échec s'il reste un écart sans raison écrite
(`exceptions.py`) :

    identique         la même réponse, et elle dit quelque chose
    ordre             les mêmes éléments, dans un autre ordre
    valeur            une réponse différente
    classement        la première réponse d'une recherche n'est pas la même, ou n'est pas seule devant
    état, panne       deux codes HTTP différents, ou une erreur du serveur, même des deux côtés
    instable          un code ou un champ change d'une lecture à l'autre
    refus attendu     le même refus, celui qui est écrit
    muette            la même réponse vide
    manque            la route n'a pas été lue
    hors des données  la route ne parle pas de la base
"""
import sys

from lectures import relever
from monde import peupler
from oracle import comparer

COMMANDES = {"peupler": (peupler, 3, 4), "relever": (relever, 3, 3), "comparer": (comparer, 2, 3)}

if __name__ == "__main__":
    commande, *args = sys.argv[1:] or [""]
    faire, moins, plus = COMMANDES.get(commande, (None, 0, 0))
    if faire is None or not moins <= len(args) <= plus:
        sys.exit(__doc__)
    sys.exit(faire(*args))
