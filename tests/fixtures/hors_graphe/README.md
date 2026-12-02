# Temoin hors graphe (lot D05)

**Tout est fictif.** Aucun octet de conversation, de secret ou de document reel n'est present ici.
Le contrat qu'applique ce temoin est ecrit dans `docs/migration/HORS-GRAPHE-INVENTAIRE.md`.

| Fichier | Role |
| --- | --- |
| `manifeste.v1.json` | le manifeste versionne : catalogue des classes + une entree par artefact |
| `cas.json` | les scenarios, et quel temoin chacun relit |
| `temoin/` | l'arbre fictif : transcriptions, blob de document, orphelin |

## Regles du temoin

- un fichier present qu'aucune entree ne nomme est un **orphelin** (`lecture_seule`) ;
- une entree `reprise` exige fichier present, empreinte enregistree **et** concordante, classe
  reprenable, instance declaree ; un seul de ces points manquant la fait basculer en
  `incompatible` ou `lecture_seule`, avec une raison nommee ;
- une entree sans `hash.valeur` doit porter une `raison`, et ne peut jamais etre `reprise`.

## Verifier

```
python3 scripts/check_hors_graphe_manifest.py          # texte
python3 scripts/check_hors_graphe_manifest.py --json   # verdicts + erreurs
```

Le script refuse tout chemin hors de ce repertoire : il ne peut pas etre pointe sur des donnees
reelles.

## Ajouter un cas

1. deposer le fichier fictif sous `temoin/` (jamais un octet reel) ;
2. ajouter l'entree au `manifeste.v1.json` avec `hash` (sha256 des octets), `taille`,
   `attendu {disposition, raison}` ;
3. nommer l'entree dans un cas de `cas.json` — un artefact non couvert fait echouer la verification ;
4. relancer le script : il doit rester `OK`.
