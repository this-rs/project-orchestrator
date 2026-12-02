# Fixtures de l'exporteur de copie gelée (D05, incrément 2)

**Tout est fictif.** Aucun octet de conversation, de document ou de clé réels. Ce dossier est lu
uniquement par `scripts/check_export_hors_graphe.py`, toujours dans un dossier de sortie temporaire.

| Cas | Ce qu'il éprouve |
| --- | --- |
| `cas-valide/` | export nominal : transcription + blob + pièce jointe en `reprise`, transcription absente en `fichier-absent`, fichier non référencé en `orphelin`, `identity.key` en `secret-hors-manifeste` **sans longueur ni empreinte** |
| `cas-instance-non-attestee/` | instance de provider hors de `instances_attestees` → `lecture_seule` / `instance-absente` |
| `cas-double-id/` | deux sessions déclarant le même `transcript_id` → refus `double-id` |
| `cas-sans-hash/` | document sans `sha256` → refus `procedure-sans-hash` |
| `cas-hors-racine/` | `transcript_id` qui sort de la copie → refus `hors-racine` |
| `cas-provenance-divergente/` | source des références ≠ `--source` → refus `provenance-divergente` |

Deux cas ne sont pas des dossiers : **racine absente** et **racine = profil actif** sont construits sous
`/tmp` par le vérificateur (le profil actif est un profil **factice**, jamais le vrai).

`references.json` décrit ce que PO exporte : sessions, documents, pièces jointes, `instances_attestees`,
`source` et `format_version`. C'est la seule source de l'exporteur — aucune base n'est ouverte.

## Vérifier

```
python3 scripts/check_export_hors_graphe.py     # 56 contrôles, aucun build
```

## Ajouter un cas

1. créer `cas-<nom>/references.json` et l'arbre fictif attendu ;
2. ajouter l'attente dans `scripts/check_export_hors_graphe.py` (code de sortie, raison, ou disposition) ;
3. relancer : le vérificateur doit rester `OK`, et rougir si la garde correspondante est retirée.
