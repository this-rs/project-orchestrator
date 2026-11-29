# Inventaire cognitif PO — manifeste de conversion (lot C03)

Version des règles : **c03-regles-v1**. Schéma du manifeste : 2. Encodage de la clé : `c03-cle-v1`. Source lue : `po@4a2e1b0f`
(`consolidation/obrain-default`, contient `main aafd1d41c`). Plan PO `bf3ab074`, tâche `b1cdf108`.

Ce document est **lu du code**, pas d'une base : aucune donnée utilisateur n'a été lue ni écrite, aucune
base, aucun pin, ni This, ni Atelier. Il est le pendant lisible de `src/storage/conversion_cognitive.rs`
(le test `every_rule_is_unique_and_quoted_by_the_document` garde les deux alignés). Le convertisseur
cognitif reste **séparé du migrateur métier** (`src/storage/migrator/`) et **sans raccord moteur**.

## Trois dispositions

| Disposition | Sens |
| --- | --- |
| `importer_fidele` | fait autoritatif prouvé, importé avec sa provenance |
| `reconstruire_derive` | score, index ou agrégat recalculé depuis une source fidèle, jamais copié. Source non prouvée : **rétrogradé** en lecture seule (`derive-sans-source-fidele`) |
| `conserver_lecture_seule` | lisible, jamais converti : non attribuable, décision de l'ancien moteur, doublon ambigu, **tout type sans règle** |

## Clé idempotente et manifeste

Clé d'une ligne : `sha256` du tableau JSON `[encodage, source, version, type, id, workspace, projet]`, une partie
de scope absente étant `null` (jamais une chaîne : elle ne peut pas rencontrer une valeur de même libellé, et la
ligne passe en lecture seule). Aucun champ n'est joint par un séparateur ; les comptes se regroupent par un tableau
JSON `[disposition, type, scope]`. Même clé, même contenu : une seule ligne, donc un rejeu donne le même manifeste octet pour
octet. Même clé, contenu différent : refus nommé. Les identifiants restent du texte (`0007` ≠ `7`).
Chaque ligne porte règle, version des règles, disposition, raison et `promotion_native: false`, toujours.

## Ancien codage de clé : collision, aucun lecteur, aucune migration

Le premier candidat (`94fa75f3`, jamais publié) joignait les champs par `|` et écrivait le scope
`workspace/projet` avec `∅` pour une partie absente. Trois paires d'identités distinctes y avaient la **même
préimage**, donc la même clé : `(source, version)` = `("s|x", "y")` et `("s", "x|y")` ; `("a/b", "c")` et
`("a", "b/c")` ; un scope absent (`None`) et la chaîne `∅`. Les tests de ce module prouvent d'abord l'égalité
des préimages v1, puis la séparation en `c03-cle-v1` (JSON structuré, `null` pour l'absence). Une première
paire de test (source `s`, id `x|y` contre source `s|x`, id `y`) ne collisionnait pas : la version s'intercale
entre la source et l'id. Elle est conservée comme contre-exemple de ce qui n'est pas une collision.

**Aucun manifeste ni lecteur de l'ancien codage n'existe dans ce périmètre** : l'ancien prototype n'a produit
aucune ligne durable. Si un manifeste issu de ce codage réapparaît, il est **refusé** ou **régénéré depuis les
descripteurs source** par `inventorier`. Il n'est jamais migré à partir de son hash, parce que ce hash est
ambigu : une clé v1 ne dit pas laquelle des identités en collision elle désignait.

## Inventaire

Les colonnes « source autoritative », « version » et « scope » décrivent ce que la règle lit ; la « clé » est
celle ci-dessus avec le `type` de la règle.

| Règle | Donnée et emplacement | Source autoritative | Version | Scope | Disposition |
| --- | --- | --- | --- | --- | --- |
| `syn-coactivation-attribuee` | `SYNAPSE {source:'coactivation'}` entre notes/décisions (`obrain/synapse.rs`) | PO, provenance `rule`+`measure`+`at` | po@4a2e1b0f | projet de la note source | importer fidèle — comme synapse historique agrégée, **jamais** comme événement causal |
| `syn-cosine` | `SYNAPSE {source:'cosine'}` (`create_synapses`) | dérivé des embeddings de notes | po@4a2e1b0f | projet | reconstruire si embeddings fidèles, sinon lecture seule. Sur obrain, l'embedding d'une note n'est ni écrit ni relu (`memoire.rs`) |
| `syn-ambigue` | `SYNAPSE` sans provenance, `source` absente ou inconnue, arête parallèle, membre désigné par un id numérique | aucune | po@4a2e1b0f | projet | lecture seule. Une association historique ne devient pas un engramme natif par égalité d'identifiant |
| `syn-oubliee` | arête `FORGOTTEN` (`forgotten_at`, `forgotten_reason`) | ancien moteur d'oubli | po@4a2e1b0f | projet | lecture seule (archive réversible de l'ancien moteur) |
| `note-activation` | `Note.last_activated`, `reactivation_count`, `last_reinforced_at` | PO | po@4a2e1b0f | projet | importer fidèle |
| `note-energie` | `Note.energy`, `energy_updated_at` | dérivé de l'activation et de la demi-vie | po@4a2e1b0f | projet | reconstruire depuis `note-activation` ; valeur stockée jamais copiée (O-COG : l'énergie est lue au moteur) |
| `note-cicatrice` | `scar_intensity` des notes et décisions | PO | po@4a2e1b0f | projet | importer fidèle ([0,1]) ; décroissance et guérison deviennent celles d'obrain sans perdre la pénalité |
| `note-auto-observee` | notes des détecteurs `system/observation-detector`, `system/rfc-detector` | heuristique | po@4a2e1b0f | projet | lecture seule, aucune promotion en observation native |
| `horloge-maintenance` | `Project.last_deep_maintenance_at` | PO | po@4a2e1b0f | projet | importer fidèle |
| `bras-routage` | `RoutingArm` (`alpha`, `beta`, `n`, coûts, latences) | pli du journal de décisions | po@4a2e1b0f | workspace/projet de la classe | reconstruire si journal complet depuis la création du bras, sinon lecture seule |
| `decision-routage` | `RoutingDecision.json` (`CognitiveDecision` : signature, `chosen`, `used`, `outcome`, `arms_snapshot`, stage) | ancien moteur de routage | po@4a2e1b0f | session / tâche / run | lecture seule : trace, aucun apprentissage, **aucune promotion du résultat A/B** (`shadow` et `advisory` ne deviennent pas `auto`) |
| `segment-conversation` | `ConversationSegment`, `ConversationBoundary` (`neo4j/segment.rs`, pas de port obrain) | dérivé d'observations non persistées | po@4a2e1b0f | conversation | lecture seule : rien à reconstruire |
| `type-inconnu` | tout type sans règle | aucune | — | tel que déclaré | lecture seule (défaut sûr, jamais écarté ni importé) |

## Lu du code, sans effet dans C03

- `cognitive/replay.rs`, `signature.rs`, `observe.rs`, `conversation_graph.rs`, `feedback.rs` sont **purs** : ils
  ne persistent rien. `replay.rs` rejoue un journal sans rien activer (`decay` = 1.0 en production) ; la
  récompense de `feedback.rs` est une fonction pure de `Outcome`.
- Les `Observation` par tour ne sont pas stockées : c'est pourquoi les segments restent en lecture seule.
- Les passes d'oubli de `obrain/memoire.rs` écrivent déjà `FORGOTTEN` sans détruire ; leur ordre d'archivage
  est total et nommé dans ce module. C03 ne les rejoue pas.

## Attendus et exclusions : synapses dirigées, poids f64 exact, projection q16

Vérifié dans le code de ce lot, sans nouvelle règle ni store :

- **Présent** : le poids d'une synapse est porté dans `attributs.weight` **comme texte exact de la source** et
  entre dans le `hash` de contenu. Deux f64 voisins d'un ulp (`0.1` et `0.10000000000000002`) donnent deux
  contenus (test `a_weight_is_kept_as_its_exact_text_and_distinguishes_neighbouring_f64`).
- **Absent** : aucun champ typé de **direction** (elle n'est qu'une convention de l'`id`, `a->b`), aucun champ
  f64 typé, **aucune projection native q16** (C05). Le manifeste C03 ne représente donc pas encore, de façon
  séparée et vérifiable, « poids f64 exact » et « projection q16 ».
- **Exclusion** : C03 ne calcule jamais un q16 et ne dérive jamais un poids d'un q16 ; la projection native est
  un dérivé de C04/C05, jamais une source.
- **Bloquant pour une conversion globale sans perte** : il faut des champs typés `de`, `vers` (membres typés par
  UUID) et `poids_f64` (bits exacts) dans la ligne, la projection q16 restant un champ distinct produit par C05.
  Non ajouté ici : c'est un changement de contrat à décider avec D02/C05, pas une règle de fusion.

## À instruire, non décidé ici

- Le seuil « journal complet » d'un bras (`bras-routage`) demande de dater la création de chaque bras : à fixer
  avec D02 sur une copie, pas ici.
- `note-cicatrice` suppose que la valeur courante est la référence ; si D02 trouve des passes de guérison
  non rejouables, la règle devient « importer + marquer l'âge inconnu ».
- Les notes `memory_horizon` / `consolidated` relèvent de D02 (Note), pas de C03.
- Ce lot ne qualifie rien : C03 attend C01 et D02 ; aucun raccord au moteur.

## Rejouer

```
cargo test --test conversion_cognitive_temoin   # inclut les tests du module, par #[path]
```
