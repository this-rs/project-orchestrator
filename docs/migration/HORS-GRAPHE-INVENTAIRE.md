# Inventaire hors graphe de PO — manifeste, empreintes et dispositions (lot D05)

Version des règles : **d05-hors-graphe-v1**. Schéma du manifeste : **1**. Source lue :
`po@4a2e1b0f` (`consolidation/obrain-default`, contient `main aafd1d41c`). Plan PO
`bf3ab074`, tâche `99fe13a8`.

Ce document est **lu du code**, pas d'une base : aucune transcription, aucun secret, aucune donnée
réelle n'a été ouvert, lu ni écrit ; aucune écriture dans un store, aucun changement de pin, aucun
déploiement. Il est le pendant lisible de `scripts/check_hors_graphe_manifest.py`, qui refuse un
document où manquerait une disposition ou une raison (`controler_document`). Le témoin
`tests/fixtures/hors_graphe/` est **synthétique et fictif**.

## Ce que ce lot possède — et ce qu'il ne possède pas

D05 possède **les artefacts qui vivent hors du graphe**, et la décision écrite de leur sort :
reprise, lecture seule, reconstitution, incompatibilité.

| Lot | Ce qu'il possède | Ce que D05 lui laisse |
| --- | --- | --- |
| D01 | la référence Neo4j figée, l'inventaire des chemins de fichiers du graphe | les fichiers qui ne sont pas dans le graphe |
| C03 | la conversion des données cognitives (synapses, énergie, routage) | rien : aucun artefact cognitif n'est un fichier hors graphe |
| H03 | la reprise d'une session de bout en bout (événements, ordre, ack) | la **décidabilité** de cette reprise côté fichiers |
| P09 | le journal de chat durable | nomme qu'il n'existe pas encore comme fichier (voir plus bas) |

Corollaire explicite : **D05 ne prouve aucune reprise réelle**. Il rend une reprise *décidable* et
*nommable* à partir des artefacts ; l'exécuter appartient à H03, sur la qualification D02.

## Les quatre dispositions

| Disposition | Sens | Ce qui l'autorise |
| --- | --- | --- |
| `reprise` | l'état se relit tel qu'il a été laissé | fichier **présent**, empreinte **enregistrée**, **concordante**, classe **reprenable**, instance/propriétaire **déclaré** |
| `lecture_seule` | lisible, jamais repris | empreinte non calculable, instance disparue, propriétaire étranger, artefact facultatif absent, **orphelin** |
| `reconstitution` | l'état se recalcule depuis une source fidèle, jamais copié | classe **dérivable** (répertoire neutre, cache de modèle) |
| `incompatible` | refusé, nommé, jamais silencieux | secret, hors procédure d'un autre propriétaire, fichier absent d'une classe requise, empreinte divergente |

## Ce qui n'est PAS hors graphe aujourd'hui — et qu'il ne faut pas inventer

Un manifeste qui créerait un fichier pour ces objets fabriquerait une **source concurrente** du graphe.

- **Journal de chat** : ce sont des nœuds `ChatEvent` dans le graphe, pas un fichier. Le journal
  durable est le lot **P09** ; D05 déclare qu'il n'existe pas encore, il ne le remplace pas.
- **Enregistrement de session** (`src/chat/session_record.rs:1-14`) : `title`, `preview`,
  `message_count`, `total_cost_usd` sont une **projection** écrite dans le nœud.
- **`resume_token`, `capabilities`, `engine`, `execution_place`, `access`** (`src/neo4j/models.rs:342`
  et suivants) : des champs du nœud, qui **nomment** l'état hors graphe sans le contenir.
- **Empreinte de reprise** (`src/chat/resume_guard.rs`, PYSR-2) : JSON dans le nœud, qui porte les
  **noms** des serveurs MCP — jamais leur environnement ni leurs en-têtes.
- **`PlanRun`, `AgentExecution`, ancres, notes, décisions** : graphe.

## Inventaire

« Propriétaire » = le fichier de code qui lit ou écrit l'artefact. « Modèle de chemin » = la forme
réelle dans le code ; `<app>` est le répertoire applicatif de la plateforme
(`~/Library/Application Support/project-orchestrator` sur macOS, `%LOCALAPPDATA%\ProjectOrchestrator`
sur Windows).

| Classe | Propriétaire (code) | Modèle de chemin | Format | Portée | Identifiant provider | Nominale | Exigence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `transcription-native` | `src/chat/provider/transcripts.rs` (`dir_for:140`, `store_for:147`) + `nexus::FileTranscriptStore` | `<app>/native-transcripts/<instance>/<transcript_id>.json` | json, conversation **octet pour octet** | session | `{"kind":"native","transcript_id":…}` dans `resume_token` | `reprise` | requise |
| `conversation-cli` | le CLI Claude Code ; PO n'a que le jeton (`transcripts.rs:181`) | non connue de PO | jsonl, propriété du CLI | session | `{"kind":"claude_code",…}` (jeton hérité) | `lecture_seule` | facultative |
| `document-blob` | `src/documents/store.rs` (`default_storage_dir:117`, `path_for:181`, `put:193`) | `<app>/documents/<h[0..2]>/<h[2..4]>/<sha256>` | octets bruts | projet | — | `reprise` | requise |
| `piece-jointe-message` | `src/chat/message_attachments.rs` (bloc `<po-attachments>`) | le blob du document visé | référence `{id, filename, type, size}` | session | — | `reprise` | requise |
| `repertoire-neutre` | `src/chat/neutral_place.rs` (`ORPHAN_MAX_AGE` = 24 h) | `<app>/chat-neutral/<session_id>` | répertoire vide | session | — | `reconstitution` | facultative |
| `artefact-validation` | `src/tool_digest/store.rs:81` + `src/validate/mod.rs:169` | `<PO_VALIDATE_STORE_DIR\|tmp/po-validate-artifacts>/<sha256>` | octets bruts (sortie d'outil) | appel d'outil | — | `lecture_seule` | facultative |
| `cache-modele-embeddings` | `src/embeddings/fastembed.rs:192` (`FASTEMBED_CACHE_DIR`) | `<FASTEMBED_CACHE_DIR\|défaut fastembed>/` | fichiers du modèle | instance | — | `reconstitution` | facultative |
| `cle-identite` | `src/identity/mod.rs` (`IDENTITY_FILE:29`, `save_to_file:135`) | `<app>/identity.key` (+ `identity.key.tmp`) | json, clé privée | instance | did:key | `incompatible` | requise |
| `coffre-secrets` | `src/vault/` + `src/chat/provider/credentials.rs:3` | non déclarée au manifeste | valeur secrète | instance de provider | `vault:<nom>` / `env:<VAR>` / `none` | `incompatible` | requise |
| `journal-obrain-wal` | obrain au pin déclaré — **pas PO** | non déclarée à PO | journal du moteur | base | — | `incompatible` | facultative |

## Chaîne de décision (dans cet ordre, un retour nommé par règle)

| # | Condition | Verdict | Raison |
| --- | --- | --- | --- |
| R1 | classe `cle-identite` ou `coffre-secrets` | `incompatible` | `secret-hors-manifeste` |
| R2 | disposition nominale `incompatible` (propriétaire étranger) | `incompatible` | `hors-procedure` |
| R3 | classe **dérivable** | `reconstitution` | `reconstruit-depuis-la-source` |
| R4 | aucune empreinte enregistrée | `incompatible` si aucune raison ; sinon `lecture_seule` | `empreinte-sans-raison` / `empreinte-non-calculable` |
| R5 | fichier absent | `incompatible` si **requise**, `lecture_seule` sinon | `fichier-absent` / `absent` |
| R6 | empreinte ou taille non concordante | `incompatible` | `hash-divergent` |
| R7 | transcription native dont l'instance n'est pas déclarée | `lecture_seule` | `instance-absente` |
| R8 | sinon | la disposition nominale de la classe | `presente-et-conforme` |
| R9 | fichier présent qu'aucune entrée ne nomme | `lecture_seule` | `orphelin` |

R1 et R2 s'appliquent avant la résolution du chemin et le calcul d'empreinte.
La sortie JSON indique `"present": null` pour ces entrées, dont la présence
n'a pas été vérifiée.

Deux invariants en découlent, et le vérificateur les contrôle après coup
(`controler_reprises`) : **une `reprise` exige présence ET empreinte enregistrée ET concordance ET
classe reprenable** ; et **rien d'absent, d'orphelin, de secret ou de divergent n'est jamais une
reprise attestée**. Un `reprise` sans empreinte est impossible par construction : c'est le sens de
`empreinte-non-calculable`.

## Manifeste (schéma 1)

```json
{
  "schema_version": 1,
  "regles_version": "d05-hors-graphe-v1",
  "source": "po@4a2e1b0f (…)",
  "racine_temoin": "tests/fixtures/hors_graphe/temoin",
  "instances_declarees": ["native-temoin"],
  "catalogue": { "<classe>": { "source_autoritative", "proprietaire", "modele_chemin", "format",
                               "version_format", "disposition_nominale", "exigence",
                               "derivable", "droits" } },
  "artefacts": [
    { "classe", "id", "source", "portee": {"type","id"}, "instance",
      "identifiant_provider", "chemin",
      "hash": {"algo":"sha256", "valeur": "<64 hex> | null", "raison": "<si null>"},
      "taille", "attendu": {"disposition","raison"}, "note" }
  ]
}
```

Le tuple exigé par D05 — **(source, id, hash, taille, version)** — se lit : `source` +
`classe` + `id` ; `hash.algo`/`hash.valeur` ; `taille` ; `version_format` du catalogue (et
`schema_version`/`regles_version` du manifeste). Une entrée **sans `hash.valeur`** est autorisée
**seulement** avec une `raison`, et elle ne peut alors jamais être `reprise`.

Le `catalogue` porte la règle ; les `artefacts` portent le constat. Un artefact non déclaré dans le
catalogue est refusé (`classe inconnue`), une clé `(classe, id)` dupliquée aussi.

## Témoin synthétique

`tests/fixtures/hors_graphe/` : un manifeste, un fichier de cas, et un arbre fictif —
deux transcriptions conformes, une divergente, une absente, un blob conforme et un blob absent, un
orphelin. **Aucun octet réel.** Un cas `redemarrage-sans-effet-double` vérifie que le fichier perdu
par un hôte qui garde les transcriptions en mémoire reste `incompatible` à la seconde passe : rien
ne devient `reprise` par répétition.

| Cas | Ce qu'un humain doit lire |
| --- | --- |
| `session-ancienne-reprenable` | transcription + blob + pièce jointe concordants → trois `reprise` |
| `fichier-absent` | le jeton nomme un fichier disparu, une puce pointe un blob disparu → `fichier-absent` nommé |
| `redemarrage-sans-effet-double` | même verdict aux deux passes ; aucun `reprise` par répétition |
| `instance-disparue` | fichier conforme mais instance retirée → `instance-absente`, lecture seule |
| `hash-divergent` | octets ≠ empreinte enregistrée → `hash-divergent`, jamais `reprise` |
| `reconstitution` | répertoire neutre et cache de modèle → `reconstruit-depuis-la-source` |
| `secret` | clé d'identité et valeur du coffre → `secret-hors-manifeste` |
| `hors-propriete` | WAL obrain, conversation CLI, sortie d'outil → `hors-procedure` / `empreinte-non-calculable` / `absent` |
| `orphelin` | fichier présent, aucune entrée → `orphelin`, lecture seule |

## Ce que la vérification prouve — et ce qu'elle ne prouve pas

Prouvé : les règles s'appliquent de façon déterministe sur le témoin ; le document et le code ne
divergent pas ; une reprise ne peut pas naître d'un orphelin, d'un absent, d'un secret ni d'une
divergence ; deux passes donnent le même digest.

Non prouvé, et hors de portée de ce lot : qu'une session **réelle** reprenne (H03) ; que les octets
d'une transcription réelle soient ceux que nexus a écrits (D05 n'enregistre que l'empreinte de ce
qu'il a vu) ; qu'une copie de base porte ces fichiers (D01/D02).

## À instruire, non décidé ici

- **Jetons hérités** (`conversation-cli`) : PO nomme la conversation, il ne peut pas l'empreindre. Faut-il
  la copier, ou la déclarer définitivement lecture seule ? Décision de H03 sur une vraie paire.
- **Windows** : `0600`/`0700` n'existent pas ; la protection est l'ACL du profil. Le manifeste enregistre
  le modèle Unix ; une vérification Windows doit nommer ce qu'elle ne peut pas attester.
- **Racine des documents configurable** : `documents.storage_dir` (`config.yaml`) déplace `<app>/documents`.
  Le manifeste porte le modèle, pas la valeur résolue : la résolution appartient au passage qui vérifie.
- **Suppression d'un blob** : `DocumentStore::delete` est primitif, sans compteur de références. Deux nœuds
  peuvent pointer un blob supprimé ; le résultat est deux `fichier-absent` nommés — jamais un silence.
- **Artefacts de validation** : ils vivent dans le temporaire du système, sans politique de rétention.
  D05 les déclare facultatifs et en lecture seule ; une rétention est une décision d'exploitation (X01).
- **WAL obrain** : la seule reprise admise est la publication attestée de **D03**. Un WAL copié à la main
  n'est pas une preuve.
- **Qualification** : D05 reste `pret inventaire` tant que D02 et H03 n'ont pas attesté une reprise réelle.

## Rejouer

```
python3 scripts/check_hors_graphe_manifest.py
python3 scripts/check_hors_graphe_manifest.py --json | head -40
```

Aucun build, aucune base, aucun accès réseau : le vérificateur refuse tout chemin hors de
`tests/fixtures/hors_graphe`.
