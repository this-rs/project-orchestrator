# Les liens de PO et ceux de this-rs : ce que le framework peut porter, essayé

Écrit le 26/12/2026 sur `consolidation/obrain-default` (`a86772f0`), avec this-rs `4638d3d` (celui
de PO) et `cc91dd8` (son `main` ce jour) : `src/links` et `src/core/link.rs` y sont identiques.

**La question.** this-rs a des entités et des liens natifs. PO ne lui en déclare aucun
(`links_config()` rend deux listes vides dans tous les domaines) : le framework héberge nos routes,
il ne connaît pas notre modèle. Le lui déclarer simplifierait-il l'écran et le serveur ?

**La réponse.** Oui pour la justesse, peu pour le volume.
1. Déclarer nos liens une fois comble de vrais trous : 10 sortes de liens sur 28 se posent et ne se
   retirent pas, une ne se relit même pas.
2. Les liens pèsent 872 lignes sur 8 395 dans les écrans portés, 384 sur 26 701 dans les domaines du
   serveur. Ce n'est pas là que React est gros.
3. Les routes de liens de this-rs ne peuvent pas servir les nôtres telles quelles : quatre défauts,
   reproduits plus bas, dont un qui enregistre le lien à l'envers en répondant 201.

Les mesures sont celles du jour de l'étude. Ce qui a été corrigé depuis est dit au § 6.

## 1. Les liens que l'on pose et que l'on retire

28 sortes, 47 opérations REST. Sont exclus la contenance (un plan naît dans son projet), ce qui est
calculé (`CALLS`, `CO_CHANGED`, `SYNAPSE`…) et ce qui fait date (« remplace »).
« Vu de » : une route du domaine le dit, hors `/api/graph/neighborhood`.

| Lien | Se retire | Vu du premier | Vu du second |
|---|---|---|---|
| plan → projet | oui | oui | oui |
| plan → objectif de projet | oui | oui (#1607) | oui |
| plan → objectif d'espace | oui | oui (#1607) | oui |
| tâche → tâche (attend) | oui | oui | oui |
| **tâche → objectif de projet** | **non** | non | oui |
| **tâche → objectif d'espace** | **non** | non | oui |
| **tâche → version** | **non** | non | oui |
| commit → version | oui | non | oui |
| **commit → tâche** | **non** | non | oui |
| **commit → plan** | **non** | non | oui |
| décision → ce qu'elle touche | oui | oui | oui |
| note → ce qu'elle concerne | oui | oui | oui |
| note ou décision → skill | oui | non | oui |
| persona → fichier | oui | oui | oui |
| persona → fonction, note, décision, skill, protocole, graphe, persona (7) | oui | oui | non |
| projet → espace | oui | non | oui |
| composant → composant | oui | par la topologie | par la topologie |
| **composant → projet** | **non** | par la topologie | non |
| **ressource → projet** (fournit, utilise) | **non** | **non** | **non** |
| **graphe de fonctionnalité → code** | **non** | oui | non |
| **protocole → skill** | **non** | oui | non |
| **conversation → plan ou tâche** | **non** | oui | oui |

Un commit rattaché à la mauvaise tâche l'est donc pour toujours, par l'API comme par les outils des
agents. Pour deux de ces liens, le geste existe en base et rien ne l'expose
(`remove_task_from_workspace_milestone`, `remove_entity_from_feature_graph`). Le lien ressource →
projet s'écrit et ne se lit nulle part : `get_resource_implementers` et `get_resource_consumers`
n'ont aucun appelant, et `REL_LAYERS` ne le connaît pas.

**La cause est la même partout** : chaque lien est un morceau de code écrit à part, dans un domaine,
pour un bout. Rien ne dit qu'il en manque la moitié.

## 2. Ce que PO sait déjà faire

- `GET /api/graph/neighborhood` lit les liens d'une fiche par les deux bouts, à coût borné, pour les
  45 lignes de `REL_LAYERS`. Il est fait pour dessiner : 400 nœuds au plus, sans pages par lien.
- `GET /api/graph/schema` compte les liens qui existent. Son commentaire le dit : « mesuré, jamais
  déclaré ». C'est la déclaration qui manque.
- `there()` (`src/modules/mod.rs`) refuse un lien vers ce qui n'existe pas (#1590).

## 3. Ce que this-rs fait de nos liens

Trois de nos liens (plan → objectif, tâche → tâche, plan → fichier) déclarés à this-rs, son service en
mémoire, une lecture d'entité à 1 ms. Programme et sortie : [`23-liens-thisrs.raw.txt`](23-liens-thisrs.raw.txt).

| Geste | Résultat | Où le corriger |
|---|---|---|
| Demander à une fiche ses liens possibles | bon, dans les deux sens | |
| Lire par un bout ou par l'autre | bon | |
| **Lier depuis l'autre bout** (`POST /milestones/{m}/plans/{p}`) | **201, lien enregistré à l'envers**, l'objectif ne le montre pas | this-rs |
| **Délier depuis l'autre bout** | **404**, le lien existe | this-rs |
| **Une page de 20 sur 1 000 liens** | **1 000 lectures, 2,35 s** (100 liens : 100 lectures, 0,23 s) | this-rs |
| **Un bout qui n'est pas un UUID** (chemin d'un fichier, empreinte d'un commit) | **400** | this-rs |
| Lier deux fois | deux liens | service de PO |
| Lier vers ce qui n'existe pas | 201 | service de PO |
| Une fiche liée illisible | rendue sans son contenu, sans le dire | service de PO |

Le lien à l'envers est un oubli, pas un choix : `create_link` (`src/links/handlers.rs:514`) prend
l'entité de l'adresse pour source quel que soit le sens, là où `create_linked_entity` (`:555`) traite
les deux. La page, elle, est coupée après l'enrichissement de tous les liens (`:246`).

L'étude 08 notait qu'il n'y a pas de crochet après une écriture : ce n'est plus vrai pour les liens,
`EventedLinkService` publie `LinkEvent::Created` et `Deleted`.

**L'écran.** Dans `this-ui`, la pièce des relations retrouve les fiches liées par un champ que porte
la cible, parmi des lignes toutes chargées : elle montre un à plusieurs. Nos 28 liens sont presque tous
plusieurs à plusieurs. Ses textes sont en français, PO en parle 13.

**La base.** `ObrainLinkService` range chaque lien dans un nœud `_link:…` ; nos liens sont des arêtes
typées. Le prendre voudrait dire recopier la base et réécrire les requêtes qui suivent ces arêtes.

## 4. Où est le volume

Écrans portés (17 fichiers, 8 395 lignes) : listes et filtres 24 %, ce qui est propre à un domaine
23 %, cadre des fiches 18 %, formulaires 12 %, **liens 10 %**, le reste imports, types et tests.

React (197 641 lignes hors tests, traductions et code tiers) :

| | Lignes | Part | Le modèle entités et liens y change |
|---|---|---|---|
| Vues 3D, graphes, analyse | 57 683 | 29 % | rien |
| Conversation | 55 248 | 28 % | rien |
| **Écrans et formulaires d'entités** | **26 584** | **13 %** | **oui** |
| Pièces communes | 23 115 | 12 % | en partie |
| Installation, coffre, réglages, fournisseurs | 20 403 | 10 % | peu |
| Types et appels au serveur | 8 290 | 4 % | oui, déjà remplacés par `po-contract` |
| Exécutions | 6 318 | 3 % | peu |

Classement par chemin de fichier, donc à quelques points près. Il recoupe l'étude 08 : 38 % des
opérations du serveur sont à la portée des descripteurs, 62 % sont des verbes, des calculs, du chat.

## 5. Les choix

| | Ce que cela donne | Ce que cela coûte |
|---|---|---|
| **A. Continuer comme aujourd'hui** | rien à refaire | les 10 trous restent, chaque écran en réécrit |
| **B. Une déclaration, un service, une pièce d'écran** | les 28 liens complets, par les deux bouts, partout pareil | un lot côté PO, une correction côté this-rs |
| **C. Écrans générés par les descripteurs** | moins de code d'écran | on perd les 13 langues, la mise à jour en direct et la pagination |
| **D. Les données dans le magasin de this-rs** | plus rien à écrire pour ranger un lien | recopier la base, réécrire les requêtes : une seconde migration |

**B.** Il range chaque chose à sa place : this-rs sait ce qu'est un lien (deux sens, pages, unicité),
PO dit lesquels il a et ce qui s'ensuit, Obrain les garde.

1. **Déclarer** les 28 liens dans `po-contract` : les deux bouts, leur nom depuis chacun, le droit de
   poser et de retirer. `links_config()` en sort. Un test refuse un lien qui se pose sans se retirer,
   ou que l'un des bouts ne montre pas.
2. **Servir** : un service au-dessus de `GraphStore` (existence, unicité, page d'abord, événement).
   Les 47 opérations actuelles gardent adresse et réponse, et passent par lui. Les 10 retraits
   manquants arrivent là.
3. **Montrer** : une pièce « relations » qui lit la déclaration, sur le plan, la tâche et l'objectif,
   puis sur les fiches déjà portées.
4. **Corriger this-rs** (les quatre défauts), puis lui laisser les routes de liens et retirer les nôtres.

**On s'arrête au point 2** si, une fois plan, tâche et objectif faits, un geste s'est perdu ou si le
code écrit à la main n'a pas baissé. Les 10 retraits, eux, valent d'être faits dans tous les cas.

## 6. Ce qui est fait

**Les 10 retraits.** Chacun des 28 liens a maintenant sa route pour le poser et sa route pour le
retirer. Ils sont déclarés une fois (`LINKS`, `src/graph/links.rs`), et un test refuse une route qui
lie sans y être, ou un lien qui ne se retire pas. Les dix passent par un seul geste du magasin
(`GraphStore::unlink`, un `HandLink` par sorte), essayé pareil sur le mock, Neo4j et Obrain. Le lien
ressource → projet se relit (`GET /api/resources/{id}/projects`). Retirer un lien qui n'existe pas
répond 404 ; les retraits qui existaient gardent leur réponse.

La déclaration reste côté serveur. Le § 5 la voulait dans `po-contract` ; la pièce d'écran, une fois
écrite, n'en lit rien : ce qu'il lui faut (comment dire une ligne, où demander, quoi répondre dans 13
langues) est propre à chaque lien.

**La pièce « relations »** (`front/src/pages/relations.rs`, 133 lignes) : une liste liée, en lier un de
plus, en délier un. Elle sert le plan, la tâche, l'objectif, la note et la décision.

| | Avant | Après |
|---|---|---|
| Lignes de liens dans ces pages, pièce comprise, mêmes gestes | 302 | ≈ 280 |
| Une sorte de lien de plus sur une fiche | ≈ 60 | ≈ 20 |

Le code ne fond donc pas, comme prévu : ce que la pièce apporte, ce sont les gestes. Le plan et la
tâche délient leurs commits, le plan pose et retire ses objectifs, la tâche les siens
(`GET /api/tasks/{id}/objectives`, qui manquait : le lien ne se voyait que de l'objectif).
**On ne va pas plus loin** : une fiche engendrée par la déclaration perdrait ces lignes propres à
chaque lien sans en enlever assez.

**Deux défauts voisins, corrigés avec.** Un composant donné à un second projet restait aussi dans le
premier : la topologie le montrait deux fois. Un protocole donné à un autre skill gardait dans Neo4j
son lien vers l'ancien : ses notes continuaient d'atteindre ce que l'ancien connaît.

**this-rs**, quatre PR ouvertes sur son `main`, pas encore fusionnées ni prises par PO :

| Défaut | |
|---|---|
| Lier depuis l'autre bout ; délier depuis l'autre bout | this-rs#602 |
| Une page qui lit tous les liens | this-rs#602 |
| L'autorisation ne jugeait que le premier bout, et se contournait par une adresse encodée | this-rs#603 |
| GraphQL : `linkInvoiceToOrder` lisait le lien à l'envers, et échouait ou l'enregistrait ainsi | this-rs#604 |

**Le quatrième défaut reste : un bout doit être un UUID.** C'est voulu. L'autorisation de this-rs juge
une ressource par l'identifiant de l'adresse ; accepter un chemin ou une empreinte ferait juger sur un
texte que rien n'a résolu. Côté PO, un fichier et un commit auront un identifiant stable, dérivé du
chemin ou de l'empreinte.

## Ce qui n'est pas mesuré

- Le nombre réel de liens par sorte sur la base de production : `/api/graph/schema` le dirait, aucun
  outil d'agent ne l'expose.
- Le poids de la pièce commune : les 872 lignes sont un plafond, pas un gain.
