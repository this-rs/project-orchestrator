# Portes de qualité de la migration Neo4j → obrain (+ this-rs)

Ce document est le **contrat** des contrôles qui empêchent la migration de régresser
et qui permettent de la contrôler de bout en bout. Pour chaque porte : sa commande,
ce qu'elle prouve, ce qu'elle ne prouve PAS, et son **état réel**. « Non fait » est un
statut honnête : une porte absente n'est pas une porte verte.

Directive qui gouverne le reste (20/11/2026) : **on ne branche rien en production tant
que la migration vers obrain et this-rs n'est pas faite.** Le backend par défaut reste
`default` (Neo4j) ; la garde de bascule (#1248) est du code inactif.

Référence de la cible : `CONSOLIDATION.md` (règles, barre de performance, porte de bascule).

## ⚠ Ce qui rend une porte bloquante

Une étape CI rouge n'empêche une fusion que si le check est **requis** sur la branche
cible. Mesuré le 20/11/2026 par l'API GitHub : `consolidation/obrain-default` n'était
protégée par **rien** (`Branch not protected`, HTTP 404) — les portes ci-dessous
signalaient sans bloquer.

**C'est réglé depuis le 21/11/2026** (API, relu et non recopié) :

- checks requis : `Lint & Format`, `Unit Tests`, `Integration Tests`, `Obrain backend` ;
- `strict: false` — la branche n'a pas à être à jour, mais les checks doivent être verts
  **sur le SHA de tête de la PR** ;
- `enforce_admins: true` — le blocage s'applique aussi à l'orchestrateur, qui est la seule
  identité qui fusionne : sans ce réglage, la protection ne gênerait personne ;
- pull request obligatoire, mais **zéro approbation exigée** (`required_approving_review_count: 0`, pas de code owners) : la PR est le passage obligé, pas une revue ; force-push et suppression de branche interdits.

Effet vérifié le jour même : une PR dont un de ces quatre checks n'a pas conclu passe en
`mergeStateStatus: BLOCKED`, et une PR verte sur son SHA de tête passe `CLEAN`.

Ce que ça **ne** couvre pas, et qu'il faut savoir :
- un job **instable** (le test `kill9` de `Obrain backend`) bloque une PR saine : on
  relance le job, **jamais** on ne lève la protection ;
- `strict: false` veut dire que la combinaison « tête de PR + nouvelle base » n'est pas
  testée par GitHub : c'est à l'orchestrateur de rebaser et de relancer avant de fusionner ;
- un changement qui réécrit `xtask/` ou le cliquet reste couvert par la relecture, pas
  par la protection : une PR peut modifier la porte elle-même et rester verte.

## Vue d'ensemble

| # | Porte | Ce qu'elle prouve | Où elle tourne | État réel (relu le 24/12/2026, G6 à G10 le 29/12) |
|---|---|---|---|---|
| G1 | containment | la branche contient `origin/main` | CI, Lint & Format | **verte** (24/12/2026) : `main` est descendu le 22/12 (#1507, #1509) |
| G2 | cliquet des traits portés | le cliquet est exactement l'ensemble des traits portés **selon le compilateur**, et il ne rétrécit pas | CI : Obrain backend (test du cliquet) + Lint & Format (`migration-gate --strict --base`) | **22 / 22** portés, et plus aucune méthode ne refuse à chaque appel depuis le 23/12 ; `SearchStore` porté (#1251, barre de performance non tenue, G8) |
| G3 | défaut neo4j | détecteur sur la source : le défaut reste Neo4j (définition, fabrique, câblage, déploiement) | CI, Lint & Format (même commande) | **conforme** ; détecteur, pas preuve de comportement (angles morts listés) |
| G4 | conformité des stores | les contrôles par domaine répondent pareil sur Neo4j, le mock et obrain | CI : Integration Tests (Neo4j réel) et Obrain backend | jambe **Neo4j : tourne en CI**. Jambe **obrain** : les modules `obrain_` tournent dans le job Obrain backend. Les 48 contrôles transverses de `all_checks!` tournent aussi sur obrain |
| G5 | refus nommés | une méthode non portée refuse par son nom (`NonPorte`), jamais un résultat vide | build + CI, Obrain backend | le générateur refuse la compilation si un impl manuel oublie une méthode ; la liste des refus écrits à la main (`REFUS_ECRITS_A_LA_MAIN`) est vide depuis le 23/12. Le job exécute avec la feature les tests unitaires dont le nom contient `obrain`, sans exclusion |
| G6 | parité de lecture sur copie | les mêmes requêtes REST rendent les mêmes réponses sur Neo4j et sur sa copie Obrain | CI, `Parité REST` : à chaque PR qui touche la copie ou le banc, et à la demande | **verte** (24/12) : aucune différence sans raison écrite sur les 271 routes de lecture, après 940 écritures. **Jouée sur la vraie base le 28/12** : chaque différence a sa cause (« Sur la vraie base », plus bas) |
| G7 | oracle de copie | comptes par type, empreinte par label, zéro quarantaine après migration | CI, `Parité REST` : `tests/obrain_migrateur.rs` contre un vrai Neo4j, puis la copie d'un monde peuplé par les routes ; tests de `storage::migrator` | **verte sur les bases jetables** : celle des tests, et celle que PO remplit par ses routes (45 000 nœuds, 190 000 liens) ; comptes par type, empreinte par label, zéro quarantaine, dates à la nanoseconde. La source n'est pas gelée pendant la copie : PO doit être seul à y écrire. **Verte sur la vraie base (28/12)** : 6,5 millions de nœuds et 11,3 millions de liens copiés, relus et comparés |
| G8 | performance | barre de `CONSOLIDATION.md` : rien ne croît avec N sur un chemin de requête | **manuel** | **non tenue à la lettre, et plus rapide que Neo4j sur la vraie base** (28/12) : médiane de 1,7 ms contre 14,1. Croissent encore avec la base : l'ouverture (5 à 12 s), la lecture de ce que l'on cherche, en arrière-plan, et les vues qui parcourent tout un projet (0,1 à 0,5 s, 3,4 s pour le graphe d'un workspace) |
| G9 | double-run | un même trafic sur Neo4j et sur sa copie Obrain, divergences classées | CI, `Parité REST` (le trafic du banc) ; à la main pour un vrai jour | **l'outil est écrit et joué en CI** (23/12, `tests/parite/rejouer.py`) ; **joué sur la vraie base le 28/12** : 2 453 lectures remplies de ce qu'elle contient, chaque divergence expliquée. Reste un jour du journal de PO |
| G10 | retour arrière | revenir à Neo4j ne perd aucune écriture | CI, `Parité REST` : la copie reçoit d'autres écritures puis est rendue à un Neo4j vide, et les mêmes routes y donnent les mêmes réponses ; `tests/obrain_migrateur.rs` ; tests de `storage::migrate`, `storage::mod` et `storage::migrator` | **le retour rend toute la base** (23/12, `src/storage/migrator/retour.rs`), relue et comparée avant de servir ; revenir à l'ancien Neo4j sans rien rendre reste refusé. **Exercé sur la vraie base le 28/12** : tout est rendu, relu et comparé en 79 minutes |
| G11 | stabilité des tests | aucun test de la migration ne passe ou n'échoue au hasard | CI, `Stabilité des suites Obrain` : toutes les suites vingt fois de suite, en posant l'étiquette `boucle-obrain` sur une PR | **verte** (24/12) : vingt passages de suite, aucun échec |

## Détail des portes automatisées

### G1 — containment
`cargo xtask containment`. Une PR vers la consolidation est rouge tant que la branche
ne contient pas `origin/main` ; cela se règle par une descente de `main` dans la
consolidation, jamais l'inverse.

### G2 — cliquet des traits portés
« Porté » est la notion **du compilateur** : le générateur `build/refus_obrain.rs` lit
`src/obrain/` avec `syn` et ne génère pas de refus pour un trait implémenté à la main ; il
publie la liste dans `project_orchestrator::obrain::methodes_portees()`. Une recherche de
texte serait en désaccord avec lui (module désactivé par `#[cfg]`, macro, chaîne) : la porte
n'en fait donc aucune.

Deux contrôles complémentaires :
1. Le test `the_migration_ratchet_is_exactly_the_set_of_ported_traits`
   (`tests/obrain_backend.rs`, job Obrain backend) exige que `xtask/migration-portees.txt`
   soit **exactement** l'ensemble des traits portés :
   - un trait listé qui n'est plus porté échoue (`RÉGRESSION`) ;
   - un trait porté absent du cliquet échoue (`NON CONSIGNÉ`) : un nouveau port est protégé
     dès la PR qui l'introduit.
2. `cargo xtask migration-gate --strict --base <rev>` (job Lint & Format) refuse une ligne
   retirée du cliquet depuis la base (`CLIQUET RÉDUIT`). Sans ce second contrôle, retirer un
   port **et** sa ligne dans la même PR passerait le test (les deux ensembles rétrécissent
   ensemble). En CI, la base est la cible de la PR, ou le commit précédent sur un push.

Preuves rejouées (20/11/2026) :

| Scénario | Résultat |
|---|---|
| état réel | test vert ; porte : 20 traits, exit 0 |
| ligne `ProjectStore` retirée du cliquet | test : `NON CONSIGNÉ ["ProjectStore"]` ; porte avec base : `CLIQUET RÉDUIT`, exit 1 |
| `AnalyticsStore` listé sans être porté | test : `RÉGRESSION ["AnalyticsStore"]` |

**Limites connues** : un `impl` dont toutes les méthodes refusent à la main compte comme
porté (le générateur compte les méthodes écrites, voir `REFUS_ECRITS_A_LA_MAIN`) ; `GraphStore`
figure parmi les portés parce que son `impl` manuel est imposé (`capabilities` n'a pas de
défaut), ce qui rend le compte « 20 / 22 » un peu flatteur. La porte exécute le code de la PR. Une PR qui réécrit la porte elle-même
(changer le chemin du cliquet, par exemple) peut la neutraliser. Ce risque se règle par la
relecture des changements de `xtask/` et du cliquet, et par la protection de la branche.

### G3 — défaut neo4j
Même commande que G2 (second contrôle). C'est un **détecteur** sur la source, pas une preuve
de comportement. Refusé quand :
- `DEFAULT_BACKEND` n'est pas défini **exactement une fois** avec la valeur `"default"`
  (une seconde définition sous `#[cfg]`, ou cachée dans une chaîne, est refusée) ;
- le bras `BackendKind::Default` de la fabrique n'appelle plus `Self::default_backend(`
  (contrôle de texte : ce que fait `default_backend` n'est pas vérifié) ;
- `src/lib.rs` ne retombe plus, **dans le code**, sur `DEFAULT_BACKEND` quand rien n'est
  configuré (une copie dans une chaîne ne compte pas) ;
- un fichier de déploiement suivi par git fixe `STORAGE_BACKEND` ou `backend:` à obrain :
  `*.yml`, `*.yaml`, `*.env`, `*.service`, `*.sh`, `*.toml`, `*.json`, `*.tpl`, `*.j2`,
  `Dockerfile*`, `docker-compose*`, leurs variantes `.example`, y compris `.github/workflows/` et une liste
  d'environnement Kubernetes (`- name: STORAGE_BACKEND` / `value: obrain`). Sont exclus :
  `docs/`, `tests/`, `examples/`, `tools/`, `benches/`, `xtask/`, `src/`, `build/`.

Preuves rejouées sur une copie indépendante : bras `Default` recâblé sur obrain, câblage
remplacé avec une copie gardée dans une chaîne, service systemd, `config.yaml.example`,
liste d'environnement k8s : tous refusés, exit 1. L'arbre réel ne produit aucun faux positif.

**Angles morts** (non détectés, mesurés le 20/11/2026) :
- dans `src/lib.rs` : un repli sur obrain placé **avant** le défaut, ou une transformation
  **après** lui (`….replace("default", "obrain")`) ; une copie du câblage dans du code mort ;
- dans la fabrique : un `return Self::obrain_backend(…)` placé au début de `default_backend`
  (le bras appelle toujours `default_backend`, la porte reste verte) ;
- dans le déploiement : une valeur atteinte par indirection (`ARG B=obrain` puis
  `ENV STORAGE_BACKEND=$B`) ; une liste k8s où `value: obrain` précède
  `name: STORAGE_BACKEND` ; une clé `backend:` dont la valeur est sur la ligne suivante ;
  une extension hors de la liste ci-dessus.

Ce que la constante
sélectionne est couvert par le test `default_backend_is_selected_for_the_default_value`,
qui vérifie la correspondance valeur → variant, et non que le variant construit Neo4j.

### G4 — conformité des stores
`tests/store_conformance.rs` exécute les contrôles par domaine (`*_checks!`) sur Neo4j, le
mock et obrain. Les 48 contrôles transverses de `all_checks!` tournent aussi sur
obrain, dans `obrain_transverse` ou dans la suite de leur domaine. `note_checks`, `code_graph_checks`,
`knowledge_checks`, `feature_graph_checks`, `persona_checks` et `analysis_checks` n'ont pas de jambe
mock. Les divergences connues sont listées dans `EXPECTED_DIVERGENCES` ; le test échoue si une
divergence listée est corrigée (« now conforms »), ce qui force à retirer l'entrée.
- Jambe Neo4j : job **Integration Tests**, avec un service Neo4j et `HARNESS_NEO4J_REQUIRED=1`
  (un Neo4j absent est un échec, pas un saut).
- Jambe obrain : job **Obrain backend**. Le filtre CI retient les modules `obrain_`,
  dont `obrain_transverse`, et aucun test `mock_` ni `neo4j_`.
- En local sans Neo4j, la jambe Neo4j passe sans s'exécuter : seule la CI fait foi.

Un contrôle prépare ses données par les méthodes du trait, jamais en posant une propriété. Le 24/12, une suite d'Obrain
posait le vecteur d'une décision sous la forme de Neo4j : elle passait, alors qu'aucune décision écrite par Obrain
n'était trouvée. Des quelque 580 méthodes que PO appelle, une vingtaine n'ont pas de contrôle commun. Ce sont des
passages sur toute la base (oubli, entretien, migrations), qui toucheraient les autres tests d'un Neo4j partagé ;
chaque stockage a les siens.

### G5 — refus nommés : les tests unitaires de `src/obrain/`
Le job Obrain backend exécute les tests de bibliothèque dont le nom contient `obrain`, et
échoue si aucun test n'a tourné. Un test de route ou d'orchestrateur réservé à Obrain porte
donc ce mot dans son nom. Aucun test n'est exclu (le `--skip` d'avant #1375 n'existe plus).

## Portes manuelles ou non faites

### G6 — parité de lecture (LECTURE-NATIVE)
Le workflow `Parité REST` (`.github/workflows/parite-rest.yml`, `tests/parite/`) :

1. peuple un Neo4j jetable par les routes d'écriture de PO (`monde.py`, 940 écritures) : le code de PO
   lui-même, ses plans, ses notes, ses décisions, deux conversations avec un outil, ce que les analyses en tirent ;
2. démarre PO sur Obrain avec cette source : il fait la copie, comme il la ferait à la bascule. Un autre PO démarre
   aussitôt sur la source ;
3. pose toutes les routes GET de `docs/parity/inventory.tsv` à la copie, puis à la source (`lectures.py`) ;
4. compare champ à champ, et classe chaque route (`oracle.py`).

**Une route passe quand ses réponses sont les mêmes et disent quelque chose.** Le reste est rouge :

- une réponse différente, ou les mêmes éléments dans un autre ordre ;
- deux codes HTTP différents, une erreur du serveur même des deux côtés, un code qui change en cinq lectures ;
- un champ qui change d'une lecture à l'autre sur un même serveur : il cacherait un écart ;
- la même réponse vide des deux côtés, ou un refus qui n'est pas celui qui est attendu ;
- une recherche dont la première réponse n'est pas la même, ou n'est pas seule devant ;
- une route de l'inventaire qui n'a pas été lue.

**Une exception s'écrit dans `exceptions.py`, pour une route, avec sa raison**, et toutes paraissent dans le
rapport. Moins d'écarts parce que plus d'exceptions n'est pas un progrès. Ce sont :

- les listes que la requête de Neo4j ne range pas ;
- ce qui suit la première réponse d'une recherche de mots : deux moteurs le rangent autrement ;
- la forme du graphe, que Neo4j lit sur des nœuds tirés au sort : la copie doit en dire au moins autant ;
- les voisins que Neo4j cherche à peu près, une fois la base rendue : Obrain peut en donner d'autres, au moins aussi
  nombreux et aussi proches, rang par rang. La question n'y parle qu'aux vecteurs (`vecteurs_d_essai.py::chiffrer`) :
  PO mêle les deux recherches par le rang que chacune donne, et un voisin manqué y change la note de tous ;
- les forces qui s'usent avec le temps (énergie d'une note, poids d'une synapse) : elles restent proches, à trois
  dix-millièmes ;
- les champs qui disent l'instant, ou la note qu'un moteur donne ;
- les routes que ce monde ne remplit pas, parce qu'aucun agent n'y exécute de plan ;
- celles qui parlent du serveur ou de sa machine, et non de la base.

L'oracle a ses propres tests (`oracle_test.py`) : chacun abîme un relevé, et la route doit devenir rouge.

Le tableau est dans le résumé de l'exécution, avec la durée médiane de chaque route sur les deux bases. Le 24/12, les
260 routes comparées demandent ensemble 73 à 108 s à Neo4j, selon la machine, et 7 à 8 s à sa copie dans Obrain.

Les index de vecteurs de ce Neo4j sont exacts (`index.cypher`). Ceux que PO crée arrondissent les nombres et ne
comparent pas tout : une recherche par le sens n'y donne pas toujours ses plus proches réponses. Obrain compare tout.

**Un champ vide des deux côtés ne prouve rien.** Le 24/12, le skill du banc n'avait aucune note attachée à un fichier :
les deux serveurs ne donnaient aucune ancre, et personne n'a vu qu'Obrain n'en donnait jamais. Le rapport énumère donc,
route par route, les champs que ce monde laisse vides. `monde.py` en remplit le plus possible ; il reste ceux qui
demandent un agent au travail, un vrai modèle ou un serveur branché.

Ce que la porte ne dit pas : le monde est petit (une base de production compte 4 millions de nœuds : G8). Les
vecteurs et le modèle de langage sont factices (`vecteurs_d_essai.py`, `modele_d_essai.py`), déterministes pour que
les deux serveurs lisent la même chose. Et les routes que ce monde ne remplit pas (passages d'un plan, exécutions
d'agents, trajectoires) ne sont comparées que par `tests/store_conformance.rs`, sur les deux adaptateurs.

### G7 — oracle de copie
Copie jetable, comptes par type égaux, empreinte par label égale, zéro nœud en quarantaine,
dates relues à la nanoseconde. C'est la porte que demande #1246. La spécification
`obrain-migration-spec.md` est **hors dépôt** (à la racine du dossier de travail).

Le migrateur réel est dans le dépôt : `src/storage/migrator/` (feature `obrain-backend`), branché
par `StorageBackend::from_config` ; il implémente `Migrator`. Décision sur l'empreinte (§0 point 10
de la spécification) : **elle entre dans la vérification de bascule**, au sein de `Migrator::copy`
(le trait ne change pas). Après l'écriture, la base est relue DEPUIS LE DISQUE (chaque slot de nœud
et de lien, indépendamment des compteurs du moteur) et comparée, par label et par type, à ce que
le côté source a calculé sur les valeurs converties : nombre d'entités, nombre de propriétés, somme
(commutative) des hachages `(clé, valeur)` par entité, extrémités d'un lien comprises. Un écart
fait échouer la copie avec le label nommé, donc PO reste sur la source. Coût : un parcours de plus
de la cible. Limite : l'empreinte prouve que le moteur a stocké ce qu'on lui a donné, pas que la
conversion Bolt → obrain est fidèle à ce que Neo4j dit de la valeur (c'est l'oracle `verif` du
spike, `valueType()`/`toString()` côté serveur, manuel, qui a trouvé le défaut des entiers
négatifs de neo4rs ; ce défaut est corrigé par `vendor/neo4rs`, et vérifié par la jambe
`counts_equal_switch_once…` : -1 et -16 relus négatifs dans la cible). Mono-label : un nœud à
plusieurs labels refuse la copie, par son nom.

**Ce que l'empreinte ne prouve pas.** Elle est calculée sur les valeurs DÉJÀ converties : elle ne
démontre pas une copie « strictement identique » à la source. Trois points précis :

1. **Zéro quarantaine, imposé dans la copie.** La relecture utilise le moteur brut et ne voit rien
   des index de PO ; le démarrage normal ne fait que journaliser un rapport d'ouverture non vide.
   `Migrator::copy` ouvre donc la copie comme PO l'ouvre (`ObrainGraphStore::open`) avant la fin
   et la refuse, par les nœuds nommés, si le rapport n'est pas `RapportOuverture::default()`
   (test `a_copy_that_po_opens_in_quarantine_is_refused_though_counts_and_fingerprint_agree`).
   Le marqueur de base PO (`po-obrain-base`) doit exister pour cette ouverture ; il est retiré en
   cas de refus, et le marqueur de fin `.po-migration-done` n'est écrit qu'après.
2. **Datetimes : la nanoseconde et le décalage sont gardés (23/12/2026).** Une date devient dans la copie le
   texte que Neo4j en donne (`toString`, `conv::instant`) : les réponses qui montrent ce texte sont les mêmes
   sur les deux bases, et les lecteurs de PO le relisent à pleine précision (`obrain::date_valeur`). Rien n'est tronqué : il n'y a plus de perte à compter, ni de
   décision à prendre. **Le type n'est pas dans la base** : une date et le texte qui la dit y sont une même
   valeur, pour l'empreinte aussi. C'est voulu : PO écrit ainsi ses propres dates sur Obrain, et les ordonne par
   leur instant, pas par leur texte (`tests/obrain_dates.rs`). Une copie faite avant cette règle a pu couper ses
   dates : son marqueur (`MARKER_VERSION` 1) est refusé par son nom, et la copie est à refaire.
   Les types de date du moteur gardent moins : `ZonedDatetime` compte des microsecondes,
   `Timestamp` n'a pas de décalage. C'était déjà la règle du seul `issued_at` d'un tombstone, que sa signature
   couvre à la nanoseconde ; elle vaut pour toutes les dates. Un nom de fuseau et une date sans fuseau
   refusent toujours la copie, par leur nom. Preuves sans Neo4j : `conv.rs`, `conv/oracle.rs`,
   `conv/tombstone_exact.rs` ; sur le vrai chemin : `tests/obrain_migrateur_tombstone.rs`, et le banc de
   parité (G6), qui compare les dates de toutes les routes.
3. **Source non gelée.** La source est lue en direct, en plusieurs phases (identifiants, structure,
   propriétés) par plages parallèles. Le verrou `LOCK_SUFFIX` est un fichier local à la machine et
   `ReadOnlyGate` est interne au processus : ni l'un ni l'autre n'arrête un écrivain externe (autre
   instance PO, client Neo4j direct). **Détecté** : un nœud supprimé entre la lecture des
   identifiants et celle des propriétés (nommé) ; un nœud ou un lien dont le compte par type a
   changé entre le début et la fin de la copie (comptes relus après la copie, copie nettoyée,
   type nommé : `a_source_whose_counts_moved_during_the_copy_is_refused_and_cleaned`).
   **Non détecté** : une mise à jour de propriétés qui ne change aucun compte ; un ajout compensé
   par une suppression du même type ; un second hôte PO sur le même Neo4j. La production exige un
   **gel opérationnel des écrivains externes** pendant la copie. « Zéro perte démontrée » n'est
   PAS affirmé. Sont démontrés par des tests sans Neo4j (en CI) : le refus d'une source dont les
   comptes ont bougé et le refus d'une copie que PO ouvre en quarantaine. Le refus d'un nœud
   supprimé pendant la copie n'est testé qu'avec un Neo4j jetable
   (`a_node_deleted_during_the_copy_fails_it_by_name`, job `Parité REST`).

**La copie prend sa place d'un coup (23/12/2026).** Elle se fait à côté de `storage.obrain_path`, dans
`.<nom>.po-copy`. Une fois entière, relue, complétée et marquée, elle prend le nom de la base par un seul
renommage. Avant cela, rien n'est à l'endroit où PO cherche sa base.

- **Une copie qui échoue** est effacée par le démarrage qui l'a faite, et PO reste sur Neo4j.
- **Un PO tué pendant la copie** laisse ce répertoire. Aucun démarrage ne le sert ni ne l'efface : chacun le nomme
  et dit de l'effacer, PO reste sur Neo4j, et un démarrage direct sur Obrain est refusé, même s'il a le droit de
  créer une base. `tests/obrain_publication.rs` tue un vrai processus à trois moments de la copie.
- **Ce qui serait arrivé entre-temps** à la place de la base est gardé : le renommage ne remplace qu'un répertoire
  absent ou vide. Une base à la racine d'un volume monté ne peut pas être remplacée ainsi : c'est dit avant de
  copier, et il faut nommer un répertoire dans ce volume.

Rejouer : le workflow `Parité REST`, ou l'en-tête de `tests/obrain_migrateur.rs` (Neo4j jetable sur 27688,
jamais 7687).

### G8 — performance
Barre de `CONSOLIDATION.md`. Mesurée le 20/11 à 100 k et 1 M documents sur SearchStore, avec
l'exemple `examples/obrain_mesures_recherche.rs` (alors sur la branche de #1251 ; **présent
dans la consolidation** depuis la fusion de #1251, relu le 24/11/2026) : ouverture 0,6 s → 7 s, filtre par projet 0,4 ms → 8,9 ms, suppression par id
5 ms → 21 ms. Barre non tenue. Une PR qui touche un chemin chaud doit livrer ses mesures à
1 M et 5 M avant et après.

**La base entière (23/12/2026).** `examples/obrain_echelle.rs` écrit, par les méthodes du contrat, une base aux
comptes relevés en production le 11/11 (`docs/cartographie/20-reference-migration.md`), puis mesure dans un
processus neuf son ouverture, sa mémoire et seize lectures.

À un dixième de ces comptes (un serveur optimisé, 2 cœurs), avant et après que les événements des conversations
restent dans la base :

| | Avant | Après |
|---|---|---|
| ouvrir | 6,7 s | 0,5 s |
| mémoire une fois ouverte | 667 Mo | 67 Mo |
| les 200 derniers événements d'une conversation | 0,5 ms | 1,5 ms |
| écrire un événement | 0,2 ms | 0,4 ms |

Les autres lectures ne bougent pas : toutes répondent en moins de 5 ms. La plus lente est la recherche d'un mot
dans le code d'un projet (4 ms).

**À la taille de la production (25/12/2026)** : 3,9 millions de nœuds, 5,6 millions de liens, sur la même machine
(2 cœurs, 8 Go). Le banc écrit maintenant aussi les liens des notes, leurs synapses, les déclenchements, et les messages
que l'on cherche (cent par conversation : Meilisearch les tenait, ils n'ont pas été comptés). Avant et après que
l'ouverture lise moins, trois passages chacun :

| | Avant | Après |
|---|---|---|
| ouvrir | 14 à 20 s | 4 à 5 s |
| mémoire une fois ouverte | 1 Go | 0,7 Go |
| ensuite, en arrière-plan : les noms du code | 6 à 17 s | 3 s |
| … le code que l'on cherche, puis les messages | dans l'ouverture | 1,4 s, puis 5 s |

- **Ce que l'on cherche est lu au premier besoin**, un genre à la fois (`src/obrain/search/lecture.rs`). PO le demande dès
  qu'il a démarré ; qui en a besoin avant attend ce genre-là, et le reste de PO n'attend pas.
- **D'un lien de note, l'index ne garde que où il mène** : le reste est lu quand on le demande. Pareil pour un fichier, dont
  l'ouverture lisait aussi le vecteur.
- **Une conversation que rien ne lie** n'est plus parcourue.
- **À la fermeture, PO oublie les index de texte du moteur** : il les rechargeait à l'ouverture suivante, et PO les jetait.

Lire plusieurs nœuds à la fois a été essayé : rien de gagné avec deux ou quatre fils, le moteur les fait s'attendre.

| | |
|---|---|
| écrire toute la base | 12 min |
| sur le disque | 13 Go |
| une tâche, un projet, une page de tâches, de notes ou de conversations | moins de 0,1 ms |
| les 200 derniers événements d'une conversation | 1,3 ms |
| qui appelle une fonction, qui dépend d'un fichier | moins de 0,3 ms |
| les notes proches d'un vecteur, dans un projet / partout | 0,4 ms / 21 ms |
| le code qui dit un mot, dans un projet | 2 à 3 ms |
| écrire un événement, changer l'état d'une tâche | 0,2 ms, 0,1 ms |

Ce qui croît encore avec la base :

- **l'ouverture** : les notes (1,1 à 1,8 s) ; toutes les arêtes, que le moteur relit pour savoir laquelle mène en dernier à
  chaque nœud (1,1 s) ; les fichiers (0,4 à 0,8 s) ; les liens des notes (0,3 s) ; les tâches et les conversations (0,2 s
  chacune). Le journal dit la durée de chaque part à chaque ouverture (« the obrain base is open ») ;
- **ce que l'on cherche, et les noms du code** : une fois par démarrage, en arrière-plan ;
- **les notes proches d'un vecteur, partout** : chaque vecteur est comparé.

### G9 — double-run

**Rejouer un vrai trafic sur les deux bases (23/12/2026).** G6 pose les questions du banc ; un vrai jour en pose
d'autres. Un PO garde les siennes dans son journal, avec `RUST_LOG=info,tower_http=debug`. Le banc les pose de nouveau,
chacune une fois, à un PO sur la source et à un PO sur sa copie :

```
python3 tests/parite/parite_rest.py rejouer <url de la source> <url de la copie> <journal> [<rapport.md>]
```

Chaque réponse est comparée comme celles de G6 (`oracle.py`), avec les mêmes exceptions écrites. Un vrai trafic a aussi
des réponses vides, des refus et des recherches sans premier : ils passent quand ils sont les mêmes des deux côtés. Une
recherche par le sens y est posée en mots : là où Neo4j a manqué un voisin, seules la première note et le nombre de
réponses se jugent encore. La commande finit en échec s'il reste une divergence.

**Ce qui le prouve.** Le job `Parité REST` rejoue les lectures du banc sur les deux bases, par les commandes de la
répétition (plus bas).

**Ce qui reste** : un vrai jour. La répétition du 28/12 (plus bas) a rejoué les lectures du banc, remplies de ce que
contient la vraie base, pas le journal de PO. Ce journal nomme des personnes, des projets et ce qu'elles cherchent : il
ne va pas dans le dépôt.

**La conception du 24/11 (`859da3d6`) est remplacée.** Son premier niveau comparait des requêtes Cypher traduites pour
Obrain : l'adaptateur n'en envoie aucune. Le deuxième posait chaque lecture à l'autre moteur, en direct. Or aucune
écriture n'est doublée : la copie n'a pas ce qui s'est écrit depuis, et toute lecture récente aurait divergé. Deux bases
figées au même instant n'ont pas ce défaut. Le troisième niveau était G10.

Ce que cette porte ne prouve pas : les écritures. G4 (conformité des stores) et G7 (oracle de copie) les couvrent.

### G10 — retour arrière

**Revenir, c'est tout rendre (23/12/2026).** Une base Obrain où PO a écrit est rendue entière à un Neo4j et à un
Meilisearch **vides**, puis PO sert ce Neo4j. Rien n'est à rejouer, et aucun domaine n'est refusé.

```
STORAGE_BACKEND=default
STORAGE_MIGRATION_FROM=obrain
STORAGE_OBRAIN_PATH=<la base>
NEO4J_URI=<un Neo4j vide>  MEILISEARCH_URL=<un Meilisearch vide>
```

Au démarrage, PO (`src/storage/migrator/retour.rs`) :
1. ouvre la base comme il l'ouvre pour servir : une écriture qu'un arrêt a coupée est finie ou retirée, et
   personne d'autre n'écrit ;
2. écrit chaque nœud et chaque lien comme l'adaptateur Neo4j les aurait écrits : les dates redeviennent des
   dates (`dates.rs` : celles de l'adaptateur, et celles qu'avait la base copiée), les vecteurs reprennent leur
   nom, et les liens qu'Obrain ne garde que comme un nom sont tirés (`retour/forme.rs`) ;
3. relit tout Neo4j et compare, étiquette par étiquette et lien par lien, avec les empreintes de la copie aller ;
4. rend à Meilisearch les documents de la recherche et ce qui s'est dit dans les conversations ;
5. marque la base (`.po-returned`), avec le Neo4j qui l'a reçue, puis sert ce Neo4j. La base n'est plus servie : les
   écritures sont dans Neo4j. Un démarrage de plus ne rend rien, et un autre Neo4j, ou un Meilisearch qui n'a rien
   reçu, est refusé.

Un échec ou un arrêt, où qu'il tombe, empêche PO de démarrer et ne change rien à la base : PO la sert encore avec
`STORAGE_BACKEND=obrain`, ou la rend de nouveau une fois le Neo4j vidé. L'ancien Neo4j, celui d'avant la bascule,
n'est jamais touché. Le désigner est refusé (il n'est pas vide), et y revenir sans rien rendre aussi, comme avant.

**Ce qui le prouve.** Le job `Parité REST` : après la comparaison de G6, la copie reçoit un second monde (938
écritures) puis revient dans le même Neo4j, vidé. Les mêmes routes, lues avant sur Obrain et après sur Neo4j,
rendent les mêmes réponses pour les deux mondes. Chaque étiquette, chaque propriété et chaque lien de la source revient
au moins autant de fois, et ce qui s'y ajoute a la forme de ce qu'écrit l'adaptateur. `tests/obrain_migrateur.rs`
(`what_was_written_since_the_switch_goes_back_to_an_empty_neo4j`) : refus d'un Neo4j qui n'est pas vide, puis
retour d'un projet venu de Neo4j et de ce qui lui a été ajouté depuis ; un texte qui a la forme d'une date revient
en texte, à côté de vraies dates. Au même endroit, un retour coupé après un lot de nœuds, après un lot de liens,
après la relecture ou après les documents : la base est intacte, rien n'est servi, et le retour se refait en entier.
`storage::migrate` et `storage::mod` : le retour se fait une fois, un échec laisse la base telle quelle, un marqueur
illisible est un refus.

**Sur la base entière (28/12/2026)** : 79 minutes et 17 Go de mémoire au plus, sur une copie de la vraie base
(« Sur la vraie base », plus bas).

**La conception du 24/11 (`9bbbbbb1`) est remplacée.** Elle prévoyait un journal des écritures par domaine, leur
rejeu, et le refus des domaines sans inverse prouvé. Elle écartait la recopie entière parce qu'il aurait fallu un
second chemin de migration avant de pouvoir livrer quoi que ce soit. Ce chemin existe maintenant, il ne demande
aucun journal, et un écrivain inconnu ne lui échappe pas : tout ce que la base tient est rendu, qui que ce soit
qui l'ait écrit. Il n'y a plus de cas où le retour est une simple variable : PO écrit dès son premier démarrage.

### Sur la vraie base (28/12/2026)

La commande de la section suivante a été jouée deux fois sur une copie de la base de production, sur le Mac où elle est ;
la première s'est arrêtée après l'ouverture, trop longue, la seconde est allée au bout : 6,5 millions de nœuds, 11,3 millions de liens, 22 Go dans Neo4j et 6 Go dans Meilisearch. PO est reparti dès
que ses données ont été copiées. Aucun journal d'un jour n'avait été gardé : les 271 lectures du banc ont été remplies de
ce que la base contient, pour douze projets, soit 2 453 lectures.

| | Première fois | Seconde fois |
|---|---|---|
| copier, relire, comparer | 1 540 s, 44 Go de mémoire au plus | 1 345 s, 24,5 Go |
| sur le disque | | 26 Go |
| ouvrir | 541 s | 7 à 12 s, une minute si rien n'est en cache |
| toutes les lectures, l'une après l'autre | | 229 s, contre 1 106 s sur Neo4j |
| … la médiane | | 1,7 ms, contre 14,1 ms |
| tout rendre à un Neo4j vide, relire, comparer | | 4 741 s, 17,4 Go |

Entre les deux, le moteur a été corrigé : sous macOS, il rouvrait chaque fichier de colonne à chaque nœud lu pour savoir où
étaient ses trous, ce qui prenait neuf minutes à chaque ouverture.

**Avec #1666 (29/12), le Mac au calme**, vingt genres de lectures tirés au hasard pendant 15 s :

| | |
|---|---|
| ouvrir | 5,3 s ; ce que l'on cherche est lu 12 s plus tard, en arrière-plan |
| mémoire que PO tient | 0,8 Go une fois ouvert, 1,4 Go après les lectures |
| 1, 8, puis 32 lecteurs à la fois | 108, 371, 482 lectures par seconde |
| s'arrêter | 0,4 s |

Le système montre aussi jusqu'à 16 Go de cache des fichiers de la base : il les reprend quand il en a besoin. Le PO en
service tient 3,2 Go après seize jours, et à côté Neo4j 4,3 Go et Meilisearch 2,6 Go, que la bascule rend.

**En écriture (29/12).** La répétition ne montre qu'un PO qui lit. Un PO qui sert vraiment, sur un clone de cette base :
entretien du démarrage, quatre écrivains et huit lecteurs sans pause pendant douze minutes, un dépôt de 1 600 fichiers lu en
entier, puis un arrêt, et un `kill -9` en pleine écriture. Il était enfermé : ni réseau, ni agent, ni écriture ailleurs.

| | Avant les corrections ci-dessous | Après |
|---|---|---|
| écritures par minute, chacune durable avant sa réponse | 840 | 2 160 |
| une lecture : 99 sur 100, la pire | 0,2 s, 33 s | 0,03 s, 1,6 s |
| une écriture : 99 sur 100, la pire | 2,7 s, 45 s | 0,6 s, 2,0 s |
| pendant la lecture du dépôt, la pire lecture, la pire écriture | 37 s, 36 s | 1,8 s, 1,9 s |
| lire le dépôt | 184 s | 52 s |
| mémoire tenue à la fin | 2,1 Go | 2,2 Go |
| écritures acquittées puis relues après l'arrêt et le `kill -9` | 9 044, aucune perdue | 13 951, aucune perdue |

Le Mac travaillait à autre chose pendant la première mesure, et moins pendant la seconde : une part de la différence vient de
là. Les pires attentes, elles, avaient chacune leur cause :

- la passe qui oublie des synapses jugeait et récrivait tout sous un seul verrou : elle procède par petits lots ;
- le verrou des écrivains revenait à celui qui venait de le lâcher : ils sont servis dans l'ordre où ils ont demandé ;
- une section du graphe du code pouvait durer 2,4 s : elle dure ce que les autres peuvent attendre, un dixième de seconde ;
- les vecteurs des fonctions s'écrivaient un par un, une centaine de fils à la fois : un fichier et ses fonctions font une
  écriture, quatre fichiers à la fois ;
- le premier qui cherchait un symbole par son nom lisait ceux de toute la base en tenant les index.

Dans la première minute, ce qui est cherché pour la première fois attend encore que l'index soit lu : 4 à 9 s. PO dit dans son
journal tout verrou tenu plus d'une demi-seconde, et par quoi.

**Les 130 divergences sur 2 453, par cause.** Aucune n'est une donnée perdue :

- les notes et les décisions proches d'une autre : Neo4j compresse ses vecteurs et surestime la ressemblance d'environ
  0,035 ; Obrain compare les vrais vecteurs, et rend les vrais plus proches ;
- la recherche de code : Meilisearch gardait 24 000 fichiers que le graphe n'a plus (89 000 contre 65 000) ;
- la recherche par mots : les deux moteurs ne classent pas pareil (« Pertinence », plus bas) ;
- des listes sans ordre dit, que Neo4j rend comme elles viennent ;
- le catalogue des relations, dont Neo4j estime les volumes ;
- un fichier ou une décision que deux projets partagent : Neo4j en prend un, n'importe lequel ;
- deux défauts d'Obrain, corrigés dans #1666 : la forme du graphe taisait ce qui mène à une étiquette rare, et le détail
  d'un processus montrait une étape vide quand une ancienne base la relie à un fichier.

**Les lectures qui parcourent un projet**, lentes à la répétition, après #1666 (projet de PO, base ouverte, deuxième
demande) :

| | Répétition | Après | Neo4j |
|---|---|---|---|
| la santé du code | 5,5 s | 0,5 s | 6,4 s |
| les traits d'un type | 5,9 s | 0,1 s | 0,6 à 1 s |
| le tableau de santé | 2,8 s | 0,3 s | 0,9 s |
| la feuille de route proposée | 2,8 s | 0,3 s | 0,8 s |
| l'aide dont les tâches ont besoin | 3,3 s | 0,3 s | 0,8 s |
| le bilan de ce qui est su | 2,8 s | 0,3 s | 7,2 s |
| le graphe d'un workspace (58 Mo) | 4,5 s | 2 à 3,4 s | 30 s |

**Pertinence.** 297 notes, 200 décisions et 24 fichiers tirés au hasard ; on cherche chacun par ce dont on s'en souvient, avec
la même question des deux côtés. La bonne réponse vient en premier, puis dans les dix premières :

| | Meilisearch | Obrain, moteur du 28/12 | Obrain après #1666 |
|---|---|---|---|
| une note, par le début d'une phrase | 75 %, 80 % | 83 %, 98 % | 92 %, 99 % |
| une note, pendant qu'on l'écrit | 75 %, 80 % | 77 %, 96 % | 87 %, 97 % |
| une note, par trois mots pris n'importe où | 50 %, 70 % | 59 %, 85 % | 57 %, 85 % |
| une note, par trois mots dont un mal écrit | 50 %, 69 % | 60 %, 84 % | 56 %, 84 % |
| une décision, par le début d'une phrase | 99 %, 100 % | 100 %, 100 % | 100 %, 100 % |
| une décision, par trois mots | 95 %, 100 % | 98 %, 100 % | 98 %, 100 % |
| un fichier, par le début d'un commentaire | 96 %, 96 % | 88 %, 100 % | 92 %, 100 % |
| un fichier, pendant qu'on l'écrit | 96 %, 96 % | 75 %, 100 % | 79 %, 100 % |

Une recherche de notes prend 4 ms à la médiane, contre 18 sur Meilisearch ; de code, 5 ms contre 6, mais une sur vingt
dépasse 50 ms, contre 17.

Environ une note sur cinq ne sort de l'index de Meilisearch par aucune question : elle semble y manquer. Vingt-quatre fichiers sont peu : un
seul vaut quatre points. Le banc est hors du dépôt : ses questions sont des morceaux de vraies notes.

### La répétition de la bascule (G7 à G10, sur la vraie base)

Tout ce que la CI prouve sur une petite base se joue sur une copie de la vraie, en une commande, sur la machine où sont
ses conteneurs :

```
scripts/repeter-la-bascule.sh <orchestrator> <dossier> [<journal>]
```

PO est arrêté avant ; la commande refuse s'il est encore relié à son Neo4j. Puis :

1. elle arrête les conteneurs de Neo4j et de Meilisearch, copie leurs données et les relance. **PO peut repartir dès
   qu'elle le dit** : elle ne touche plus qu'aux copies ;
2. elle copie cette base dans Obrain, relit et compare, puis redémarre PO dessus ;
3. avec le journal d'un jour de PO, gardé avec `RUST_LOG=info,tower_http=debug`, elle en pose les lectures aux deux
   bases et classe chaque divergence. Sans journal, elle passe ;
4. elle rend tout à un Neo4j et à un Meilisearch vides, relit, compare, et rejoue le journal encore ;
5. elle enlève ses conteneurs. `<dossier>/repetition.md` garde les durées, la mémoire et le disque. Elle finit en échec
   si quelque chose diffère.

Il faut de la place pour les copies et trois fois la base de Neo4j, et 4 Go de mémoire libre à Docker. S'il en manque,
elle le dit avant de rien arrêter.

**Sur un Mac où PO est lancé par launchd.** Il n'a rien à compiler : l'étiquette `po-obrain-mac`, posée sur la PR de la
migration, fait compiler PO avec Obrain pour Apple Silicon.

```
gh run download <exécution> -R this-rs/project-orchestrator -n po-obrain-mac && tar xzf po-obrain-mac.tar.gz
launchctl bootout gui/$UID/land.ffs.orchestrator
scripts/repeter-la-bascule.sh ./orchestrator ~/po-repetition
launchctl bootstrap gui/$UID ~/Library/LaunchAgents/land.ffs.orchestrator.plist   # dès qu'elle le dit
```

Pour avoir un jour de lectures, la veille :

```
launchctl setenv RUST_LOG info,tower_http=debug && launchctl kickstart -k gui/$UID/land.ffs.orchestrator
```

Le journal est alors `/tmp/orchestrator.log`, le troisième argument de la commande. PO le raccourcit quand il repart : elle
le copie avant.

**Rien ne part deux fois.** Les PO de la répétition démarrent avec `serve --read-only` : ils refusent toute écriture, et ne
lancent ni plan programmé, ni tour d'agent interrompu, ni déclencheur, ni serveur MCP, ni entretien. Sans cela, un second
PO sur les mêmes données referait ce que le premier a commencé. Une adresse sur le port de ce qui sert est refusée.

La CI joue cette commande à chaque PR qui touche la copie ou le banc, sur la petite base et sous Linux. L'étiquette `mac`
en joue les étapes sur Apple Silicon, avec les suites d'Obrain, et avec le Python et les outils qu'un Mac a d'origine
(`.github/workflows/repetition-mac.yml`).

### G11 — stabilité des tests
`kill9_during_creations…` échouait au hasard, de trois façons :
- le garde-fou de timing (« no kill landed inside a creation over 12 rounds ») et un `unwrap()` sur une ligne
  de journal tronquée par le SIGKILL : **#1257** (`987480e2`) arme le kill dans une création par construction
  (`suspendu`, tour 0) et écarte la ligne tronquée avant de la lire ;
- « id/name/slug/created_at illisibles », une fois sur quelques centaines (run 51356528192, 23/12) : ce n'était
  pas le test. Un arrêt entre la prise d'une page de textes et son écriture rendait la base incapable d'en
  garder un seul ensuite, et PO acquittait quand même. Refait à la main, puis corrigé le 23/12 :
  `src/obrain/refus_muets.rs`, `a_stop_before_a_new_page_of_texts_loses_nothing_that_comes_after`.

`obrain::chat::tests::c5_empreinte_publie_le_updated_at_ecrit` attendait 5 ms que l'horloge avance : il part
maintenant d'une date passée.

**La mesure.** `scripts/boucle-obrain.sh` joue toutes les suites d'Obrain plusieurs fois de suite (celles de `tests/`, la
part d'Obrain de `tests/store_conformance.rs`, les tests de la bibliothèque), et dit quel test a échoué et combien de
fois. Le workflow `Stabilité des suites Obrain` en fait vingt passages. Il prend des heures : il part quand on pose
l'étiquette `boucle-obrain` sur une PR.
Le 24/12/2026 : vingt passages de suite, quatre minutes chacun, aucun échec (run 51476798826).

Le job Obrain backend exécute `obrain::auth::tests::la_consommation_prend_l_heure_sous_le_verrou`
avec une horloge déterministe. Le test vérifie la prise du verrou au moment de lire l'heure ainsi que
le résultat de la rotation de part et d'autre de l'expiration. Le test de visibilité avant durabilité
de `obrain::commit` se synchronise par un crochet de test.

## Règles de contrôle

- Toute PR de la migration consigne ses portes dans un commentaire : critères, rouge-sans /
  vert-avec rejoué, relecture indépendante, contrat et doc, à jour de la base, CI verte.
- Le cliquet G2 ne rétrécit pas ; un retrait voulu est une décision écrite ici, et la porte
  le refusera quand même tant que la base contient la ligne.
- La bascule en production n'est pas une porte de plus : elle exige G4, G6, G7, G8, G9, G10 et G11
  vertes, et la levée de la directive du 20/11.
