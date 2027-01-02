# Recette : oracle d'admission d'un tour (T4, fff1a925), tranche séparée

Statut : **spécification, non compilée, non exécutée.** Aucune route, aucune admission réelle, aucun pin, aucun changement Obrain amont. Base : `602f66adf`.

## 1. Ce qui est déjà prouvé (ne pas dupliquer)
| Propriété | Preuve existante | Où |
|---|---|---|
| Un commit acquitté survit à `kill -9` | `tests/obrain_backend.rs` (cas « 32 MiB + 1 » qui survit au kill) | `tests/obrain_backend.rs` |
| Un fsync en échec refuse tout ensuite, avec message « INDÉTERMINÉ » | `a_failed_fsync_makes_the_store_refuse_everything_and_says_why` | `tests/obrain_backend.rs:922` |
| Une lecture ne voit pas une écriture non encore durable | `les_lectures_ne_voient_pas_une_ecriture_pas_encore_durable` | `src/obrain/commit.rs:2135` |
| Écriture sous verrou, fsync par écriture (mode `Wal`, défaut) | `ecrire` → `rendre_durable` → `flush_wal` | `src/obrain/mod.rs:1274`, `:885-919` |
| Oracle moteur : offset durable couvre la frame du commit | `wal_octets_durables`, `durabilite_commit_kill9.rs` (côté moteur) | `crates/obrain-engine/src/database/mod.rs` au pin |

## 2. Lacune réelle au niveau admission
Rien ne prouve, côté PO, que l'effet d'un tour (le dispatch) :
1. ne part **qu'après** l'acquittement durable de la réservation ;
2. n'est jamais appelé quand `ecrire` échoue (fsync en échec) ;
3. n'est jamais rejoué quand une réservation est `Pending` sans terminal après réouverture (→ `Unknown`).

## 3. Contrat à tester
- Tuple fermé validé avant écriture : (identité, session, clé) non vides.
- Création sous **un seul** `ecrire` : lecture de la réservation puis création dans la même closure (verrou `ecrivain`).
- `Pending` écrit et rendu durable **avant** l'effet ; ligne terminale (`Done`/`Ambiguous`) ensuite, durable.
- Mêmes clé et contenu : un seul effet, même tour rendu.
- Clé identique, contenu différent : `Conflict`, zéro effet.
- Effet incertain ou fsync en échec : `Unknown`, zéro nouvel effet, même après réouverture.

## 4. Témoins à écrire (ordre de priorité)
1. `une_reservation_concurrente_n_a_qu_un_effet` : 16 appels concurrents, même tuple/contenu → 1 effet, 1 tour, 15 rendus identiques.
2. `un_fsync_en_echec_n_appelle_aucun_effet` : `Durabilite::EchoueAPourTest` → `Err`, compteur d'effet = 0.
3. `pending_sans_terminal_apres_reouverture_est_unknown` : écriture `Pending` seule, réouverture, resoumission → `Unknown`, 0 effet.
4. `meme_tuple_autre_contenu_est_un_conflit` : 0 effet.
5. `tuple_partiel_n_est_pas_un_doublon` : même identité, autre session → admis (pas de faux conflit, cf. contrainte tuple au pin `345d5ea7`).
6. `la_reservation_est_sur_disque_avant_l_effet` : dans la closure de l'effet, relire le WAL/état durable et vérifier la présence de `Pending`.

## 5. Problème de placement (à trancher avant écriture)
- `ecrire` est une méthode **privée** du module `obrain` (`src/obrain/mod.rs:1274`). Un test d'intégration sous `tests/` ne peut pas l'appeler.
- Option retenue pour la recette : un module enfant `src/obrain/admission_oracle.rs` sous `#[cfg(test)]`, qui appelle `ecrire` directement. Il ne crée aucune route et aucune API publique.
- Le helper `temporary(...)` de `tests/obrain_backend.rs` n'est pas accessible depuis ce module : il faut dupliquer `ObrainGraphStore::open_temporary_avec(Durabilite::…)` (`src/obrain/mesure.rs:111`, `pub`, test-only).

## 6. Commandes (à lancer plus tard, pas maintenant)
- Charge locale mesurée : 58 / 75 / 85 sur 16 cœurs au relevé. Pas de build maintenant.
- Quand un créneau est libre : `cargo test --features obrain-backend --lib obrain::admission_oracle` (à valider avant : le feature `obrain-backend` tire les deps git au pin `345d5ea7`).

## 7. Limites
- Le dispatch n'existe pas encore comme fonction : la recette décrit l'effet comme une closure fournie par l'appelant, donc elle teste la porte, pas une route.
- Le contrat de durabilité au retour est établi en code à `602f66adf` et au pin `345d5ea7`. Aucun test de cette branche ne l'exécute encore au niveau admission.
- Pas de preuve de rollback local : une closure qui échoue après mutation partielle n'est pas annulée (`obrain` n'a pas de rollback direct, commentaire `src/obrain/mod.rs` sur `ecrire`). La porte doit donc valider **avant** d'écrire.
- Les champs non indexés/non WAL (`poser` vs WAL) : une propriété posée hors WAL n'est durable qu'au flush complet. La réservation doit être portée par des champs WAL uniquement, à vérifier.

## 8. Suite
- Écrire `src/obrain/admission_oracle.rs` (cfg test) avec les six témoins ci-dessus, sans route ni pin.
- Lancer le test ciblé sur créneau libre, puis ouvrir une PR brouillon vers `consolidation/obrain-default`.
