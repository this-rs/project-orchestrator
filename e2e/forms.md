# Banc navigateur des formulaires PO

Le lanceur démarre le binaire PO compilé avec Obrain dans un répertoire temporaire, ouvre les deux applications dans Chromium et utilise le contrat HTTP authentifié comme seconde lecture. Chaque mode utilise une base neuve. Deux réouvertures de cette même base se font avec la création interdite. Le lanceur redémarre le navigateur et renouvelle la connexion à chaque phase.

## Portée

Les numéros renvoient à la liste historique de 95 opérations. Une ligne décrit un scénario préparé. Seul un rapport complet issu de l'exécution correspondante permet de conclure.

| Numéros | Parcours | Contrôle indépendant |
|---|---|---|
| 24, 25 | Modifier une décision et la relier à un vrai fichier indexé | Option effacée, lien AFFECTS et chemin du fichier préservés |
| 26 | Annuler puis confirmer la suppression d'un document synthétique | Le contenu d'origine est relu octet par octet. Après suppression, la fiche et le contenu retournent 404 |
| 34 | Envoyer deux évaluations synthétiques sur des tâches de test | Rejet d'un score hors limites, cible d'exécution effective, lecture du journal et des statistiques. Le journal en mémoire se vide au redémarrage |
| 40, 41, 42 | Créer, modifier et remplacer une note | Contenu, importance, suppression des étiquettes, références réciproques de remplacement |
| 52, 53 | Créer un plan et le modifier depuis sa fiche puis depuis la liste | Changement du projet principal, conservation des deux rattachements quand la liste est laissée vide |
| 54, 55 | Ajouter une tâche et une contrainte | Validation locale, corps HTTP, relecture des données et rejet explicite de severity |
| 80, 81, 82 | Créer une compétence, changer son statut et importer deux exports signés | Identifiants, notes membres et projet de destination après réouverture |
| 83, 84, 85, 86 | Modifier une tâche, ajouter et modifier une étape, ajouter une décision | Effacement des étiquettes et de la vérification, maintien des liens avec la tâche et des alternatives |
| 90, 91, 94, 95 | Créer et renommer un espace, ajouter une ressource et un composant | Relecture des rattachements, du slug et des champs par les deux écrans |

Les affectations de tâches à quatre projets, leur suppression par l'autre client et l'héritage qui en résulte sont contrôlés en plus des 95 identifiants. Les opérations de préparation par API, dont la synchronisation de deux fichiers locaux et le dépôt des documents, ne sont jamais comptées comme des soumissions par formulaire.

Le rapport `forms.json` attend 20 écritures issues des formulaires lors de la première phase, puis 24 après la première réouverture et zéro après la seconde, en cumulant React et Leptos. Ces nombres comptent les requêtes des deux clients et les cas répétés. Ils correspondent à quatorze opérations historiques portant sur des données conservées et à une opération au journal transitoire. Les scénarios espaces et compétences ajoutent sept opérations distinctes. Les vingt-deux opérations recensées ici excluent les actions de préparation par API.

## Exécution

Compiler PO avec `scripts/build-obrain-leptos.sh` dans un répertoire neuf et compiler React dans une copie Git distincte. Installer Playwright 1.62.1 et Chromium sur la machine de test. Le chemin `NODE_PATH` doit contenir Playwright. La CI fournit les deux SHA attendus, `GITHUB_SHA` et `EXPECTED_REACT_SHA`.

```sh
python3 -m unittest discover -s e2e -p 'test_*.py'
bash e2e/compare-writes.sh "$RUNNER_TEMP/candidate" "$GITHUB_WORKSPACE/react-witness" "$RUNNER_TEMP/verified-writes"
```

Le troisième argument désigne un répertoire à créer. Chaque rapport est publié dans ce répertoire après vérification des deux révisions et des observations. Un échec laisse les autres suites s’exécuter et rend la commande en erreur.

| Rapport | Cas exercé |
|---|---|
| `core.json` | Tâches et contraintes |
| `forms.json` | Quinze opérations, dont l’évaluation transitoire |
| `spaces.json` | Même contrôle et quatre opérations sur les espaces |
| `skills.json` | Création et édition de compétences |
| `skills-import.json` | Même contrôle et import d’exports signés |

Le serveur de test utilise les fichiers des deux clients par liens symboliques dans sa racine temporaire. Chaque redémarrage vérifie les deux pages d’entrée et les routes des compétences, `/workspace/forms-proof/skills` pour React et `/next/workspace/forms-proof/skills/manage` pour Leptos. La distribution livrable reste limitée à Leptos. Les comptes, bases et fichiers indexés sont synthétiques.

Pour exécuter une suite isolément, les deux lanceurs acceptent `--binary`, `--next` et `--react`. Ce dernier argument désigne la racine du dépôt React compilé, qui contient `dist/index.html`.

```sh
PO_TEST_SKILLS=1 python3 e2e/skills_runner.py --with-import \
  --binary "$RUNNER_TEMP/candidate/orchestrator" --next "$RUNNER_TEMP/candidate/dist/next" \
  --react "$GITHUB_WORKSPACE/react-witness" > "$RUNNER_TEMP/skills-import.json"
python3 e2e/verify_skills.py "$RUNNER_TEMP/skills-import.json" --with-import \
  --po-sha "$GITHUB_SHA" --react-sha "$EXPECTED_REACT_SHA"
```

La commande suivante sert uniquement à relire le rapport du premier banc de qualification couvrant les opérations 54 et 55. Les SHA par défaut sont ee93ee0b7d8ca6f81d22524ef2f1634a8782695b pour React et e8e96b1681d2e560bf808feb7b090192440b7539 pour PO.

```sh
python3 e2e/verify_forms.py --core-only forms.json
```

Le contrôle des SHA et des observations vérifie la cohérence du rapport. Sa provenance doit être établie par le lien vers l'exécution CI correspondante. Ce banc ne couvre ni Neo4j, ni un redémarrage de la machine, ni la planification réelle des agents dans les dépôts.
