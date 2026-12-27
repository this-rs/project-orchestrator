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
| 83, 84, 85, 86 | Modifier une tâche, ajouter et modifier une étape, ajouter une décision | Effacement des étiquettes et de la vérification, maintien des liens avec la tâche et des alternatives |

Les affectations de tâches à quatre projets, leur suppression par l'autre client et l'héritage qui en résulte sont contrôlés en plus des 95 identifiants. Les opérations de préparation par API, dont la synchronisation de deux fichiers locaux et le dépôt des documents, ne sont jamais comptées comme des soumissions par formulaire.

Le rapport complet attend 20 écritures issues des formulaires lors de la première phase, puis 24 après la première réouverture et zéro après la seconde, en cumulant React et Leptos. Ces nombres comptent les requêtes des deux clients et les cas répétés. Ils correspondent à quatorze opérations historiques portant sur des données conservées et à une opération au journal transitoire. Les quatre-vingts autres opérations n'ont pas de scénario natif dans ce banc. Les vues de propositions permettent par exemple des transitions, sans formulaire de création ou d'édition libre pour les opérations 72 et 73.

## Exécution

Installer ensemble les fichiers du répertoire e2e dans le dépôt PO. Reprendre le workflow forms-obrain de la branche de qualification avec React compilé dans react/dist, Leptos dans dist/next, le serveur dans target/debug/orchestrator et Playwright 1.62.1 avec Chromium. Le chemin NODE_PATH doit contenir Playwright. Le lanceur utilise tests/parite/serveur_po.py du dépôt. Les répertoires de test, les comptes et les données de test sont temporaires. Aucun fournisseur de modèle, service externe, dépôt utilisateur, secret métier ou exécution d'agent n'est requis pour les scénarios.

Depuis la racine du dépôt PO, renseigner les deux révisions attendues à partir de la configuration de la CI.

```sh
python3 e2e/form_runner.py > "$RUNNER_TEMP/forms.json"
python3 e2e/verify_forms.py "$RUNNER_TEMP/forms.json" \
  --po-sha "$GITHUB_SHA" --react-sha "$EXPECTED_REACT_SHA"
```

La commande suivante sert uniquement à relire le rapport du premier banc de qualification couvrant les opérations 54 et 55. Les SHA par défaut sont ee93ee0b7d8ca6f81d22524ef2f1634a8782695b pour React et e8e96b1681d2e560bf808feb7b090192440b7539 pour PO.

```sh
python3 e2e/verify_forms.py --core-only forms.json
```

Le contrôle des SHA et des observations vérifie la cohérence du rapport. Sa provenance doit être établie par le lien vers l'exécution CI correspondante. Ce banc ne couvre ni Neo4j, ni un redémarrage de la machine, ni la planification réelle des agents dans les dépôts.
