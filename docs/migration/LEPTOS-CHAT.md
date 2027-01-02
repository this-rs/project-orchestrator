# Le chat : ce que fait celui de React, et ce qui est porté

Relevé sur `project-orchestrator-frontend` à `910da57`, fichier par fichier (`src/components/chat/**`, 31 000 lignes, et ce qui l'entoure : `refs`, `anchors`, `discussions`, `timeline`). Le chat est la fonction principale de PO : c'est lui qui passe avant les autres écrans.

**Depuis le 28 décembre 2026, chaque ligne est « fait ».** Le bouton du chat, sur toutes les pages de la nouvelle interface, ouvre celui-ci ; les écrans qui sont encore ceux de React gardent le leur, avec les mêmes conversations. Reste à le voir sur un vrai iPhone (le clavier, le geste sur une scène 3D), et la création d'un coffre se fait encore dans React.

**fait** : au niveau de React, vérifié dans le navigateur. **partiel** : la chose est là, des détails manquent, dits dans la ligne. **manque**.

## 1. Où il est

Le chat n'est pas une page : il est posé à côté de n'importe quelle page, et y reste quand on en change.

| Ce qu'il fait | Dans React | État |
|---|---|---|
| Un bouton dans l'en-tête de toutes les pages l'ouvre | `layout`, `ChatPanel` | fait : il porte en plus le nombre de conversations qui attendent une réponse ; dans React, il n'en dit rien |
| Trois formes : fermé, posé à droite (320 à 800 px, à la souris), plein écran ; sur téléphone, plein écran | `ChatPanel` | fait : la largeur se garde, et se règle aussi au clavier |
| L'adresse le garde (`?chat=<id>&chatView=open`) : un rechargement rouvre la même conversation | `useChatUrlSync`, `chatUrlState` | fait |
| L'en-tête : l'état du direct, le titre qui prend la place, l'espace ou le projet en dessous ; nouveau, réglages (pastille du mode), rattacher, copier en markdown, arbre des agents, plein écran, fermer ; sur téléphone, dans un menu | `ChatHeaderTitle`, `ChatPanel` | fait ; renommer et supprimer en plus. Les réglages de permission s'ouvrent depuis le mode, à côté de ce qu'on écrit : c'est lui qu'ils règlent |
| Le composeur flotte sur la conversation, qui défile dessous ; la dernière ligne reste dégagée | `ComposerDock` | fait |
| Sur iPhone, le bas suit le clavier | `useVisualViewportHeight` | fait, à voir sur un iPhone |
| Plein écran : les conversations à gauche, la conversation au milieu, l'arbre ou la chronologie à droite | `timelineRoom` | fait : passer d'une forme à l'autre ne relit ni ne redessine rien ; la chronologie s'agrandit à la place de la conversation, qui reste ouverte dessous |

## 2. Les conversations

| Ce qu'il fait | Dans React | État |
|---|---|---|
| Aujourd'hui, Hier, 7 jours, 30 jours, Plus ancien ; page par page | `SessionList`, `sessionListUtils` | fait |
| Chercher dans ce qui a été dit, avec l'extrait, et arriver sur le message trouvé | `SessionList`, `chatScrollToTurnAtom` | fait : le message est mis en évidence, avec ce qui l'entoure ; on lit la suite, ou l'on retourne à la fin. React ne le trouve que parmi les derniers messages lus |
| Filtres : projet, celles des agents | `SessionList` | fait : « celles des agents » agit, alors que dans React rien ne les demandait au serveur |
| Une ligne : titre, heure, ce qu'elle fait (travaille, surveille, attend une réponse, au repos), portée, nombre de messages, fournisseur, modèle, coût, dossier, plans, RFC et tâches liés | `SessionRow`, `sessionActivity` | fait |
| Ses sous-conversations se déplient ; d'où elle vient (agent, plan, déclencheur) | `ChildrenIndicator`, `spawnLabel` | fait : leur nombre vient avec la liste, elles sont lues quand on les déplie (React les demandait pour chaque ligne) |
| Renommer sur place, supprimer | `RenameInput` | fait |
| Une ligne qui change ne redessine pas les autres ; l'activité est relue tant que quelque chose travaille | `SessionRow` | fait |

## 3. Écrire

| Ce qu'il fait | Dans React | État |
|---|---|---|
| Un seul bouton : envoyer, arrêter, en cours d'arrêt, en attente d'un fichier ; son infobulle dit pourquoi il refuse | `inputAction` | fait |
| Entrée envoie ; pendant une réponse, cela attend son tour ; ⌘/Ctrl + Entrée part tout de suite | `ChatInput`, `sendNowShortcut` | fait |
| Le brouillon reste, par conversation, par espace de travail pour une neuve ; il suit la conversation qui s'ouvre et revient si elle ne s'ouvre pas | `atoms/chat`, `docs/chat-drafts.md` | fait : aux mêmes endroits que React, on retrouve son texte en passant de l'un à l'autre |
| La boîte grandit jusqu'à 240 px, puis défile | `ChatInput` | fait |
| Fichiers : trombone, coller, déposer n'importe où dans la fenêtre ; envoyés dès qu'on les choisit, progression, vignette, retrait ; l'envoi attend le dernier ; un échec le bloque ; dix au plus ; une image refusée quand le modèle n'en lit pas | `attachmentState`, `Attachments`, `useWindowFileDrop` | fait. Au-delà de dix, on le dit ; React les laisse tomber en silence |
| `#` cherche une chose de PO, `@` un persona ou une compétence : au clavier, par genre ; en feuille sur téléphone ; déposer une chose de l'app dans le chat | `RefPicker`, `refs/**` | fait : déposée n'importe où dans le chat, ou sur son bouton quand il est fermé. Ce qu'une conversation ne peut pas lire le dit, au lieu d'un numéro |
| La file : modifier sur place, reprendre, passer devant, envoyer maintenant (deux clics) ; elle vit sur le serveur | `MessageQueueBar`, `messageQueue` | fait ; elle dit en plus ce que chaque message porte, et parle les treize langues |
| Le mode de permission de cette conversation (demander, lecture seule, accepter les écritures…) | `ChatInput`, `toolPolicy` | fait |
| Où elle tourne : Auto, un modèle, plusieurs ; par fournisseur, familles et versions, recherche ; quota, coffre fermé, consentement ; changer en cours de conversation, l'historique suit | `RoutingSelectionMenu`, `ModelFamilyPicker`, `ProviderModelPicker` | fait : le coffre s'ouvre dans le menu quand la clé d'un fournisseur y est ; le consentement s'y donne aussi, après avoir lu où part ce qui est dit (React ne le propose qu'une fois le message refusé). Changer de fournisseur attend toujours le message suivant ; React l'envoie dès qu'on choisit s'il y a un brouillon, et perd ses fichiers |
| L'effort de réflexion, dans le même menu | `EffortSection` | fait |
| Une question de l'agent se répond dans le composeur, sans toucher au brouillon | `QuestionComposer`, `useQuestionAnswer` | fait |
| Quand il est éteint, il dit pourquoi : pas de fournisseur, instance supprimée, miroir en lecture seule | `ChatPanel` | fait : choisir un autre fournisseur le rallume, et l'on dit où en ajouter un |

## 4. Lire

| Ce qu'il fait | Dans React | État |
|---|---|---|
| Le direct mot à mot ; l'historique par la fin ; « nouvelle activité » quand on lit plus haut | `ChatMessages`, `useChat` | fait |
| Les outils d'une même suite se groupent, avec leur nombre et leur durée | `ToolCallGroup` | fait : le filet du groupe montre en plus la part de ce qui a échoué |
| Une ligne d'outil : un filet de couleur dit l'issue, un glyphe dit lequel, un résumé court, la durée | `ToolCallBlock`, `summaries` | fait |
| Bash : un terminal, l'invite, la sortie sans codes ANSI, le code de sortie | `BashToolRenderer` | fait |
| Edit : les deux côtés, ligne à ligne, numérotés, coloriés ; Write ; Read avec ses lignes | `EditToolRenderer`, `ReadToolRenderer`, `WriteToolRenderer` | fait : `apply_patch` et les changements en plusieurs morceaux aussi |
| Grep et Glob par fichier et par dossier, le motif surligné ; les trois sorties de Grep | `SearchToolRenderer` | fait |
| Web : le site, la question, les résultats, marqués comme venant de dehors | `WebToolRenderer` | fait |
| Listes de tâches cochées, avec leur avancement | `TodoWriteRenderer` | fait |
| Les outils de PO dessinés : listes, fiches avec un lien, code, graphe d'appels, avancement | `tools/mcp/**` | fait : qui appelle quoi, ce qu'une modification touche, les symboles, les références, ce qui attend quoi (dessiné quand il y a plus qu'une file), les vagues, le raisonnement ; toute autre réponse est mise en page par ses noms, là où React montre du JSON. Une dépendance va dans le bon sens ; dans React elle est à l'envers |
| Les images qu'un outil rend | `toolResultImages` | fait : pour tout outil, agrandies d'un geste ; leur texte est dit à côté |
| Un sous-agent : son nom, sa couleur, ce qu'il fait, sa conversation | `AgentGroup`, `AgentToolRenderer` | fait : combien de ses outils tournent encore se lit sans le déplier ; sa conversation s'ouvre depuis sa ligne |
| Le texte : code colorié et copiable, tableaux, cases, citations | `MarkdownText`, `CodeBlock` | fait : coloré en Rust, sans bibliothèque |
| Schémas (mermaid) et formules, agrandissables | `viz/mermaid`, `viz/math` | fait : dessinés par le serveur, en Rust ; React attend 1 Mo de plus |
| Scènes 3D (```` ```iso-scene ````), et celle d'un plan en direct | `viz/iso`, `vendor/three-iso` (9 800 lignes) | fait : `crates/po-scene` (lire, placer, animer) et `front/src/ui/scene/` (WebGL 2, sans bibliothèque) ; chaque poste porte son numéro, repris dans la légende ; la caméra ne fait plus le tour toute seule, elle perdait la scène. Les objets sculptés (`sdf`), dont aucun agent n'entend parler, sont refusés en le disant |
| Une chose montrée par ce dont elle est faite (`structure`) | absent de React : une scène n'y est qu'un plateau de 2 à 12 machines symboliques | fait, au-delà de React : `crates/po-scene/src/structure` et `front/src/ui/scene/made.rs`. Trois vues, décidées par ce qui est donné : une ville (qui contient quoi, combien), des feuilles (ce qui vient de quoi), un réseau (ce qui est lié). On touche un élément : ses mesures, ses liens, le reste s'efface. Le code d'un projet n'a qu'à être nommé (`structure.code`) : le serveur dit ses dossiers, ses fichiers, leurs commits et leurs imports, et l'on va de dossier en dossier. L'agent n'en entend parler que si l'interface servie est celle-ci |
| Arbre de raisonnement, graphe d'impact, avancement, radar, fiche, protocole envoyés par le serveur | `viz/**`, `viz_block` | rien à porter : le serveur n'envoie jamais ces blocs |
| Une chose citée par l'agent (`#plan:…`) devient un lien | `citeRefsPlugin`, `CitedRefChip` | fait : seulement ce que le serveur a lu |
| Les fichiers et les références d'un message | `AttachmentCard`, `AttachmentPreviewDialog`, `ReferenceChip` | fait : images, PDF, texte, son et vidéo se voient sur place, le reste se télécharge ; un fichier n'est lu que quand on le demande, les images que quand elles entrent à l'écran |
| Une réponse trop longue, dont le serveur garde le milieu : la lire en entier | rien : React montre la marque telle quelle | fait : le milieu se lit d'un geste, par morceaux de 256 Kio, et tout outil dessine alors sa réponse entière |
| Sous un message : copier en markdown, l'heure, la durée, les jetons lus et écrits, le coût | `ChatMessageBubble` | fait |
| Ce que la session offre (outils, serveurs), à son début | `SystemInitBlock` | fait |
| Changement de modèle, d'effort, de fournisseur ; fin de session ; reprise ; limite de tours et « Continuer » ; nouvel essai | `*Block` | fait |
| Le contexte se resserre : le trou noir, puis ce qui a été gardé | `CompactionFlow`, `CompactBoundaryBlock` | fait : immobile pour qui demande moins de mouvement |

## 5. Ce qui se passe autour

| Ce qu'il fait | Dans React | État |
|---|---|---|
| Ce qui tourne, sur une ligne au-dessus du composeur : exécutions, workflows, agents, commandes, moniteurs ; déplié, une ligne chacun, montrer, arrêter celui-là | `ActivityBar`, `runningActivity` | fait : « montrer » déplie l'appel où qu'il soit replié. Un agent de PO et sa conversation n'y sont qu'une fois. Ce qui n'a rien dit depuis une heure ne passe plus pour en cours ; dans React, si, à vie |
| Sur quoi elle travaille : plans et tâches liés, encore ouverts, l'étape en cours | `WorkBar`, `workInProgress` | fait : une requête (`/work`), au lieu de deux par tâche liée |
| Les tâches de fond dessinées : terminal, agents d'un workflow, flux d'un moniteur | `BackgroundActivityCard` | fait : dans l'appel qui les a lancées ; les appels d'un agent de fond s'ouvrent comme ceux du tour. Une fin dite entre deux tours est lue ; React la compte comme un avis du fournisseur. Une ligne JSON d'un moniteur reste une ligne ; dans React elle disparaît |
| Arrêter les outils : lesquels, ou tous | `StopToolsDialog`, `CancelAllTools` | fait : une seule demande par clic, jamais rejouée ; ce qui en est advenu reste dit jusqu'à la fin de la chose, sans avoir à le confirmer |
| Les exécutions détachées, leur coût ; le fil d'Ariane d'une sous-conversation ; l'arbre des agents | `DetachedRunsPanel`, `SessionBreadcrumb`, `DiscussionTreeView` | fait : celles qui tournent et les finies, leur coût, leur conversation ; le fil d'Ariane ; l'arbre, depuis la première conversation, avec le titre et l'état de chacune (dans React, « Session sans titre », toujours à l'arrêt) ; le détail d'une exécution, celle de la conversation et non toutes celles de l'exécution. Sans les jetons par modèle : le serveur ne les donne pas, la colonne de React est toujours vide |
| La chronologie : pistes ou arbre, zoom, retour au message | `ChatTimelinePanel`, `timeline/**` | fait : à côté de la conversation, ou à sa place ; à la souris, au clavier et à deux doigts ; on y retrouve sa place en revenant. Deux lignes disent que deux choses allaient ensemble, et rien d'autre ; ce qui est trop petit est compté. Une conversation déléguée y est une barre, et ses appels viennent dessous quand on les demande (React lit d'office tout ce que toutes ont dit). Sans les plans et tâches en cours (ils sont au-dessus de ce qu'on écrit), ni les choix de modèle du routage |
| Autoriser une fois, pour la session, toujours ; ce que l'accord couvre, montré avant ; la destination d'un appel web | `PermissionRequestBlock` | fait ; un fournisseur qui ne garde rien pour la session le dit en refusant, et non avant |
| Les réglages de permission, et les accords durables que l'on retire | `PermissionSettingsPanel`, `LastingPermissionRules` | fait : un mode que personne n'a touché repart tel quel |
| Un secret demandé se donne au coffre, jamais dans la conversation ; ouvrir le coffre sur place ; ce qu'un tour muet attend, et depuis quand (le coffre, un modèle qui ne répond pas) | `SecretRequestTray`, `VaultUnlock`, `VaultWaitBanner`, `ModelWaitBanner` | fait : l'attente se retrouve après un rechargement, et compte depuis son début ; dans React elle est perdue |
| « Exécuter dans X ? » | `ExecPlaceConfirmTray` | fait : avec la tâche qui le demande et le temps qui reste ; répondue ailleurs, la carte s'en va |
| Pourquoi une conversation ne s'ouvre pas, ou un tour échoue, et ce qu'on peut y faire | `ProviderStateCard`, `SessionOpenError` | fait : au-dessus de ce qu'on écrit, qui reste écrit ; dans le fil, seul le dernier échec propose d'agir, et renvoie le message avec ses fichiers et ses références (React n'en renvoie que le texte, et seulement pour le coffre) |
| La panne d'un fournisseur ; il est revenu | `ProviderOutageBanner`, `SessionEventBlock` | fait |
| Ce que cette conversation ne sait pas faire, et à qui la faute : le serveur, le moteur, le modèle, ou personne n'a mesuré | `EngineBanner`, `PolicyOnlyBanner`, `RemoteNoToolsBanner` | fait : une marque à côté du modèle, et le détail quand on la presse ; React l'étale au-dessus de ce qu'on écrit jusqu'à ce qu'on le replie. Sans les raisons d'une route d'images refusée |

## 6. D'où l'on vient

| Ce qu'il fait | Dans React | État |
|---|---|---|
| L'accueil : actions rapides (celles du code, ou celles de la vie courante), l'état du projet, le plan en cours, les dernières conversations | `ChatWelcome` | fait |
| Où elle travaille : tout l'espace, un projet, aucun | `ProjectSelect`, `NeutralPlaceLabel` | fait |
| À quoi elle est rattachée, en haut ; rattacher, détacher | `SessionAnchorsBar`, `AttachSessionDialog` | fait : ses ancres sur une ligne, leur rôle se change, une modification venue d'ailleurs n'est pas écrasée ; plans et tâches se cherchent (React en montre cent, sans recherche) et se détachent (React dit que c'est impossible, le serveur le permet) |
| « Ajouter au chat » sur chaque ligne et chaque fiche ; demander d'ici | `addToChat`, `AskHerePalette` | fait : dans tous les menus sans qu'un écran ait à le dire, à la souris, au doigt qui reste, avec `Alt+Maj+A` ; « Demander à ce sujet » y est aussi, là où React n'a que `⌘K`, et ouvre la conversation dans le projet de la chose |

## L'ordre

1. **La forme** : le panneau sur toutes les pages, le plein écran, les conversations, l'en-tête, le composeur flottant et son bouton, les brouillons.
2. **Lire** : outils groupés et dessinés, code colorié, pieds de message ; puis les schémas et ce qui se dessine ; puis arriver sur un message trouvé, et lire en entier une réponse coupée.
3. **Écrire** : mode, modèle et effort, fichiers, références, file.
4. **Autour** : ce qui tourne, permissions, secrets, fournisseurs, agents, chronologie.
5. **D'où l'on vient** : l'accueil, les rattachements, « ajouter au chat ».
