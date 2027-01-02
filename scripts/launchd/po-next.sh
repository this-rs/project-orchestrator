#!/bin/bash
# Le prochain PO (Obrain et les écrans en Leptos), posé sur un Mac à côté de celui qui sert.
#
# La base est dite par qui le pose (`--base`), et jamais par ce fichier : rien de ce que ce dépôt livre ne passe un PO
# d'une base à une autre (docs/migration/GATES.md, G3).
#
#   installer --base <base> [--port <port>] [--projet <dossier>]... [--sans-ouvrir]
#                                   pose, démarre et ouvre ; relancé (sans --base) : met à jour
#   po-next [ouvrir | etat | demarrer | arreter | journal | projet <dossier> | desinstaller [--oui]]
#   po-next mes-donnees [--oui]     montre une copie des données de l'autre PO, en lecture seule
#   po-next ma-base                 revient à sa base à lui, où l'on peut écrire et discuter
#   po-next telephone [--oui | fermer]
#                                   répond aussi aux téléphones du même réseau, ou n'y répond plus
#
# Tout ce qu'il a est dans un dossier, ~/.po-next : les programmes, les écrans, la base, le coffre, les journaux.
# `PO_APP_DIR` le lui dit (src/app_dir.rs). Il ne lit ni n'écrit rien de l'autre PO : ni sa base, ni son dossier, ni la
# configuration de Claude Code, qui reste à l'autre. Un projet qu'on lui donne est lu, comme le fait l'autre PO.
#
# `mes-donnees` est la seule exception, et il la demande : il lit le Neo4j de l'autre PO, et son Meilisearch où sont les
# mots des conversations, sans y écrire et sans l'arrêter,
# et en fait une copie dans ~/.po-next, refaite à chaque démarrage et jetée à l'arrêt. PO y est en lecture seule : ni
# agent, ni plan, ni déclencheur n'en part une deuxième fois. Si l'autre PO écrit pendant la copie, elle est refusée.
#
#   NEO4J                                  le conteneur, s'il a un autre nom que celui de docker-compose.yml
#   NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD  s'il n'est pas dans Docker, ou si le mot de passe a changé depuis sa création
#   MEILISEARCH                            de même, le conteneur de Meilisearch
#   MEILISEARCH_URL, MEILISEARCH_KEY       de même, s'il n'est pas dans Docker, ou si sa clé a changé
#
# Posé, il ne répond qu'à ce Mac. `telephone` l'ouvre au réseau où le Mac est, après l'avoir demandé : il faut toujours s'y
# connecter, mais rien n'y est chiffré. L'adresse et un code à scanner sont dans ses réglages.
#
# Son service launchd (dev.this-rs.po-next) n'est pas dans ~/Library/LaunchAgents : il ne revient pas tout seul après
# un redémarrage du Mac. `po-next demarrer` le relance.
#
# Le bash d'un Mac est le 3.2.
set -euo pipefail

NOM=dev.this-rs.po-next
DOSSIER="${HOME:?}/.po-next"
CONFIG="$DOSSIER/config.yaml" PLIST="$DOSSIER/$NOM.plist" CONSOLE="$DOSSIER/console.log"
# Là quand c'est une copie que l'on montre : où est l'original.
ORIGINAL="$DOSSIER/original"
umask 077

dire() { printf '%s\n' "$*"; }
refuser() { echo "refusé : $*" >&2; exit 1; }

# ── Ce que dit la configuration, écrite une fois ──
port() { sed -n 's/^  port: \([0-9]*\)$/\1/p' "$CONFIG" | head -1; }
compte() { sed -n 's/^    email: "\(.*\)"$/\1/p' "$CONFIG" | head -1; }
passe() { sed -n 's/^    password_hash: "\(.*\)"$/\1/p' "$CONFIG" | head -1; }
adresse() { echo "http://127.0.0.1:$(port)"; }
pose() { [ -f "$CONFIG" ] || refuser "rien n'est posé dans $DOSSIER"; }

# entre_guillemets <texte> : pour du YAML et pour du JSON.
entre_guillemets() { printf '"%s"' "$(printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g')"; }
pour_xml() { printf '%s' "$1" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g'; }
# Et non `… | grep -q`, qui s'arrête au premier trouvé : ce qui écrit encore échoue, et avec `pipefail` c'est « absent ».
contient() { case "$1" in *"$2"*) return 0 ;; esac; return 1; }
occupe() { (: < "/dev/tcp/127.0.0.1/$1") 2> /dev/null; }

# ── Le service ──
domaine() { if launchctl print "gui/$(id -u)" > /dev/null 2>&1; then echo "gui/$(id -u)"; else echo "user/$(id -u)"; fi; }
tourne() { launchctl print "$(domaine)/$NOM" > /dev/null 2>&1; }
vit() { contient "$(launchctl print "$(domaine)/$NOM" 2> /dev/null)" 'state = running'; }
repond() { curl -sf -m 5 -o /dev/null "$(adresse)/health"; }

arreter() {
  tourne || return 0
  launchctl bootout "$(domaine)/$NOM" 2> /dev/null || true
  local essais=0
  while tourne || occupe "$(port)"; do
    essais=$((essais + 1))
    [ $essais -lt 90 ] || refuser "il ne s'arrête pas : voir $CONSOLE"
    sleep 1
  done
}

demarrer() {
  if tourne && repond; then return 0; fi
  arreter
  ! occupe "$(port)" || refuser "le port $(port) est pris par un autre programme : le changer dans $CONFIG"
  : > "$CONSOLE"
  launchctl bootstrap "$(domaine)" "$PLIST"
  # Une copie prend le temps de lire toute la base.
  local depuis=$SECONDS morts=0 patience=180
  [ ! -f "$ORIGINAL" ] || patience=5400
  until repond; do
    if vit; then morts=0; else morts=$((morts + 1)); fi
    if [ $morts -ge 5 ] || [ $((SECONDS - depuis)) -ge $patience ]; then
      echo "Il ne démarre pas. Ses dernières lignes ($CONSOLE) :" >&2
      grep -v INFO "$CONSOLE" | tail -6 >&2 || true
      arreter
      return 1
    fi
    sleep 1
    [ $(((SECONDS - depuis) % 30)) -ne 29 ] || dire "  … $((SECONDS - depuis)) s"
  done
}

# Ce que launchd lance. Rien de l'environnement d'un terminal ni de celui de l'autre PO n'y entre.
servir() {
  local copie=() lecture=()
  ulimit -n 10240 2> /dev/null || true
  cd "$DOSSIER"
  # Ce qu'un arrêt brutal aurait laissé d'une copie.
  rm -rf "${DOSSIER:?}/tmp"
  mkdir "$DOSSIER/tmp"
  if [ -f "$ORIGINAL" ]; then
    while IFS= read -r ligne; do copie+=("$ligne"); done < "$ORIGINAL"
    copie+=(STORAGE_MIGRATION_FROM=default STORAGE_MIGRATION_DISPOSABLE=true)
    lecture=(--read-only)
  fi
  exec env -i HOME="$HOME" USER="$(id -un)" LOGNAME="$(id -un)" TMPDIR="$DOSSIER/tmp" LANG="${LANG:-fr_FR.UTF-8}" \
    PATH="$(cat "$DOSSIER/chemin")" SSH_AUTH_SOCK="${SSH_AUTH_SOCK:-}" PO_APP_DIR="$DOSSIER" RUST_LOG=info \
    ${copie[@]+"${copie[@]}"} \
    "$DOSSIER/bin/orchestrator" --config "$CONFIG" serve --leptos-only ${lecture[@]+"${lecture[@]}"}
}

# ── Le téléphone ──
ouvert() { grep -q '^  bind_addr: "0.0.0.0"$' "$CONFIG"; }

# Où un téléphone le trouve : par le nom du Mac, qui reste quand son adresse change.
adresse_du_reseau() {
  local nom
  nom="$(scutil --get LocalHostName 2> /dev/null | tr '[:upper:]' '[:lower:]')" || true
  if [ -n "$nom" ]; then echo "http://$nom.local:$(port)/next/"; else echo "voir ses réglages, « Sur votre téléphone »"; fi
}

ecouter() {
  sed "s/^  bind_addr: .*/  bind_addr: \"$1\"/" "$CONFIG" > "$CONFIG.neuf"
  mv "$CONFIG.neuf" "$CONFIG"
  arreter
  demarrer
}

telephone() {
  local reponse
  if [ "${1:-}" = fermer ]; then
    if ouvert; then ecouter 127.0.0.1; fi
    dire "Il ne répond plus qu'à ce Mac."
    return 0
  fi
  if ! ouvert; then
    if [ "${1:-}" != --oui ]; then
      dire "Le prochain PO répondra à tout ce qui est sur le même réseau que ce Mac. Il faudra toujours s'y connecter, mais"
      dire "sans https : à ne faire que sur un réseau de confiance."
      printf 'Continuer ? [o/N] '
      read -r reponse
      case "$reponse" in o | O | oui) ;; *) dire "Rien n'est ouvert."; return 0 ;; esac
    fi
    ecouter 0.0.0.0
  fi
  demarrer
  dire "Sur le téléphone : $(adresse_du_reseau)"
  dire "  compte        $(compte)"
  dire "  mot de passe  $(passe)"
  dire "Si macOS demande d'accepter les connexions entrantes d'« orchestrator », c'est lui : Autoriser."
  dire "Pour le refermer : ~/.po-next/po-next telephone fermer"
}

# ── Une copie des données de l'autre PO ──
# reglage_du <conteneur> <variable> : ce qu'elle vaut dans ce conteneur. Rien, s'il n'est pas là.
reglage_du() {
  command -v docker > /dev/null || return 0
  { docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$1" 2> /dev/null || true; } | sed -n "s/^$2=//p" | head -1
}
# port_du <conteneur> <port> : celui de ce Mac.
port_du() {
  command -v docker > /dev/null || return 0
  { docker port "$1" "$2/tcp" 2> /dev/null || true; } | head -1 | sed 's/.*://'
}
mes_donnees() {
  local conteneur="${NEO4J:-orchestrator-neo4j}" uri="${NEO4J_URI:-}" compte="${NEO4J_USER:-}" secret="${NEO4J_PASSWORD:-}"
  local recherche="${MEILISEARCH:-orchestrator-meilisearch}" ou="${MEILISEARCH_URL:-}" cle="${MEILISEARCH_KEY:-}"
  local auth documents reponse
  if [ -z "$uri" ] || [ -z "$secret" ]; then
    command -v docker > /dev/null || refuser "Docker n'est pas là : donner NEO4J_URI, NEO4J_USER et NEO4J_PASSWORD"
    auth="$(reglage_du "$conteneur" NEO4J_AUTH)"
    [ -n "$uri" ] || uri="bolt://127.0.0.1:$(port_du "$conteneur" 7687)"
    [ -n "$compte" ] || compte="${auth%%/*}"
    [ -n "$secret" ] || secret="${auth#*/}"
    [ "$uri" != "bolt://127.0.0.1:" ] && [ -n "$secret" ] ||
      refuser "le conteneur $conteneur n'est pas là, ou ne dit pas son compte : donner NEO4J_URI, NEO4J_USER et NEO4J_PASSWORD"
  fi
  # Le port et la clé de docker-compose.yml, si rien ne dit autre chose.
  [ -n "$ou" ] || ou="$(port_du "$recherche" 7700)"
  case "$ou" in *[!0-9]*) ;; *) ou="http://127.0.0.1:${ou:-7700}" ;; esac
  [ -n "$cle" ] || cle="$(reglage_du "$recherche" MEILI_MASTER_KEY)"
  curl -s -m 5 -o /dev/null "$ou/health" ||
    refuser "Meilisearch ne répond pas à $ou, où sont les mots des conversations : le démarrer, ou donner MEILISEARCH_URL et MEILISEARCH_KEY"
  dire "Ce PO va montrer une copie de ce qu'il y a dans $uri."
  dire "L'autre PO n'est ni arrêté ni modifié ; il peut être plus lent le temps de la lecture. Mieux vaut qu'aucun agent n'y"
  dire "travaille pendant ce temps. Ici, tout se lit et rien ne s'écrit : \`po-next ma-base\` pour y revenir."
  if [ "${1:-}" != --oui ]; then
    printf 'Lire cette base ? [o/N] '
    read -r reponse
    case "$reponse" in o | O | oui) ;; *) dire "Rien n'est lu."; return 0 ;; esac
  fi
  arreter
  documents="$HOME/Library/Application Support/project-orchestrator/documents"
  {
    echo "NEO4J_URI=$uri"
    echo "NEO4J_USER=${compte:-neo4j}"
    echo "NEO4J_PASSWORD=$secret"
    echo "MEILISEARCH_URL=$ou"
    [ -z "$cle" ] || echo "MEILISEARCH_KEY=$cle"
    # Ses fichiers joints, que cette copie lit où ils sont.
    [ ! -d "$documents" ] || echo "DOCUMENTS_STORAGE_DIR=$documents"
  } > "$ORIGINAL"
  dire "== Je lis la base"
  if ! demarrer; then
    ma_base
    refuser "la copie n'a pas pu se faire, et rien n'a changé. Si l'autre PO écrivait, réessayer quand il est au calme"
  fi
  etat
}
ma_base() {
  arreter
  rm -f "${DOSSIER:?}/original"
  demarrer
}

# ── Un projet : son dossier est lu, son code et ses commits vont dans la base d'ici ──
# demander <méthode> <chemin> [<corps>] : le jeton ne paraît pas dans la liste des processus.
demander() {
  printf 'header = "Authorization: Bearer %s"\n' "${JETON:-}" |
    curl -sS -m 600 -K - -X "$1" -H 'Content-Type: application/json' ${3:+--data-binary "$3"} "$(adresse)$2"
}
entrer() {
  local corps
  corps="{\"email\":$(entre_guillemets "$(compte)"),\"password\":$(entre_guillemets "$(passe)")}"
  JETON="$(demander POST /auth/login "$corps" | sed -n 's/.*"token":"\([^"]*\)".*/\1/p')"
  [ -n "$JETON" ] || refuser "la connexion a échoué : voir $CONSOLE"
}
projet() {
  local dossier nom reponse slug
  [ ! -f "$ORIGINAL" ] || refuser "c'est une copie en lecture seule : \`po-next ma-base\` d'abord"
  dossier="$(cd "$1" 2> /dev/null && pwd)" || refuser "$1 n'est pas un dossier"
  nom="$(basename "$dossier")"
  # `projects/x/backend` : « backend » ne dirait pas de quoi.
  case "$nom" in backend | frontend | server | web | app) nom="$(basename "$(dirname "$dossier")") $nom" ;; esac
  entrer
  if contient "$(demander GET '/api/projects?limit=100')" "\"root_path\":$(entre_guillemets "$dossier")"; then
    dire "  $nom : déjà là"
    return 0
  fi
  reponse="$(demander POST /api/projects "{\"name\":$(entre_guillemets "$nom"),\"root_path\":$(entre_guillemets "$dossier")}")"
  slug="$(printf '%s' "$reponse" | sed -n 's/.*"slug":"\([^"]*\)".*/\1/p')"
  [ -n "$slug" ] || refuser "le projet $nom n'a pas été créé : $reponse"
  demander POST "/api/projects/$slug/sync" > /dev/null
  dire "  $nom : son code se lit, il arrive à l'écran au fur et à mesure"
}

# ── Poser ──
configurer() {
  local port="$1" base="$2"
  if [ -z "$port" ]; then
    port=6680
    while occupe "$port"; do port=$((port + 1)); done
  fi
  {
    echo "# Le prochain PO, à côté de l'autre. Écrit une fois par \`installer\` ; une mise à jour n'y touche pas."
    echo "setup_completed: true"
    echo "server:"
    echo "  port: $port"
    echo '  bind_addr: "127.0.0.1"'
    echo "  serve_frontend: true"
    echo "  frontend_path: $(entre_guillemets "$DOSSIER/ecrans")"
    echo "storage:"
    echo "  backend: $base"
    echo "  obrain_path: $(entre_guillemets "$DOSSIER/base")"
    echo "  obrain_create: true"
    echo "chat:"
    echo "  process_path: $(entre_guillemets "$PATH")"
    if command -v claude > /dev/null; then
      echo "  claude_cli_path: $(entre_guillemets "$(command -v claude)")"
    fi
    echo "  auto_update_cli: false"
    echo "  auto_update_app: false"
    echo "auth:"
    echo "  jwt_secret: \"$(openssl rand -hex 32)\""
    echo "  root_account:"
    echo "    email: \"$(id -un)@po.next\""
    echo "    name: $(entre_guillemets "$(id -F 2> /dev/null || id -un)")"
    echo "    password_hash: \"$(openssl rand -hex 6)\""
  } > "$CONFIG"
  # PO lit le premier `.env` qu'il trouve en remontant : celui-ci, vide, arrête la recherche.
  : > "$DOSSIER/.env"
}

demander_la_base() {
  local reponse
  [ -t 0 ] || refuser "dire sur quelle base le poser : --base obrain"
  printf "Ce PO sert à essayer Obrain, à côté de l'autre. Lui faire une base Obrain à lui ? [O/n] " >&2
  read -r reponse
  case "$reponse" in '' | o | O | oui) echo obrain ;; *) refuser "rien n'est posé" ;; esac
}

service() {
  cat > "$PLIST" << PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key><string>$NOM</string>
    <key>ProgramArguments</key>
    <array><string>/bin/bash</string><string>$(pour_xml "$DOSSIER/po-next")</string><string>servir</string></array>
    <key>RunAtLoad</key><true/>
    <key>ExitTimeOut</key><integer>60</integer>
    <key>StandardOutPath</key><string>$(pour_xml "$CONSOLE")</string>
    <key>StandardErrorPath</key><string>$(pour_xml "$CONSOLE")</string>
</dict>
</plist>
PLIST
}

installer() {
  local port="" base="" ouvrir=1 projets=() source un
  while [ $# -gt 0 ]; do
    case "$1" in
      --base) base="${2:?--base <base>}"; shift 2 ;;
      --port) port="${2:?--port <port>}"; shift 2 ;;
      --projet) projets+=("${2:?--projet <dossier>}"); shift 2 ;;
      --sans-ouvrir) ouvrir=; shift ;;
      *) refuser "option inconnue : $1" ;;
    esac
  done
  [ "$(uname -s) $(uname -m)" = "Darwin arm64" ] || refuser "cette archive est pour un Mac Apple Silicon"
  source="$(cd "$(dirname "$0")" && pwd)"
  [ -x "$source/bin/orchestrator" ] && [ -f "$source/ecrans/next/index.html" ] ||
    refuser "\`installer\` se lance depuis l'archive qui le contient"
  # Un dossier de ce nom qui n'est pas le nôtre n'est pas touché.
  if [ -e "$DOSSIER" ] && [ ! -f "$PLIST" ]; then refuser "$DOSSIER existe déjà et n'est pas un PO posé d'ici"; fi

  if [ ! -f "$CONFIG" ]; then
    [ -n "$base" ] || base="$(demander_la_base)"
    [ "$base" = obrain ] || refuser "ce PO a sa propre base dans son dossier, et ne sait la faire que sur Obrain : --base obrain"
  fi

  dire "== Je pose le prochain PO dans $DOSSIER"
  mkdir -p "$DOSSIER"
  service
  [ -f "$CONFIG" ] || configurer "$port" "$base"
  arreter
  printf '%s' "$PATH" > "$DOSSIER/chemin"
  rm -rf "${DOSSIER:?}/bin" "${DOSSIER:?}/ecrans"
  cp -R "$source/bin" "$source/ecrans" "$DOSSIER/"
  cp "$source/version" "$DOSSIER/version"
  cp "$0" "$DOSSIER/po-next"
  chmod 700 "$DOSSIER/po-next"
  dire "== Je le démarre (port $(port))"
  demarrer || exit 1
  if [ ${#projets[@]} -gt 0 ]; then
    dire "== Les projets"
    for un in "${projets[@]}"; do projet "$un"; done
  fi
  etat
  dire ""
  dire "Y voir mes données (une copie, en lecture seule) : ~/.po-next/po-next mes-donnees"
  dire "L'avoir sur mon téléphone : ~/.po-next/po-next telephone"
  dire "L'arrêter : ~/.po-next/po-next arreter     L'enlever : ~/.po-next/po-next desinstaller"
  [ -z "$ouvrir" ] || ouvrir_page
}
ouvrir_page() { [ -n "${SANS_OUVRIR:-}" ] || ! repond || open "$(adresse)/"; }

etat() {
  dire ""
  if tourne && repond; then dire "Le prochain PO répond : $(adresse)"; else dire "Le prochain PO est arrêté (po-next demarrer)"; fi
  if [ -f "$ORIGINAL" ]; then
    dire "  montre        une copie de $(sed -n 's/^NEO4J_URI=//p' "$ORIGINAL"), en lecture seule"
  else
    dire "  montre        sa base à lui"
  fi
  if ouvert; then dire "  téléphone     $(adresse_du_reseau)"; fi
  dire "  compte        $(compte)"
  dire "  mot de passe  $(passe)"
  dire "  version       $(cat "$DOSSIER/version")"
  dire "  dossier       $DOSSIER ($(du -sh "$DOSSIER" | cut -f1 | tr -d ' '))"
}

# À la Corbeille, d'où il peut revenir : sa base a des conversations.
desinstaller() {
  local corbeille reponse
  corbeille="$HOME/.Trash/po-next $(date +%Y-%m-%d\ %H.%M.%S)"
  if [ "${1:-}" != --oui ]; then
    printf 'Mettre %s à la Corbeille, avec sa base et ses conversations ? [o/N] ' "$DOSSIER"
    read -r reponse
    case "$reponse" in o | O | oui) ;; *) dire "Rien n'est enlevé."; return 0 ;; esac
  fi
  arreter
  mkdir -p "$HOME/.Trash"
  mv "$DOSSIER" "$corbeille"
  dire "Il est à la Corbeille. L'autre PO n'a pas été touché."
}

case "$(basename "$0")" in installer) installer "$@"; exit ;; esac
pose
case "${1:-ouvrir}" in
  ouvrir) demarrer; ouvrir_page ;;
  etat) etat ;;
  demarrer) demarrer; etat ;;
  arreter) arreter; dire "Arrêté." ;;
  journal) tail -n 100 -F "$CONSOLE" ;;
  projet) demarrer; projet "${2:?po-next projet <dossier>}" ;;
  servir) servir ;;
  mes-donnees) mes_donnees "${2:-}"; ouvrir_page ;;
  ma-base) ma_base; etat; ouvrir_page ;;
  telephone) telephone "${2:-}" ;;
  desinstaller) desinstaller "${2:-}" ;;
  *) refuser "commande inconnue : $1" ;;
esac
