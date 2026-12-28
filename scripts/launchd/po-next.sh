#!/bin/bash
# Le prochain PO (Obrain et les écrans en Leptos), posé sur un Mac à côté de celui qui sert.
#
#   installer [--port <port>] [--projet <dossier>]... [--sans-ouvrir]     pose, démarre et ouvre ; relancé : met à jour
#   po-next [ouvrir | etat | demarrer | arreter | journal | projet <dossier> | desinstaller [--oui]]
#
# Tout ce qu'il a est dans un dossier, ~/.po-next : les programmes, les écrans, la base, le coffre, les journaux.
# `PO_APP_DIR` le lui dit (src/app_dir.rs). Il ne lit ni n'écrit rien de l'autre PO : ni sa base, ni son dossier, ni la
# configuration de Claude Code, qui reste à l'autre. Un projet qu'on lui donne est lu, comme le fait l'autre PO.
#
# Son service launchd (dev.this-rs.po-next) n'est pas dans ~/Library/LaunchAgents : il ne revient pas tout seul après
# un redémarrage du Mac. `po-next demarrer` le relance.
#
# Le bash d'un Mac est le 3.2.
set -euo pipefail

NOM=dev.this-rs.po-next
DOSSIER="${HOME:?}/.po-next"
CONFIG="$DOSSIER/config.yaml" PLIST="$DOSSIER/$NOM.plist" CONSOLE="$DOSSIER/console.log"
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
occupe() { (: < "/dev/tcp/127.0.0.1/$1") 2> /dev/null; }

# ── Le service ──
domaine() { if launchctl print "gui/$(id -u)" > /dev/null 2>&1; then echo "gui/$(id -u)"; else echo "user/$(id -u)"; fi; }
tourne() { launchctl print "$(domaine)/$NOM" > /dev/null 2>&1; }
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
  local essais=0
  until repond; do
    essais=$((essais + 1))
    if [ $essais -ge 180 ]; then
      tail -30 "$CONSOLE" >&2
      refuser "il ne répond pas après trois minutes : voir $CONSOLE"
    fi
    sleep 1
  done
}

# Ce que launchd lance. Rien de l'environnement d'un terminal ni de celui de l'autre PO n'y entre.
servir() {
  ulimit -n 10240 2> /dev/null || true
  cd "$DOSSIER"
  exec env -i HOME="$HOME" USER="$(id -un)" LOGNAME="$(id -un)" TMPDIR="${TMPDIR:-/tmp}" LANG="${LANG:-fr_FR.UTF-8}" \
    PATH="$(cat "$DOSSIER/chemin")" SSH_AUTH_SOCK="${SSH_AUTH_SOCK:-}" PO_APP_DIR="$DOSSIER" RUST_LOG=info \
    "$DOSSIER/bin/orchestrator" --config "$CONFIG" serve --leptos-only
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
  dossier="$(cd "$1" 2> /dev/null && pwd)" || refuser "$1 n'est pas un dossier"
  nom="$(basename "$dossier")"
  # `projects/x/backend` : « backend » ne dirait pas de quoi.
  case "$nom" in backend | frontend | server | web | app) nom="$(basename "$(dirname "$dossier")") $nom" ;; esac
  entrer
  if demander GET '/api/projects?limit=100' | grep -qF "\"root_path\":$(entre_guillemets "$dossier")"; then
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
  local port="$1"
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
    echo "  backend: obrain"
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
  local port="" ouvrir=1 projets=() source un
  while [ $# -gt 0 ]; do
    case "$1" in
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

  dire "== Je pose le prochain PO dans $DOSSIER"
  mkdir -p "$DOSSIER"
  service
  [ -f "$CONFIG" ] || configurer "$port"
  arreter
  printf '%s' "$PATH" > "$DOSSIER/chemin"
  rm -rf "${DOSSIER:?}/bin" "${DOSSIER:?}/ecrans"
  cp -R "$source/bin" "$source/ecrans" "$DOSSIER/"
  cp "$source/version" "$DOSSIER/version"
  cp "$0" "$DOSSIER/po-next"
  chmod 700 "$DOSSIER/po-next"
  dire "== Je le démarre (port $(port))"
  demarrer
  if [ ${#projets[@]} -gt 0 ]; then
    dire "== Les projets"
    for un in "${projets[@]}"; do projet "$un"; done
  fi
  etat
  dire ""
  dire "L'arrêter : ~/.po-next/po-next arreter     L'enlever : ~/.po-next/po-next desinstaller"
  [ -z "$ouvrir" ] || open "$(adresse)/"
}

etat() {
  dire ""
  if tourne && repond; then dire "Le prochain PO répond : $(adresse)"; else dire "Le prochain PO est arrêté (po-next demarrer)"; fi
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
  ouvrir) demarrer; open "$(adresse)/" ;;
  etat) etat ;;
  demarrer) demarrer; etat ;;
  arreter) arreter; dire "Arrêté." ;;
  journal) tail -n 100 -F "$CONSOLE" ;;
  projet) demarrer; projet "${2:?po-next projet <dossier>}" ;;
  servir) servir ;;
  desinstaller) desinstaller "${2:-}" ;;
  *) refuser "commande inconnue : $1" ;;
esac
