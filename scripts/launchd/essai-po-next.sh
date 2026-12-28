#!/bin/bash
# L'archive du prochain PO, essayée comme on s'en sert : posée, un projet lu, arrêtée, reprise, mise à jour, enlevée.
# Pour un Mac qui n'a pas de PO : celui de la CI (.github/workflows/po-next-mac.yml).
#
#   scripts/launchd/essai-po-next.sh <po-next-mac.tar.gz> <dossier d'un projet>
set -euo pipefail
archive="$1" depot="$(cd "$2" && pwd)"
ici="$(mktemp -d)" PO="$HOME/.po-next/po-next" CONFIG="$HOME/.po-next/config.yaml"
dire() { printf '\n== %s\n' "$*"; }
rater() { echo "RATÉ : $*" >&2; exit 1; }
[ ! -e "$HOME/.po-next" ] || rater "un PO est déjà posé ici"

# Ce qui est à l'autre PO et à Claude Code : le même avant et après.
AUTRE="$HOME/Library/Application Support/project-orchestrator"
mkdir -p "$AUTRE" "$HOME/.claude"
echo 'le coffre du premier' > "$AUTRE/vault.json"
echo '{}' > "$HOME/.claude.json"
echo '{"mcpServers":{"project-orchestrator":{"command":"/premier/mcp_server"}}}' > "$HOME/.claude/mcp.json"
empreinte() { (cd "$HOME" && find "$AUTRE" .claude .claude.json -type f -exec shasum {} + | sort); }
avant="$(empreinte)"

tar xzf "$archive" -C "$ici"
dire "Poser"
"$ici/po-next/installer" --port 16680 --projet "$depot" --sans-ouvrir
base=http://127.0.0.1:16680
passe="$(sed -n 's/^    password_hash: "\(.*\)"$/\1/p' "$CONFIG")"
[ "$(stat -f %Lp "$CONFIG")" = 600 ] || rater "la configuration, qui a des secrets, se lit par d'autres"

jeton() {
  curl -sf -H 'Content-Type: application/json' -d "{\"email\":\"$(id -un)@po.next\",\"password\":\"$passe\"}" \
    $base/auth/login | sed -n 's/.*"token":"\([^"]*\)".*/\1/p'
}
lire() { curl -sf -H "Authorization: Bearer $JETON" "$base$1"; }
JETON="$(jeton)"
[ -n "$JETON" ] || rater "la connexion"

dire "Les écrans sont ceux en Leptos"
curl -sfL $base/ | grep -qi 'wasm' || rater "la page n'est pas celle des écrans en Leptos"
[ "$(curl -s -o /dev/null -w '%{http_code}' $base/api/projects)" = 401 ] || rater "les projets se lisent sans compte"

dire "Le projet se lit"
slug="$(lire '/api/projects?limit=5' | sed -n 's/.*"slug":"\([^"]*\)".*/\1/p')"
[ -n "$slug" ] || rater "le projet n'est pas là"
essais=0
until lire "/api/projects/$slug/code/map" | grep -q '"kind":"folder"'; do
  essais=$((essais + 1))
  [ $essais -lt 60 ] || rater "aucun dossier du code après dix minutes"
  sleep 10
done
lire "/api/projects/$slug/code/map" | cut -c1-600
echo

dire "Arrêter, reprendre : le projet est encore là"
"$PO" arreter
! curl -s -m 2 -o /dev/null $base/health || rater "il répond encore"
"$PO" demarrer > /dev/null
JETON="$(jeton)"
lire '/api/projects?limit=5' | grep -q "\"slug\":\"$slug\"" || rater "le projet n'a pas survécu à un arrêt"

dire "Mettre à jour : les réglages et le projet restent"
"$ici/po-next/installer" --projet "$depot" --sans-ouvrir | tee "$ici/dit"
grep -q 'déjà là' "$ici/dit" || rater "la mise à jour a fait un deuxième projet"
grep -q "\"$passe\"" "$CONFIG" || rater "le mot de passe a changé"

dire "L'enlever : rien ne reste, et rien d'autre n'a bougé"
"$PO" desinstaller --oui
[ ! -e "$HOME/.po-next" ] || rater "son dossier est encore là"
! launchctl print "gui/$(id -u)/dev.this-rs.po-next" > /dev/null 2>&1 || rater "son service est encore là"
[ "$avant" = "$(empreinte)" ] || { diff <(echo "$avant") <(empreinte) || true; rater "ce qui est à l'autre PO a changé"; }
dire "Tout est bon"
