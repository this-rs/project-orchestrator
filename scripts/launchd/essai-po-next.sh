#!/bin/bash
# L'archive du prochain PO, essayée comme on s'en sert : posée, un projet lu, arrêtée, reprise, mise à jour, enlevée.
# Pour un Mac qui n'a pas de PO : celui de la CI (.github/workflows/po-next-mac.yml).
#
#   scripts/launchd/essai-po-next.sh <po-next-mac.tar.gz> <dossier d'un projet> [<neo4j>]
#
# <neo4j> est le dossier d'un Neo4j vide qui écoute (NEO4J_URI) : il joue la base de l'autre PO, que l'on montre en copie.
# Un Meilisearch vide (MEILISEARCH_URL, MEILISEARCH_KEY) joue le sien.
set -euo pipefail
archive="$1" depot="$(cd "$2" && pwd)" neo4j="${3:-}"
export SANS_OUVRIR=1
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
! "$ici/po-next/installer" --sans-ouvrir < /dev/null || rater "posé sans dire sur quelle base"
[ ! -e "$HOME/.po-next" ] || rater "un refus a laissé quelque chose"
"$ici/po-next/installer" --base obrain --port 16680 --projet "$depot" --sans-ouvrir
base=http://127.0.0.1:16680
passe="$(sed -n 's/^    password_hash: "\(.*\)"$/\1/p' "$CONFIG")"
[ "$(stat -f %Lp "$CONFIG")" = 600 ] || rater "la configuration, qui a des secrets, se lit par d'autres"

jeton() {
  curl -sf -H 'Content-Type: application/json' -d "{\"email\":\"$(id -un)@po.next\",\"password\":\"$passe\"}" \
    $base/auth/login | sed -n 's/.*"token":"\([^"]*\)".*/\1/p'
}
montre() { case "$(lire "$1")" in *"$2"*) return 0 ;; esac; return 1; }
lire() { curl -sf -H "Authorization: Bearer $JETON" "$base$1"; }
JETON="$(jeton)"
[ -n "$JETON" ] || rater "la connexion"

dire "Les écrans sont ceux en Leptos"
case "$(curl -sfL $base/)" in *wasm*) ;; *) rater "la page n'est pas celle des écrans en Leptos" ;; esac
[ "$(curl -s -o /dev/null -w '%{http_code}' $base/api/projects)" = 401 ] || rater "les projets se lisent sans compte"

dire "Le projet se lit"
slug="$(lire '/api/projects?limit=5' | sed -n 's/.*"slug":"\([^"]*\)".*/\1/p')"
[ -n "$slug" ] || rater "le projet n'est pas là"
essais=0
until montre "/api/projects/$slug/code/map" '"kind":"folder"'; do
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
montre '/api/projects?limit=5' "\"slug\":\"$slug\"" || rater "le projet n'a pas survécu à un arrêt"

dire "Montrer les données de l'autre PO quand elles ne sont pas là : refusé, et l'on revient à sa base"
! NEO4J_URI=bolt://127.0.0.1:9 NEO4J_USER=neo4j NEO4J_PASSWORD=x "$PO" mes-donnees --oui || rater "une base absente a été montrée"
JETON="$(jeton)"
montre '/api/projects?limit=5' "\"slug\":\"$slug\"" || rater "sa base n'est pas revenue après un refus"

if [ -n "$neo4j" ]; then
  cypher() { "$neo4j/bin/cypher-shell" -a "$NEO4J_URI" --format plain "$1"; }
  dire "Montrer les données de l'autre PO, en copie et en lecture seule"
  cypher "CREATE (p:Project {id: '7b0f0c1e-5a55-4a51-9a57-0d1b5a0c0001', name: 'De l autre PO', slug: 'de-l-autre-po',
    root_path: '', paths_declared: true, watch_enabled: false, profile: 'work', created_at: datetime()})
    -[:HAS_PLAN]->(:Plan {id: '7b0f0c1e-5a55-4a51-9a57-0d1b5a0c0002', title: 'Un plan de l autre PO', description: '',
    status: 'in_progress', priority: 5, created_by: 'moi', created_at: datetime()})"
  # Une conversation : elle est dans le Neo4j, et ce qui s'y est dit dans le Meilisearch.
  cypher "MATCH (p:Project {slug: 'de-l-autre-po'}) CREATE (p)-[:HAS_CHAT_SESSION]->(:ChatSession {
    id: '7b0f0c1e-5a55-4a51-9a57-0d1b5a0c0003', title: 'Une conversation de l autre PO', project_slug: 'de-l-autre-po',
    cwd: '/tmp', model: 'un modèle', message_count: 1, created_at: datetime(), updated_at: datetime()})"
  tout="MATCH (n) OPTIONAL MATCH (n)-[r]->() RETURN count(DISTINCT n), count(r), max(size(keys(n)))"
  original="$(cypher "$tout")"
  NEO4J_USER=neo4j NEO4J_PASSWORD=x "$PO" mes-donnees --oui
  JETON="$(jeton)"
  montre '/api/projects?limit=5' '"slug":"de-l-autre-po"' || rater "le projet de l'autre PO n'est pas montré"
  ! montre '/api/projects?limit=5' "\"slug\":\"$slug\"" || rater "les deux bases sont mêlées"
  montre '/api/plans?limit=5' 'Un plan de l autre PO' || rater "le plan de l'autre PO n'est pas montré"
  montre '/api/chat/sessions?limit=5' 'Une conversation de l autre PO' || rater "sa conversation n'est pas montrée"
  [ "$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $JETON" -H 'Content-Type: application/json' \
    -d '{"name":"x"}' $base/api/projects)" = 503 ] || rater "une copie en lecture seule s'écrit"
  ! "$PO" projet "$depot" || rater "un projet se donne à une copie en lecture seule"
  "$PO" ma-base
  JETON="$(jeton)"
  montre '/api/projects?limit=5' "\"slug\":\"$slug\"" || rater "sa base n'est pas revenue"
  ! montre '/api/projects?limit=5' '"slug":"de-l-autre-po"' || rater "la copie est restée"
  [ "$original" = "$(cypher "$tout")" ] || rater "la base de l'autre PO a changé"
  [ -z "$(ls "$HOME/.po-next/tmp" | grep po-disposable || true)" ] || rater "la copie n'a pas été jetée"
fi

dire "Le téléphone : fermé, puis ouvert au réseau, puis refermé"
montre /api/server/addresses '"is_open":false' || rater "il se dit ouvert au réseau sans qu'on l'ait demandé"
"$PO" telephone < /dev/null || true
montre /api/server/addresses '"is_open":false' || rater "il s'est ouvert au réseau sans un oui"
"$PO" telephone --oui
JETON="$(jeton)"
lire /api/server/addresses
echo
# La dernière est une adresse, et non un nom.
ailleurs="$(lire /api/server/addresses | sed -n 's/.*"\(http:[^"]*\)"\].*/\1/p')"
curl -sf -m 5 -o /dev/null "$ailleurs/next/app.webmanifest" || rater "ouvert, il ne répond pas à l'adresse qu'il donne : $ailleurs"
"$PO" telephone fermer
! curl -s -m 5 -o /dev/null "$ailleurs/health" || rater "refermé, il répond encore au réseau"
JETON="$(jeton)"
montre '/api/projects?limit=5' "\"slug\":\"$slug\"" || rater "le projet n'est plus là"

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
