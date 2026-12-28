#!/usr/bin/env bash
# Parité des lectures REST (porte G6) entre un Neo4j jetable et sa copie dans Obrain, puis entre cette copie et
# le Neo4j vide à qui elle est rendue (porte G10).
#
#   NEO4J_URI=… MEILISEARCH_URL=… MEILISEARCH_KEY=… tests/parite/parite.sh <orchestrator> <dossier> [retour]
#
# Le Neo4j a les index de `index.cypher`. Sans `retour`, il est rempli, jamais vidé : ce n'est celui de personne.
# Avec, il doit être vide, et le dossier garder la copie d'un passage sans. Le dossier garde aussi les journaux des
# serveurs, les relevés et les tableaux des écarts.
set -euo pipefail

SERVEUR="$(realpath "$1")"
mkdir -p "$2/maison"
DOSSIER="$(cd "$2" && pwd)"
BANC="$(cd "$(dirname "$0")" && pwd)"
RACINE="$(cd "$BANC/../.." && pwd)"
PORT="${PORT:-18080}" PORT_COPIE="${PORT_COPIE:-18081}"
VECTEURS="${VECTEURS:-18181}"
URL="http://127.0.0.1:$PORT" URL_COPIE="http://127.0.0.1:$PORT_COPIE"

case "${NEO4J_URI:?}" in
  *:7687 | *:7687/) echo "refusé : $NEO4J_URI est le port d'un Neo4j qui sert" >&2; exit 1 ;;
esac
cat > "$DOSSIER/config.yaml" <<YAML
setup_completed: true
server:
  port: $PORT
  bind_addr: "127.0.0.1"
  serve_frontend: false
# Le compte que parite_rest.py nomme. PO n'ouvre une conversation que pour une personne connue.
auth:
  jwt_secret: "$(printf 'banc%.0s' {1..16})"
  root_account:
    email: banc@example.com
    name: Banc
    password_hash: banc-du-depot
YAML

python3 "$BANC/vecteurs_d_essai.py" "$VECTEURS" &
python3 "$BANC/modele_d_essai.py" 18182 &
# Sur un échec, ce que les serveurs en ont dit : une réponse 500 tait sa cause.
partir() {
  local etat=$?
  kill $(jobs -p) 2> /dev/null || true
  [ "$etat" = 0 ] || { sed 's/\x1b\[[0-9;]*m//g' "$DOSSIER"/*.log | grep ' ERROR ' | tail -20 | cut -c1-600 >&2 || true; }
}
trap partir EXIT
# Synchroniser tout le dépôt dans Neo4j dépasse la minute qu'une requête a d'ordinaire.
export HTTP_REQUEST_TIMEOUT_SECS=1800
export EMBEDDING_PROVIDER=http EMBEDDING_URL="http://127.0.0.1:$VECTEURS/v1/embeddings"

# lancer <port> <journal> [VARIABLE=valeur…] : un serveur, dès qu'il répond.
lancer() {
  local port="$1" journal="$DOSSIER/$2.log"; shift 2
  (cd "$DOSSIER" && exec env HOME="$DOSSIER/maison" "$@" "$SERVEUR" serve --port "$port") > "$journal" 2>&1 &
  PO["$port"]=$!
  for _ in $(seq 600); do
    curl -sf "http://127.0.0.1:$port/health" > /dev/null && return
    kill -0 "${PO[$port]}" 2> /dev/null || { tail -50 "$journal" >&2; exit 1; }
    sleep 1
  done
  echo "le serveur ne répond pas ($journal)" >&2; exit 1
}
declare -A PO
arreter() { local port; for port in "$@"; do kill "${PO[$port]}"; wait "${PO[$port]}" 2> /dev/null || true; done; }

# calme <journal> <url> : le serveur range au démarrage ce qui a vieilli, et le dit : il a fini quand son journal se
# tait. L'analyse du code, elle, ne dit rien tant qu'elle dure.
calme() {
  local journal="$DOSSIER/$1.log" taille=-1 depuis=0
  banc attendre "$2"
  for _ in $(seq 300); do
    if [ "$(stat -c %s "$journal")" = "$taille" ]; then
      depuis=$((depuis + 1)); [ "$depuis" -ge 15 ] && return
    else
      taille="$(stat -c %s "$journal")" depuis=0
    fi
    sleep 1
  done
  echo "le journal ne se tait pas ($journal)" >&2
}

banc() { python3 "$BANC/parite_rest.py" "$@"; }

DEPOT="$(python3 "$BANC/depot.py" "$RACINE" "$DOSSIER" "${3:-}")"
if [ "${3:-}" = retour ]; then
  # La base copiée reçoit un second monde, écrit sur Obrain seul ; puis tout revient.
  lancer "$PORT_COPIE" avant STORAGE_BACKEND=obrain STORAGE_OBRAIN_PATH="$DOSSIER/base"; calme avant "$URL_COPIE"
  banc peupler "$URL_COPIE" "$DEPOT" "$DOSSIER/monde-bis.json" -bis
  arreter "$PORT_COPIE"
  # Un démarrage de plus : ce qu'il range ou recalcule est fait avant que tout revienne, et non deux fois après.
  lancer "$PORT_COPIE" avant-rangee STORAGE_BACKEND=obrain STORAGE_OBRAIN_PATH="$DOSSIER/base"; calme avant-rangee "$URL_COPIE"
  banc completer "$URL_COPIE" "$DOSSIER/monde-bis.json"
  arreter "$PORT_COPIE"
  cp -r "$DOSSIER/base" "$DOSSIER/temoin"
  lancer "$PORT" rendue STORAGE_BACKEND=default STORAGE_OBRAIN_PATH="$DOSSIER/base" STORAGE_MIGRATION_FROM=obrain
  grep -q "storage way back: Neo4j holds all" "$DOSSIER/rendue.log" ||
    { echo "rien n'est revenu :" >&2; tail -50 "$DOSSIER/rendue.log" >&2; exit 1; }
  # La même base, comme elle était, servie par Obrain au même moment.
  lancer "$PORT_COPIE" temoin STORAGE_BACKEND=obrain STORAGE_OBRAIN_PATH="$DOSSIER/temoin"
  calme rendue "$URL"; calme temoin "$URL_COPIE"
  for monde in monde monde-bis; do
    banc relever "$URL_COPIE" "$DOSSIER/$monde.json" "$DOSSIER/$monde-avant.json"
    banc relever "$URL" "$DOSSIER/$monde.json" "$DOSSIER/$monde-rendu.json"
  done
  arreter "$PORT" "$PORT_COPIE"
  etat=0
  for monde in monde monde-bis; do
    banc comparer "$DOSSIER/$monde-rendu.json" "$DOSSIER/$monde-avant.json" "$DOSSIER/$monde-retour.md" || etat=1
  done
  exit $etat
fi

lancer "$PORT" source; calme source "$URL"
banc peupler "$URL" "$DEPOT" "$DOSSIER/monde.json"
arreter "$PORT"
# Un démarrage de plus, pour que la copie parte d'une base rangée comme la source le sera.
lancer "$PORT" source-rangee; calme source-rangee "$URL"
banc completer "$URL" "$DOSSIER/monde.json"
arreter "$PORT"
# Son journal garde les lectures, que `repeter` pose de nouveau.
lancer "$PORT_COPIE" copie STORAGE_BACKEND=obrain STORAGE_OBRAIN_PATH="$DOSSIER/base" STORAGE_MIGRATION_FROM=default \
  RUST_LOG=info,tower_http=debug
grep -q '"storage_backend":"obrain"\|storage backend: obrain' "$DOSSIER/copie.log" ||
  { echo "la copie n'est pas servie :" >&2; tail -50 "$DOSSIER/copie.log" >&2; exit 1; }
# La source repart au même moment : ce qui s'use avec le temps s'use autant des deux côtés.
lancer "$PORT" source-relue
calme copie "$URL_COPIE"; calme source-relue "$URL"
banc relever "$URL_COPIE" "$DOSSIER/monde.json" "$DOSSIER/copie.json"
banc relever "$URL" "$DOSSIER/monde.json" "$DOSSIER/source.json"
arreter "$PORT" "$PORT_COPIE"
banc comparer "$DOSSIER/source.json" "$DOSSIER/copie.json" "$DOSSIER/rapport.md"
