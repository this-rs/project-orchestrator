#!/usr/bin/env bash
# Parité des lectures REST (porte G6) entre un Neo4j jetable et sa copie dans Obrain.
#
#   NEO4J_URI=… MEILISEARCH_URL=… MEILISEARCH_KEY=… tests/parite/parite.sh <orchestrator> <dossier de travail>
#
# Le Neo4j est rempli, jamais vidé : ce n'est celui de personne. Il a déjà les index de `index.cypher`. Le dossier
# garde les journaux des serveurs, les deux relevés et le tableau des écarts.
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
trap 'kill $(jobs -p) 2> /dev/null || true' EXIT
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

# Le serveur range au démarrage ce qui a vieilli, et le dit : il a fini quand son journal se tait.
calme() {
  local journal="$DOSSIER/$1.log" taille=-1 depuis=0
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

lancer "$PORT" source; calme source
banc peupler "$URL" "$RACINE" "$DOSSIER/monde.json"
arreter "$PORT"
# Un démarrage de plus, pour que la copie parte d'une base rangée comme la source le sera.
lancer "$PORT" source-rangee; calme source-rangee
arreter "$PORT"
lancer "$PORT_COPIE" copie STORAGE_BACKEND=obrain STORAGE_OBRAIN_PATH="$DOSSIER/base" STORAGE_MIGRATION_FROM=default
grep -q '"storage_backend":"obrain"\|storage backend: obrain' "$DOSSIER/copie.log" ||
  { echo "la copie n'est pas servie :" >&2; tail -50 "$DOSSIER/copie.log" >&2; exit 1; }
# La source repart au même moment : ce qui s'use avec le temps s'use autant des deux côtés.
lancer "$PORT" source-relue
calme copie; calme source-relue
banc relever "$URL_COPIE" "$DOSSIER/monde.json" "$DOSSIER/copie.json"
banc relever "$URL" "$DOSSIER/monde.json" "$DOSSIER/source.json"
arreter "$PORT" "$PORT_COPIE"
banc comparer "$DOSSIER/source.json" "$DOSSIER/copie.json" "$DOSSIER/rapport.md"
