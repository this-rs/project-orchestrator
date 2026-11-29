#!/usr/bin/env bash
# Pipeline T02 — Neo4j JETABLE et DÉDIÉ. Démarre un conteneur neuf sur un port libre de
# 127.0.0.1, avec un mot de passe aléatoire, lance le témoin ignoré, puis supprime le
# conteneur. Jamais de base existante : le témoin refuse une base non vide.
#
# Non exécuté dans ce lot. Usage (depuis la racine du dépôt) :
#   scripts/t02-neo4j-jetable.sh
set -euo pipefail

command -v docker >/dev/null 2>&1 || { echo "docker requis" >&2; exit 2; }
command -v openssl >/dev/null 2>&1 || { echo "openssl requis" >&2; exit 2; }

IMAGE="${T02_NEO4J_IMAGE:-neo4j:5.26.20}"
NAME="po-t02-$(openssl rand -hex 4)"
PORT="$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')"
PASSWORD="$(openssl rand -hex 16)"

cleanup() { docker rm -f "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT

# Le mot de passe n'est jamais affiché ; il ne sort que vers le témoin, par l'environnement.
docker run -d --rm --name "$NAME" \
  -p "127.0.0.1:${PORT}:7687" \
  -e "NEO4J_AUTH=neo4j/${PASSWORD}" \
  "$IMAGE" >/dev/null

ready=0
for _ in $(seq 1 120); do
  if docker exec "$NAME" cypher-shell -u neo4j -p "$PASSWORD" 'RETURN 1' >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 1
done
[ "$ready" = 1 ] || { echo "Neo4j jetable ne répond pas" >&2; exit 3; }

T02_FRESH_NEO4J_PORT="$PORT" T02_FRESH_NEO4J_PASSWORD="$PASSWORD" \
  cargo test --locked --offline --jobs 1 \
    --features obrain-backend,mock-store,this-mount \
    --test t02_neo4j_typed_sort -- --ignored --nocapture
