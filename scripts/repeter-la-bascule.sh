#!/bin/bash
# Répéter la bascule vers Obrain sur une copie de la vraie base (portes G7 à G10, docs/migration/GATES.md).
#
#   scripts/repeter-la-bascule.sh <orchestrator> <dossier> [<journal>]
#
# <orchestrator> est compilé avec `--features obrain-backend`. <dossier> n'existe pas encore : il gardera la base
# Obrain, les journaux et les mesures (`repetition.md`). <journal> est celui d'un jour de PO, gardé avec
# `RUST_LOG=info,tower_http=debug` : ses lectures sont posées aux deux bases. Sans lui, tout est copié, rendu et comparé.
#
# PO est arrêté avant, et repart dès que le script le dit : les conteneurs de Neo4j et de Meilisearch ne s'arrêtent que
# le temps de copier leurs données. Tout le reste se joue sur ces copies, que le script enlève à la fin.
#
#   NEO4J, MEILISEARCH           les conteneurs, s'ils ont d'autres noms que ceux de docker-compose.yml
#   NEO4J_USER, NEO4J_PASSWORD   si le mot de passe a changé depuis la création du conteneur
#   MEILISEARCH_KEY              de même
#   JUSQU_AU_BOUT=1              ils ne repartent qu'à la fin : Docker a besoin de moitié moins de mémoire
#   AVANT_LE_RETOUR=<fichier>    du Cypher pour le Neo4j vide qui recevra tout ; la CI y met `tests/parite/index.cypher`
#
# Le bash d'un Mac est le 3.2.
set -euo pipefail

VRAI_NEO4J="${NEO4J:-orchestrator-neo4j}" VRAI_MEILISEARCH="${MEILISEARCH:-orchestrator-meilisearch}"
COPIE_NEO4J=po-repetition-neo4j COPIE_MEILISEARCH=po-repetition-meilisearch
RACINE="$(cd "$(dirname "$0")/.." && pwd)"
umask 077
PRIVE="$(mktemp -d)"
ARRETES=

dire() { printf '\n== %s\n' "$*"; }
refuser() { echo "refusé : $*" >&2; exit 1; }

enlever() {
  docker rm -f -v "$COPIE_NEO4J" "$COPIE_MEILISEARCH" > /dev/null 2>&1 || true
  docker volume rm "$COPIE_NEO4J" "$COPIE_MEILISEARCH" > /dev/null 2>&1 || true
}
# Un arrêt que Ctrl-C a coupé finit d'abord : un conteneur qui s'arrête encore ne repartirait pas.
repartir() {
  [ -n "$ARRETES" ] || return 0
  if docker stop -t 300 "$VRAI_NEO4J" "$VRAI_MEILISEARCH" > /dev/null &&
    docker start "$VRAI_NEO4J" "$VRAI_MEILISEARCH" > /dev/null && attendre "$VRAI_NEO4J" "$VRAI_MEILISEARCH"; then
    dire "Les vrais conteneurs répondent de nouveau, après $((SECONDS - ARRETES)) s : PO peut repartir"
    ARRETES=
  else
    echo "à relancer à la main : docker start $VRAI_NEO4J $VRAI_MEILISEARCH" >&2
    return 1
  fi
}
finir() {
  local etat=$?
  # Un deuxième Ctrl-C laisserait les vrais conteneurs arrêtés.
  trap '' INT TERM HUP
  enlever
  repartir || etat=1
  rm -rf "$PRIVE"
  exit "$etat"
}

# reglage <conteneur> <nom> : ce que le conteneur a reçu à sa création.
reglage() { sed -n "s/^$2=//p" "$PRIVE/$1" | head -1; }
# Le compte passe par l'environnement : rien n'en paraît dans la liste des processus.
cypher() { docker exec -i -e NEO4J_USERNAME -e NEO4J_PASSWORD "$1" cypher-shell --format plain; }
# attendre <conteneur de Neo4j> <conteneur de Meilisearch> : jusqu'à ce que les deux répondent.
attendre() {
  local essais=0
  until echo 'RETURN 1;' | cypher "$1" > /dev/null 2>&1 &&
    docker exec "$2" curl -sf -m 5 http://127.0.0.1:7700/health > /dev/null 2>&1; do
    essais=$((essais + 1))
    if [ $essais -ge 300 ] || [ "$(docker inspect -f '{{.State.Running}}' "$1")" != true ]; then
      docker logs --tail 40 "$1" >&2
      echo "$1 ou $2 ne répond pas" >&2
      return 1
    fi
    sleep 2
  done
}
# En Ko : ce que prennent les données d'un conteneur, où des fichiers vont et viennent, et ce que `df -kP` dit de libre.
pris() { { docker exec "$1" du -sk "$2" || true; } | cut -f1; }
libre() { awk 'NR == 2 { print $4 }'; }
en_go() { echo "$((($1 + 1048575) / 1048576)) Go"; }

# Ce qu'une copie de Neo4j peut prendre, en Mo : ce que les autres conteneurs laissent. Au-delà, le système tuerait l'un
# d'eux, le vrai Neo4j peut-être.
memoire() {
  local total sauf='' reste
  total="$(docker info -f '{{.MemTotal}}')"
  [ -z "${JUSQU_AU_BOUT:-}" ] || sauf=" $VRAI_NEO4J $VRAI_MEILISEARCH "
  reste="$(docker stats --no-stream --format '{{.Name}} {{.MemUsage}}' | awk -v total="$total" -v sauf="$sauf" '
    index(sauf, " " $1 " ") { next }
    { unite = nombre = $2; gsub(/[0-9.]/, "", unite); gsub(/[A-Za-z]/, "", nombre)
      pris += nombre * (unite == "GiB" ? 1024 : unite == "MiB" ? 1 : unite == "KiB" ? 1 / 1024 : 0) }
    END { printf "%d", total / 1048576 - pris - 1536 }')"
  [ "$reste" -ge 4096 ] || refuser "Docker n'a que $reste Mo pour une copie de Neo4j, qui en demande 4096." \
    "Lui en donner plus, ou poser JUSQU_AU_BOUT=1 : les vrais conteneurs ne repartiront qu'à la fin"
  [ "$reste" -le 8192 ] || reste=8192
  echo "$reste"
}

# copier <conteneur> <chemin> <volume> : ses données, dans un volume ou dans le conteneur lui-même.
copier() {
  local image volumes
  image="$(docker inspect -f '{{.Image}}' "$1")"
  volumes="$(docker inspect -f ' {{range .Mounts}}{{.Destination}} {{end}}' "$1")"
  docker volume create "$3" > /dev/null
  case "$volumes" in
    *" $2 "*) docker run --rm --volumes-from "$1:ro" -v "$3:/copie" --entrypoint cp "$image" -a "$2/." /copie/ ;;
    *) docker cp "$1:$2/." - | docker run --rm -i -v "$3:/copie" --entrypoint tar "$image" -xf - -C /copie ;;
  esac
}

# Un Neo4j et un Meilisearch comme les vrais, sur les volumes de la copie.
demarrer() {
  docker run -d --name "$COPIE_NEO4J" -v "$COPIE_NEO4J:/data" -p 127.0.0.1:27687:7687 --memory "${MEMOIRE}m" \
    --env-file "$PRIVE/copie-neo4j" -e NEO4J_AUTH -e NEO4J_server_memory_heap_max__size="$((MEMOIRE / 2))m" \
    -e NEO4J_server_memory_pagecache_size="$((MEMOIRE / 4))m" \
    "$(docker inspect -f '{{.Image}}' "$VRAI_NEO4J")" > /dev/null
  docker run -d --name "$COPIE_MEILISEARCH" -v "$COPIE_MEILISEARCH:/meili_data" -p 127.0.0.1:27700:7700 \
    --env-file "$PRIVE/$VRAI_MEILISEARCH" "$(docker inspect -f '{{.Image}}' "$VRAI_MEILISEARCH")" > /dev/null
  attendre "$COPIE_NEO4J" "$COPIE_MEILISEARCH"
}

trap 'rm -rf "$PRIVE"' EXIT
[ $# -ge 2 ] && [ $# -le 3 ] || { awk 'NR > 1 { if (!sub(/^# ?/, "")) exit; print }' "$0" >&2; exit 2; }
[ -x "$1" ] || refuser "$1 n'est pas un programme"
[ -z "${3:-}" ] || [ -r "$3" ] || refuser "$3 ne se lit pas"
[ ! -e "$2" ] || refuser "$2 existe déjà"
docker info > /dev/null 2>&1 || refuser "Docker ne répond pas"
for conteneur in "$VRAI_NEO4J" "$VRAI_MEILISEARCH"; do
  [ "$(docker inspect -f '{{.State.Running}}' "$conteneur" 2> /dev/null)" = true ] ||
    refuser "le conteneur $conteneur ne tourne pas"
  docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$conteneur" > "$PRIVE/$conteneur"
done
grep -vE '_memory_|^NEO4J_AUTH=' "$PRIVE/$VRAI_NEO4J" > "$PRIVE/copie-neo4j"

NEO4J_AUTH="$(reglage "$VRAI_NEO4J" NEO4J_AUTH)"
NEO4J_USER="${NEO4J_USER:-${NEO4J_AUTH%%/*}}" NEO4J_PASSWORD="${NEO4J_PASSWORD:-${NEO4J_AUTH#*/}}"
[ -n "$NEO4J_PASSWORD" ] || refuser "donner NEO4J_USER et NEO4J_PASSWORD"
[ "$NEO4J_AUTH" = none ] || NEO4J_AUTH="$NEO4J_USER/$NEO4J_PASSWORD"
NEO4J_USERNAME="$NEO4J_USER"
MEILISEARCH_KEY="${MEILISEARCH_KEY:-$(reglage "$VRAI_MEILISEARCH" MEILI_MASTER_KEY)}"
export NEO4J_AUTH NEO4J_USER NEO4J_USERNAME NEO4J_PASSWORD MEILISEARCH_KEY

# Une copie prise pendant que PO écrit ne serait celle d'aucun instant, et il perdrait sa base au milieu d'un travail.
RELIES="$(echo "CALL dbms.listConnections() YIELD connector, userAgent
  WITH connector, coalesce(userAgent, '?') AS qui WHERE connector = 'bolt' AND NOT qui CONTAINS 'cypher-shell'
  RETURN qui, count(*);" | cypher "$VRAI_NEO4J" | tail -n +2)" || refuser "$VRAI_NEO4J ne répond pas"
[ -z "$RELIES" ] || refuser "arrêter PO d'abord. Encore reliés à $VRAI_NEO4J : $RELIES"

trap finir EXIT
trap 'exit 130' INT TERM HUP
enlever
MEMOIRE="$(memoire)"
DONNEES="$(pris "$VRAI_NEO4J" /data)" DOCUMENTS="$(pris "$VRAI_MEILISEARCH" /meili_data)"
CHEZ_DOCKER="$(docker exec "$VRAI_NEO4J" df -kP /data | libre)"
[ "$CHEZ_DOCKER" -gt $(((DONNEES + DOCUMENTS) * 6 / 5)) ] ||
  refuser "$(en_go $((DONNEES + DOCUMENTS))) à copier, et Docker n'a plus que $(en_go "$CHEZ_DOCKER")"
mkdir -p "$2"
DOSSIER="$(cd "$2" && pwd)"
# Les copies, puis la base Obrain et une deuxième pendant le retour. Neo4j garde aussi un journal, qu'elles n'ont pas.
IL_FAUT=$((DONNEES + DOCUMENTS + 3 * $(pris "$VRAI_NEO4J" /data/databases))) ICI="$(df -kP "$DOSSIER" | libre)"
[ "$ICI" -gt $IL_FAUT ] || refuser "il faut $(en_go $IL_FAUT) de libre là où est $DOSSIER, et il y en a $(en_go "$ICI")"
# PO raccourcit son journal quand il repart (`scripts/launchd/po-supervise.sh`).
JOURNAL="${3:+$DOSSIER/jour.log}"
[ -z "$JOURNAL" ] || cp "$3" "$JOURNAL"
# Un Mac laissé seul s'endort.
! command -v caffeinate > /dev/null || caffeinate -i -w $$ &

dire "Copier les données : $(en_go "$DONNEES") de Neo4j, $(en_go "$DOCUMENTS") de Meilisearch"
# Depuis quand ils sont arrêtés.
ARRETES=$SECONDS
docker stop -t 300 "$VRAI_NEO4J" "$VRAI_MEILISEARCH" > /dev/null
copier "$VRAI_NEO4J" /data "$COPIE_NEO4J"
copier "$VRAI_MEILISEARCH" /meili_data "$COPIE_MEILISEARCH"
[ -n "${JUSQU_AU_BOUT:-}" ] || repartir
demarrer

export NEO4J_URI=bolt://127.0.0.1:27687 MEILISEARCH_URL=http://127.0.0.1:27700
PROGRAMME="$1" ETAT=0
repeter() { python3 "$RACINE/tests/parite/parite_rest.py" repeter "$1" "$PROGRAMME" "$DOSSIER" ${2:+"$2"}; }
dire "Copier la base dans Obrain, relire, comparer"
repeter copie
if [ -n "$JOURNAL" ]; then
  dire "Poser les lectures du journal aux deux bases"
  repeter lectures "$JOURNAL" || ETAT=1
fi

dire "Tout rendre à un Neo4j et à un Meilisearch vides"
enlever
demarrer
[ -z "${AVANT_LE_RETOUR:-}" ] || cypher "$COPIE_NEO4J" < "$AVANT_LE_RETOUR"
repeter retour "$JOURNAL" || ETAT=1

dire "Fini : $DOSSIER/repetition.md. La base Obrain, dans le même dossier, peut être supprimée avec lui"
exit $ETAT
