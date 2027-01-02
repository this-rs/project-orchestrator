#!/usr/bin/env bash
# Sélecteur T02 — lot 1 (port de lecture scopée des tâches). Un nom par corpus, une invocation
# cargo par corpus, --locked, 1 job. Le même script sert en local et en CI
# (.github/workflows/t02-lot1.yml) : la liste des corpus n'existe qu'ici.
#
#   scripts/t02-selecteur.sh --list
#   scripts/t02-selecteur.sh all               # les cinq corpus Rust (aucun service, aucune base)
#   scripts/t02-selecteur.sh port filtre       # un ou plusieurs corpus
#   scripts/t02-selecteur.sh neo4j             # le témoin Neo4j JETABLE (docker) ; jamais dans « all »
#
# Variables : T02_OFFLINE=1 ajoute --offline (cache isolé local). Rien ne monte de route : le
# drapeau PO_THIS_MOUNT doit être ABSENT, sinon le script refuse de tourner.
set -euo pipefail

# Un seul jeu de features pour les cinq corpus : une seule compilation, réutilisée.
FEATURES="obrain-backend,mock-store,this-mount"

if [ -n "${PO_THIS_MOUNT:-}" ]; then
  echo "refus : PO_THIS_MOUNT est posé ; aucun témoin T02 ne monte ni n'active de route" >&2
  exit 2
fi

CARGO_FLAGS=(--locked --jobs 1)
if [ "${T02_OFFLINE:-0}" = 1 ]; then CARGO_FLAGS+=(--offline); fi

liste() {
  cat <<'EOF'
port        t02_port_scoped_ouvert                      12  port scopé Obrain réel, tri, pages, réaffiliation
schema      t02_queryschema_tri                          7  descripteur effectif et QuerySchema du pin
hote        t02_host_lecture                             7  chemin hôte : pagination, drapeau, garde d'accès
filtre      t02_filtre_hote                              8  filtre plan Eq, autorité explicite, un seul appel
adaptateur  t02_adapter_plan_read t02_raccord_lecture  >=1  adaptateur de lecture (18 tests comptés à la source)
neo4j       t02_neo4j_typed_sort                   ignoré   Neo4j jetable (docker), explicite seulement
EOF
}

# lancer <nom> <attendu> <test>... : <attendu> est un total exact, ou >=N ; un test filtré ou
# retiré en silence fait échouer l'étape (un run vert qui n'a rien exécuté est l'échec à éviter).
lancer() {
  local nom="$1" attendu="$2"; shift 2
  local args=() log total
  for t in "$@"; do args+=(--test "$t"); done
  log="$(mktemp)"
  echo "== corpus ${nom} : $* (attendu ${attendu})"
  cargo test "${CARGO_FLAGS[@]}" --features "$FEATURES" "${args[@]}" 2>&1 | tee "$log"
  if grep -q '^test result: FAILED' "$log"; then
    echo "corpus ${nom} : un test a échoué" >&2; exit 1
  fi
  total="$(awk '/^test result: ok\./ { s += $4 } END { print s + 0 }' "$log")"
  case "$attendu" in
    '>='*) [ "$total" -ge "${attendu#>=}" ] || { echo "corpus ${nom} : ${total} réussis, ${attendu} attendus" >&2; exit 1; } ;;
    *)     [ "$total" -eq "$attendu" ]       || { echo "corpus ${nom} : ${total} réussis, ${attendu} attendus" >&2; exit 1; } ;;
  esac
  echo "== corpus ${nom} : ${total} réussis"
}

corpus() {
  case "$1" in
    port)       lancer port 12 t02_port_scoped_ouvert ;;
    schema)     lancer schema 7 t02_queryschema_tri ;;
    hote)       lancer hote 7 t02_host_lecture ;;
    filtre)     lancer filtre 8 t02_filtre_hote ;;
    adaptateur) lancer adaptateur '>=1' t02_adapter_plan_read t02_raccord_lecture ;;
    neo4j)      exec "$(dirname "$0")/t02-neo4j-jetable.sh" ;;
    *) echo "corpus inconnu : $1 (voir --list)" >&2; exit 2 ;;
  esac
}

[ "$#" -gt 0 ] || { liste; exit 2; }
case "$1" in
  --list) liste ;;
  all)    for c in port schema hote filtre adaptateur; do corpus "$c"; done ;;
  *)      for c in "$@"; do corpus "$c"; done ;;
esac
