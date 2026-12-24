#!/usr/bin/env bash
# Porte G11 : toutes les suites d'Obrain, plusieurs fois de suite, pour trouver un test qui échoue au hasard.
#
#   scripts/boucle-obrain.sh <passages> [<dossier des journaux>]
#
# Le dossier garde le journal des passages qui ont échoué. Le script dit quels tests ont échoué, et combien de fois ;
# il finit en échec s'il y en a un, ou si un passage n'a rien exécuté. Avec SANS_BIBLIOTHEQUE=1, sans les tests de la
# bibliothèque : les compiler prend 14 Go.
set -uo pipefail

passages="${1:?combien de passages}"
mkdir -p "${2:-boucle-obrain}"
journaux="$(cd "${2:-boucle-obrain}" && pwd)"
cd "$(dirname "$0")/.."

suites=()
for fichier in tests/obrain_*.rs; do
  suite="$(basename "$fichier" .rs)"
  # Ces deux-là demandent un vrai Neo4j.
  case "$suite" in obrain_migrateur | obrain_migrateur_tombstone) ;; *) suites+=(--test "$suite") ;; esac
done

# jouer <journal> <arguments de cargo test…> : un groupe de suites, jusqu'au bout même si l'une échoue.
jouer() {
  local journal="$1"; shift
  if cargo test --locked --no-fail-fast --features obrain-backend "$@" > "$journal" 2>&1 &&
    grep -qE '^test result: ok\. [1-9]' "$journal"; then
    rm "$journal"
  else
    echo "  $(basename "$journal" .log) : échec"
  fi
}

for ((passage = 1; passage <= passages; passage++)); do
  debut=$SECONDS
  echo "passage $passage sur $passages"
  jouer "$journaux/$passage-suites.log" "${suites[@]}"
  jouer "$journaux/$passage-conformite.log" --test store_conformance obrain_
  [ -n "${SANS_BIBLIOTHEQUE:-}" ] || jouer "$journaux/$passage-bibliotheque.log" --lib -- obrain storage::
  echo "  $((SECONDS - debut)) s"
done

echo
rates=("$journaux"/*.log)
if [ ! -e "${rates[0]}" ]; then
  echo "Les suites d'Obrain, $passages fois de suite : aucun échec."
  exit 0
fi
echo "Les suites d'Obrain, $passages fois de suite. Ont échoué :"
echo
grep -hE '^test .* FAILED$' "${rates[@]}" | sed 's/^test //; s/ \.\.\. FAILED$//' | sort | uniq -c | sort -rn ||
  echo "aucun test nommé : voir ${#rates[@]} journaux"
exit 1
