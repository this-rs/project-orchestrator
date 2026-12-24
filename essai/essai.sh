#!/bin/bash
set -uo pipefail
S=scripts/repeter-la-bascule.sh T="$RUNNER_TEMP"
/bin/bash --version | head -1; docker version -f '{{.Server.Version}} {{.Server.Os}}/{{.Server.Arch}}'; docker info -f '{{.MemTotal}}'
sed "s#^\#!.*#\#!$V#" essai/orchestrator > "$T/orchestrator"; chmod +x "$T/orchestrator"
source() { docker exec -i -e NEO4J_USERNAME=neo4j -e NEO4J_PASSWORD=orchestrator123 orchestrator-neo4j cypher-shell --format plain; }
for _ in $(seq 60); do echo 'RETURN 1;' | source > /dev/null 2>&1 && break; sleep 2; done
echo 'UNWIND range(1, 1000) AS i CREATE (:Essai {i: i});' | source
rate=0
verifier() { if eval "$2"; then echo "ok      $1"; else echo "RATÉ    $1"; rate=1; fi; }
propre() {
  verifier "les vrais conteneurs tournent" '[ "$(docker ps --format "{{.Names}}" | sort | tr "\n" " ")" = "orchestrator-meilisearch orchestrator-neo4j " ]'
  verifier "aucune copie ne reste" '! docker volume ls -q | grep repetition'
  for _ in $(seq 60); do echo 'RETURN 1;' | source > /dev/null 2>&1 && break; sleep 2; done
  verifier "le vrai Neo4j a ses 1000 nœuds" '[ "$(echo "MATCH (n:Essai) RETURN count(n);" | source | tail -1)" = 1000 ]'
}
echo "=== un PO relié"; "$V" essai/relie.py & R=$!; sleep 6
avant="$(docker inspect -f '{{.State.StartedAt}}' orchestrator-neo4j)"
$S "$T/orchestrator" "$T/r0" > "$T/s" 2>&1; e=$?; cat "$T/s"
verifier "refusé" "[ $e = 1 ] && grep -q 'arrêter PO' '$T/s' && [ '$avant' = \"\$(docker inspect -f '{{.State.StartedAt}}' orchestrator-neo4j)\" ] && [ ! -e '$T/r0' ]"
kill $R; wait $R 2> /dev/null
echo "=== un mauvais mot de passe"; NEO4J_PASSWORD=autrechose $S "$T/orchestrator" "$T/r0"; verifier "refusé" "[ $? = 1 ]"
echo "=== sans journal"; $S "$T/orchestrator" "$T/r1"; verifier "réussi" "[ $? = 0 ]"; propre
grep -h '^essai' "$T"/r1/*.log
verifier "la copie a tout, le vide n'a rien" "grep -q 'essai 1000' '$T/r1/copie.log' && grep -q 'essai 0' '$T/r1/rendue.log'"
printf 'x method=GET uri=/api/plans version=1\n' > "$T/jour.log"
echo "=== avec un journal, jusqu'au bout"; JUSQU_AU_BOUT=1 AVANT_LE_RETOUR=tests/parite/index.cypher $S "$T/orchestrator" "$T/r2" "$T/jour.log"; verifier "réussi" "[ $? = 0 ]"; propre
grep -h '^essai' "$T"/r2/*.log; cat "$T/r2/repetition.md"
echo "=== une copie qui échoue"; ECHOUE=default $S "$T/orchestrator" "$T/r3"; verifier "échec" "[ $? = 1 ]"; propre
docker ps -a; docker volume ls; ls "$T"
exit $rate
