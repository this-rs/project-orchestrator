#!/bin/bash
# Le script avec le bash et les outils d'un Mac, contre un faux docker.
set -uo pipefail
S=scripts/repeter-la-bascule.sh T="$(mktemp -d)" ICI="$(cd "$(dirname "$0")" && pwd)"; export FAUX_ETAT="$T/etat.json" P="$ICI/po"
mkdir "$T/bin"; cp "$ICI/docker" "$T/bin/docker"; export PATH="$T/bin:/usr/bin:/bin:/usr/sbin:/sbin"
echo "$BASH_VERSION"; sw_vers 2> /dev/null; python3 --version
remettre() { /usr/bin/python3 - "$FAUX_ETAT" <<'P'
import json, sys
env = ["PATH=/usr/bin", "NEO4J_AUTH=neo4j/orchestrator123", 'NEO4J_PLUGINS=["apoc"]', "NEO4J_dbms_memory_heap_max__size=4G"]
json.dump({"conteneurs": {"orchestrator-neo4j": {"tourne": True, "image": "n", "env": env, "compte": "neo4j/orchestrator123", "mem": "2.5GiB"},
  "orchestrator-meilisearch": {"tourne": True, "image": "m", "env": ["MEILI_MASTER_KEY=cle"], "compte": "", "mem": "300MiB"}}, "volumes": [], "appels": []}, open(sys.argv[1], "w"))
P
}
rate=0
juger() { # <quoi> <code attendu> <code>
  if [ "$2" = "$3" ] && /usr/bin/python3 - "$FAUX_ETAT" <<'P'
import json, sys
e = json.load(open(sys.argv[1]))
assert sorted(n for n, v in e["conteneurs"].items() if v["tourne"]) == ["orchestrator-meilisearch", "orchestrator-neo4j"], e["conteneurs"].keys()
assert e["volumes"] == [], e["volumes"]
print("    arrêts :", sum(a[0] == "stop" for a in e["appels"]), "appels :", len(e["appels"]))
P
  then echo "ok      $1"; else echo "RATÉ    $1 (code $3)"; rate=1; fi; }
remettre; $S > "$T/s" 2>&1; juger "sans argument, le mode d'emploi" 2 $?; head -4 "$T/s"
remettre; RELIE='"neo4rs", 12' $S "$P" "$T/r0"; juger "PO encore relié" 1 $?
remettre; NEO4J_PASSWORD=autrechose $S "$P" "$T/r0"; juger "mauvais mot de passe" 1 $?
remettre; $S "$P" "$T/r1"; juger "sans journal" 0 $?; ls "$T/r1"
printf 'x method=GET uri=/api/plans version=1\n' > "$T/jour.log"; echo 'RETURN 1;' > "$T/avant.cypher"
remettre; AVANT_LE_RETOUR="$T/avant.cypher" $S "$P" "$T/r2" "$T/jour.log"; juger "avec un journal" 0 $?; ls "$T/r2"
remettre; JUSQU_AU_BOUT=1 $S "$P" "$T/r3"; juger "jusqu'au bout" 0 $?
remettre; ECHOUE=default $S "$P" "$T/r4"; juger "une copie qui échoue" 1 $?
remettre; /usr/bin/python3 - "$S" "$P" "$T/r5" <<'P'; juger "Ctrl-C pendant l'arrêt" 0 $?
import os, signal, subprocess, sys, time
p = subprocess.Popen(sys.argv[1:], start_new_session=True, env={**os.environ, "LENT": "4"}, preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler))
time.sleep(4); os.killpg(p.pid, signal.SIGINT); sys.exit(0 if p.wait(60) == 130 else 1)
P
exit $rate
