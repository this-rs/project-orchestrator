#!/usr/bin/env bash
set -euo pipefail

artifact=$(realpath "$1")
script_dir="$GITHUB_WORKSPACE/scripts"
export PO1343_DISPOSABLE_LINUX=1 GDK_BACKEND=x11 NO_AT_BRIDGE=0 ACCESSIBILITY_ENABLED=1
export LANG=C.UTF-8 XDG_CURRENT_DESKTOP=GNOME

if [[ ${RUNNER_ENVIRONMENT:-} != github-hosted || ${RUNNER_OS:-} != Linux ]]; then
  echo 'This recipe requires an isolated hosted Linux runner.' >&2
  exit 1
fi

read_pid() {
  sed -n 's/^app pid=\([0-9][0-9]*\) .*$/\1/p' "$1"
}

if [[ ${2:-} == ui ]]; then
  fixture=$3
  binary=$4
  export XDG_RUNTIME_DIR="$fixture/session-runtime"
  install -d -m 0700 "$XDG_RUNTIME_DIR"
  for property in IsEnabled ScreenReaderEnabled; do
    gdbus call --session --dest org.a11y.Bus --object-path /org/a11y/bus \
      --method org.freedesktop.DBus.Properties.Set org.a11y.Status "$property" '<true>' >/dev/null
  done
  openbox > "$RUNNER_TEMP/po1343-oidc-openbox.log" 2>&1 &
  /usr/bin/python3 "$script_dir/check_oidc_browser.py" "$fixture" "$binary" prepare
  gio mime x-scheme-handler/holdings.ffs.project-orchestrator
  dbus-monitor --session --profile "type='method_call',interface='org.SingleInstance.DBus',member='ExecuteCallback'" \
    > "$fixture/desktop-callback.profile" 2>/dev/null &
  monitor=$!
  python3 "$script_dir/fixture.py" run "$fixture" app "$binary" > "$fixture/app-launcher.log" 2>&1 &
  launcher=$!
  stop_app() {
    local pid
    pid=$(read_pid "$fixture/app-launcher.log")
    if [[ -n $pid ]]; then kill -TERM "$pid" 2>/dev/null || true; fi
    wait "$launcher" 2>/dev/null || true
    kill -TERM "$monitor" 2>/dev/null || true
    wait "$monitor" 2>/dev/null || true
  }
  trap stop_app EXIT
  app_pid=
  for _ in {1..100}; do
    app_pid=$(read_pid "$fixture/app-launcher.log")
    if [[ -n $app_pid ]] && kill -0 "$app_pid" 2>/dev/null; then break; fi
    kill -0 "$launcher" 2>/dev/null || break
    sleep .25
  done
  [[ -n $app_pid ]]
  for _ in {1..50}; do
    owner=$(gdbus call --session --dest org.freedesktop.DBus --object-path /org/freedesktop/DBus \
      --method org.freedesktop.DBus.NameHasOwner holdings.ffs.project-orchestrator.SingleInstance)
    if [[ $owner == '(true,)' ]]; then break; fi
    sleep .2
  done
  if gio open 'holdings.ffs.project-orchestrator:/oidc/callback?state=qa-probe-not-a-login&code=placeholder'; then
    for _ in {1..16}; do
      if grep -q ExecuteCallback "$fixture/desktop-callback.profile"; then break; fi
      sleep .25
    done
    printf 'D-Bus calls after an OS-only dummy URI: %s\n' "$(grep -c ExecuteCallback "$fixture/desktop-callback.profile" || true)"
  else
    echo 'GIO could not launch the handler with a dummy URI' >&2
  fi
  /usr/bin/python3 "$script_dir/check_oidc_browser.py" "$fixture" "$binary" verify "$app_pid" \
    "$script_dir/qa-1343-http-settings.py" --provider 'PO fixture OIDC' --account 'PO Fixture' \
    --email 'po1343@example.invalid' --continue-label 'Continue to Project Orchestrator'
  exit
fi

test "$(sed -n '1p' "$artifact/source-revisions.txt")" = "$BACKEND_SHA"
test "$(sed -n '2p' "$artifact/source-revisions.txt")" = "$FRONTEND_SHA"
(cd "$artifact" && sha256sum -c SHA256SUMS)
shopt -s nullglob
packages=("$artifact"/*.deb)
test "${#packages[@]}" -eq 1
sudo apt-get -y install --no-install-recommends "${packages[0]}"
desktop_binary=$(command -v project-orchestrator-desktop)
chmod 0755 "$artifact/fake_claude"

python3 "$script_dir/fixture.py" up --docker-context default --fake-claude "$artifact/fake_claude" \
  --neo4j-image "$QA_NEO4J" --meili-image "$QA_MEILI" | tee "$RUNNER_TEMP/po1343-oidc-fixture-ready.txt"
fixture=$(sed -n '1p' "$RUNNER_TEMP/po1343-oidc-fixture-ready.txt")
[[ $fixture == /tmp/po1343-fixture-* && -f $fixture/state.json ]]
cleanup() {
  if [[ -n ${issuer:-} ]]; then
    kill -TERM "$issuer" 2>/dev/null || true
    wait "$issuer" 2>/dev/null || true
  fi
  python3 "$script_dir/fixture.py" down "$fixture"
}
trap cleanup EXIT
python3 "$script_dir/oidc_fixture.py" "$fixture" > "$fixture/issuer.log" 2>&1 &
issuer=$!
for _ in {1..100}; do
  if grep -q '^oidc-ready ' "$fixture/issuer.log"; then break; fi
  kill -0 "$issuer" 2>/dev/null || break
  sleep .25
done
grep -q '^oidc-ready ' "$fixture/issuer.log"

export XDG_CONFIG_HOME="$fixture/config" XDG_DATA_HOME="$fixture/data"
export XDG_CACHE_HOME="$fixture/cache" XDG_STATE_HOME="$fixture/state"
verdict=0
dbus-run-session -- xvfb-run -a -s '-screen 0 1440x1000x24' \
  bash "$0" "$artifact" ui "$fixture" "$desktop_binary" || verdict=$?
if [[ -f $fixture/desktop-callback.profile ]]; then
  callbacks=$(grep -c 'ExecuteCallback' "$fixture/desktop-callback.profile" || true)
  printf 'D-Bus calls forwarding a secondary app launch: %s\n' "$callbacks"
fi
jq -c '.counts | {discovery,authorize_s256_state_ok,token_pkce_ok,userinfo_ok,authorize_rejected,token_rejected}' \
  "$fixture/oidc-proof.json"
python3 - "$fixture" <<'PY'
import csv
import json
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
state = json.loads((root / "state.json").read_text())
config = json.loads((root / "config/project-orchestrator/config.yaml").read_text())
query = """OPTIONAL MATCH (u:User {email: 'po1343@example.invalid'})
OPTIONAL MATCH (rt:RefreshToken {user_id: u.id})
RETURN count(DISTINCT u) AS users, count(rt) AS refresh_tokens,
       sum(CASE WHEN rt.revoked = true THEN 1 ELSE 0 END) AS revoked_tokens"""
result = subprocess.run(["docker", "--context", state["context"], "exec", state["ids"][0],
                         "cypher-shell", "-u", "neo4j", "-p", config["neo4j"]["password"],
                         "--format", "plain", query], capture_output=True, text=True, timeout=12)
rows = list(csv.DictReader(result.stdout.splitlines(), skipinitialspace=True))
if result.returncode or not rows:
    raise SystemExit("Could not count fixture users and sessions in Neo4j")
counts = {key: int(rows[0][key]) for key in ("users", "refresh_tokens", "revoked_tokens")}
print(json.dumps(counts))
if counts["users"] != 1 or counts["refresh_tokens"] < 2 or counts["revoked_tokens"] < 1:
    raise SystemExit("The native sign-in session did not rotate its refresh token")
PY
test "$verdict" -eq 0
jq -e '.counts | .authorize_s256_state_ok == 1 and .token_pkce_ok == 1 and .userinfo_ok == 1' \
  "$fixture/oidc-proof.json" >/dev/null
