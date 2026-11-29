#!/usr/bin/env bash
set -euo pipefail

artifact=$(realpath "$1")
fixture_script="$GITHUB_WORKSPACE/scripts/qa-1343-fixture.py"
ui_script="$GITHUB_WORKSPACE/scripts/qa-1343-http-settings.py"
export PO1343_DISPOSABLE_LINUX=1
export GDK_BACKEND=x11 NO_AT_BRIDGE=0 ACCESSIBILITY_ENABLED=1
export LANG=C.UTF-8

if [[ ${RUNNER_ENVIRONMENT:-} != github-hosted || ${RUNNER_OS:-} != Linux ]]; then
  echo 'This recipe requires an isolated hosted Linux runner.' >&2
  exit 1
fi

read_pid() {
  local label=$1 output=$2
  sed -n "s/^${label} pid=\([0-9][0-9]*\) .*$/\1/p" "$output"
}

wait_pid() {
  local label=$1 output=$2 launcher=$3 pid
  for _ in {1..120}; do
    pid=$(read_pid "$label" "$output")
    if [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null; then
      printf '%s\n' "$pid"
      return 0
    fi
    kill -0 "$launcher" 2>/dev/null || break
    sleep .25
  done
  echo "The $label process did not start." >&2
  return 1
}

if [[ ${2:-} == ui ]]; then
  fixture=$3
  binary=$4
  port=$(jq -er .app_port "$fixture/state.json")
  export XDG_RUNTIME_DIR="$fixture/session-runtime"
  install -d -m 0700 "$XDG_RUNTIME_DIR"
  for property in IsEnabled ScreenReaderEnabled; do
    gdbus call --session --dest org.a11y.Bus --object-path /org/a11y/bus \
      --method org.freedesktop.DBus.Properties.Set org.a11y.Status "$property" '<true>' >/dev/null
  done
  openbox > "$RUNNER_TEMP/po1343-openbox.log" 2>&1 &
  python3 "$fixture_script" run "$fixture" app "$binary" > "$fixture/app-launcher.log" 2>&1 &
  launcher=$!
  stop_app() {
    local pid
    pid=$(read_pid app "$fixture/app-launcher.log")
    if [[ -n $pid ]]; then kill -TERM "$pid" 2>/dev/null || true; fi
    wait "$launcher" 2>/dev/null || true
  }
  trap stop_app EXIT
  app_pid=$(wait_pid app "$fixture/app-launcher.log" "$launcher")
  if ! /usr/bin/python3 "$ui_script" "$app_pid" "$binary" "$port" --expected-sha "$BACKEND_SHA" \
    --verify-chat --chat-at bind-conflict; then
    printf 'Window IDs belonging to app PID %s\n' "$app_pid"
    xdotool search --onlyvisible --pid "$app_pid" || true
    printf 'Packaged app startup milestones\n'
    grep -oE 'Failed to load config|Engine error:|panic|HTTP exposure applied|Splash screen signaled ready|No config.yaml found|MCP server path|Frontend dist path|Engine ready|main window' "$fixture/app.log" | sort | uniq -c || true
    exit 1
  fi
  shopt -s nullglob
  for _ in {1..24}; do
    proofs=("$fixture"/mcp-proof.*.json)
    if [[ ${#proofs[@]} -gt 0 ]]; then break; fi
    sleep .25
  done
  exit
fi

test "$(sed -n '1p' "$artifact/source-revisions.txt")" = "$BACKEND_SHA"
test "$(sed -n '2p' "$artifact/source-revisions.txt")" = "$FRONTEND_SHA"
(cd "$artifact" && sha256sum -c SHA256SUMS)
shopt -s nullglob
packages=("$artifact"/*.deb)
test "${#packages[@]}" -eq 1
dpkg-deb -x "${packages[0]}" "$RUNNER_TEMP/po1343-extracted"
mapfile -t sidecars < <(find "$RUNNER_TEMP/po1343-extracted" -type f -name mcp_server)
test "${#sidecars[@]}" -eq 1
sidecar_sha=$(sha256sum "${sidecars[0]}" | cut -d ' ' -f 1)
sudo apt-get -y install --no-install-recommends "${packages[0]}"
desktop_binary=$(command -v project-orchestrator-desktop)
chmod 0755 "$artifact/orchestrator" "$artifact/fake_claude"

python3 "$fixture_script" up --docker-context default --fake-claude "$artifact/fake_claude" \
  --neo4j-image "$QA_NEO4J" --meili-image "$QA_MEILI" \
  --mcp-sidecar-sha256 "$sidecar_sha" \
  | tee "$RUNNER_TEMP/po1343-fixture-ready.txt"
fixture=$(sed -n '1p' "$RUNNER_TEMP/po1343-fixture-ready.txt")
[[ $fixture == /tmp/po1343-fixture-* && -f $fixture/state.json ]]

cleanup() {
  if [[ -e $fixture/cli-launcher.log ]]; then
    local pid
    pid=$(read_pid cli "$fixture/cli-launcher.log")
    if [[ -n $pid ]]; then kill -TERM "$pid" 2>/dev/null || true; fi
  fi
  if [[ -n ${cli_launcher:-} ]]; then wait "$cli_launcher" 2>/dev/null || true; fi
  python3 "$fixture_script" down "$fixture"
}
trap cleanup EXIT

acceptance=0
if dbus-run-session -- xvfb-run -a -s '-screen 0 1440x1000x24' \
  bash "$0" "$artifact" ui "$fixture" "$desktop_binary"; then
  proofs=("$fixture"/mcp-proof.*.json)
  if [[ ${#proofs[@]} -eq 0 ]]; then
    echo 'The packaged sidecar did not produce a session transport verdict.' >&2
    acceptance=1
  elif jq -e -s --arg sidecar "$sidecar_sha" \
    'any(.[]; .result == "pass" and .sidecar_sha256 == $sidecar and .session_transport == "native-unix" and .project_list == "allowed")' \
    "${proofs[@]}" >/dev/null; then
    printf 'Packaged MCP served a session-scoped project list over its private socket\n'
  else
    jq -c '{result,category}' "${proofs[@]}"
    acceptance=1
  fi
else
  acceptance=1
fi

python3 "$fixture_script" run "$fixture" cli "$artifact/orchestrator" \
  > "$fixture/cli-launcher.log" 2>&1 &
cli_launcher=$!
cli_pid=$(wait_pid cli "$fixture/cli-launcher.log" "$cli_launcher")
cli_port=$(jq -er .cli_port "$fixture/state.json")
base="http://127.0.0.1:$cli_port"
curl --noproxy '*' -fsS --max-time 2 --retry 30 --retry-connrefused --retry-delay 1 "$base/health" \
  | jq -e '.status == "ok" or .status == "degraded"' > /dev/null
curl --noproxy '*' -fsS --max-time 5 "$base/api/version" | jq -e --arg sha "$BACKEND_SHA" '.build.git_sha == $sha' > /dev/null
listeners=$(lsof -nP -a -p "$cli_pid" -iTCP -sTCP:LISTEN -Fn | sed -n 's/^n//p')
test "$listeners" = "127.0.0.1:$cli_port"
printf 'CLI serve bound 127.0.0.1:%s on PID %s and reports the expected Git revision\n' "$cli_port" "$cli_pid"
exit "$acceptance"
