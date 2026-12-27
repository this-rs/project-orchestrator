#!/usr/bin/env bash
# Package the existing Linux test binaries. Nothing is fetched or published.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")"/.. && pwd)
cd "$root"
candidate=${1:?Usage: bash scripts/check-obrain-image.sh RUNNER_TEMP/candidate}
[[ -d "$candidate" && ! -L "$candidate" ]]
candidate=$(realpath -- "$candidate")
[[ "$candidate" == "$(realpath -- "${RUNNER_TEMP:?}")/candidate" ]]
work=$(mktemp -d "${RUNNER_TEMP:?}/po-image.XXXXXXXXXX")
work=$(realpath -- "$work")
mkdir "$work/docker" "$work/browser"
# Use the runner's local daemon only. No user registry settings or proxies.
docker_local() {
  env -i PATH="$PATH" HOME="$work" docker --config "$work/docker" --host unix:///var/run/docker.sock "$@"
}
clean() {
  if [[ -s "$work/image.id" ]]; then
    docker_local image rm "$(cat "$work/image.id")" >&2 || true
  fi
  rm -rf -- "$work"
}
trap clean EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

# Reject mixed distributions, symlinks and unexpected files before staging.
archive=$candidate.tar.gz
if [[ ! -f "$archive" ]]; then
  archive=$work/candidate.tar.gz
  python3 -B scripts/check_standalone.py "$candidate" "$archive" --pack > /dev/null
else
  python3 -B scripts/check_standalone.py "$candidate" "$archive" > /dev/null
fi
stage=$work/rootfs
mkdir -p "$stage/app"
# Hard links keep the package and image input byte-identical on the same runner.
cp -al "$candidate"/{orchestrator,mcp_server,LICENSE,LICENSE-MIT,LICENSE-EE,dist} "$stage/app/"
for program in orchestrator mcp_server; do
  env -i PATH="$PATH" LC_ALL=C ldd "$stage/app/$program" > "$work/ldd"
  if grep -q 'not found' "$work/ldd"; then
    echo "Missing shared library for $program" >&2
    exit 1
  fi
  awk '$2=="=>" && $3~/^\// {print $3} $1~/^\// {print $1}' "$work/ldd" >> "$work/libs"
done
test -s "$work/libs"
sort -u "$work/libs" | while read -r lib; do
  case "$lib" in
    /lib/*|/lib64/*|/usr/lib/*|/usr/lib64/*) cp -L --parents "$lib" "$stage/" ;;
    *) echo "Unexpected library location" >&2; exit 1 ;;
  esac
done
# No registry frontend directive and no RUN steps. The only frontend lives in
# the image. /profile is the server cwd, separate from the immutable package.
docker_local build --network=none --iidfile "$work/image.id" --file - "$stage" >&2 <<DOCKER
FROM scratch
COPY --chown=$(id -u):$(id -g) . /
WORKDIR /profile
ENV FRONTEND_PATH=/app/dist SERVE_FRONTEND=true
LABEL po.obrain.test="$(basename "$work")"
ENTRYPOINT ["/app/orchestrator"]
CMD ["serve"]
DOCKER
install -m 700 scripts/po-image.py "$work/po-image"
# Only explicitly selected browser paths cross into the fixture launcher.
run_test() {
  env -i PATH="$PATH" HOME="$work/browser" TMPDIR="$work" NODE_PATH="${NODE_PATH:?}" \
    PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$HOME/.cache/ms-playwright}" \
    python3 -B e2e/launch.py --private-log --leptos-only --binary "$work/po-image" \
      --next "$candidate/dist/next" "$@"
}
run_test python3 -B scripts/check_standalone.py "$candidate" "$archive" --served > "$work/assets.json"
run_test node e2e/leptos.cjs > "$work/browser.json"
python3 -B - "$work" <<'PY'
import json, sys
from pathlib import Path
work = Path(sys.argv[1])
assets = json.loads((work / 'assets.json').read_text())
browser = json.loads((work / 'browser.json').read_text())
if assets['assets_checked_twice'] is not True or len(browser) != 2 or browser[1]['total'] != 104:
    raise SystemExit('Incomplete image verification')
print(json.dumps(dict(image=(work / 'image.id').read_text().strip(),
                      archive_sha256=assets['archive_sha256'], assets_checked_twice=True,
                      network='bridge', browser=browser)))
PY
