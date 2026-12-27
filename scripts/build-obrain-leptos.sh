#!/usr/bin/env bash
# Build an isolated test distribution. Nothing under a previous install or
# under the repository's dist/ (which may contain an old SPA) is copied.
set -euo pipefail
out=${1:?Usage: bash scripts/build-obrain-leptos.sh NEW_DIRECTORY [debug|release]}
profile=${2:-release}
case "$profile" in
  debug) args=() ;;
  release) args=(--release) ;;
  *) echo "expected debug or release" >&2; exit 2 ;;
esac
mkdir -- "$out"
out=$(cd "$out" && pwd)
cd "$(dirname "$0")"/..
mkdir "$out/dist"
(cd front && trunk build --locked --release --dist "$out/dist/next")
test -s "$out/dist/next/index.html"
test ! -e "$out/dist/index.html"
test ! -e "$out/dist/assets"
# The test build uses the HTTP embedding provider. No local model downloads.
cargo build --locked --no-default-features --features obrain-backend --bin orchestrator --bin mcp_server "${args[@]}"
cp "${CARGO_TARGET_DIR:-target}/$profile/orchestrator" "$out/"
cp "${CARGO_TARGET_DIR:-target}/$profile/mcp_server" "$out/"
cp scripts/serve-leptos "$out/"
chmod 755 "$out/serve-leptos"
cp LICENSE LICENSE-MIT LICENSE-EE "$out/"
"$out/serve-leptos" --help | grep -F -- --leptos-only
