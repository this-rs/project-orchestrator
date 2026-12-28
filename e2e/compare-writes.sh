#!/usr/bin/env bash
# Run only against the standalone candidate and a separate React checkout.
# Keep partial output out of the verified evidence directory.
set -euo pipefail
candidate=${1:?expected candidate directory}
react=${2:?expected React checkout}
reports=${3:?expected new reports directory}
: "${GITHUB_SHA:?expected PO commit}"
: "${EXPECTED_REACT_SHA:?expected React commit}"
test "$(git rev-parse HEAD)" = "$GITHUB_SHA"
test "$(git -C "$react" rev-parse HEAD)" = "$EXPECTED_REACT_SHA"
test -s "$candidate/dist/next/index.html"
test ! -e "$candidate/dist/index.html"
test ! -e "$candidate/dist/assets"
mkdir -- "$reports"
inputs=(--binary "$candidate/orchestrator" --next "$candidate/dist/next" --react "$react")
revisions=(--po-sha "$GITHUB_SHA" --react-sha "$EXPECTED_REACT_SHA")
unset PO_TEST_SPACES PO_TEST_SKILLS

verify_comparison() {
  local scenario=$1 runner=$2 verifier=$3
  shift 3
  local partial="$reports/.$scenario.partial"
  echo "Checking $scenario on fresh Obrain bases"
  python3 "e2e/${runner}_runner.py" "${inputs[@]}" "$@" > "$partial" || return 1
  python3 "e2e/verify_${verifier}.py" "$partial" "${revisions[@]}" "$@" || return 1
  mv -- "$partial" "$reports/$scenario.json"
}

# A failed comparison must not suppress the other independent suites.
failed=0
verify_comparison core form forms --core-only || failed=1
verify_comparison forms form forms || failed=1
PO_TEST_SPACES=1 verify_comparison spaces form spaces || failed=1
PO_TEST_SKILLS=1 verify_comparison skills skills skills || failed=1
PO_TEST_SKILLS=1 verify_comparison skills-import skills skills --with-import || failed=1
test ! -e "$candidate/dist/index.html"
test ! -e "$candidate/dist/assets"
exit "$failed"
