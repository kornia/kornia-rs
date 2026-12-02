#!/usr/bin/env bash
# Fails if AI_POLICY.md differs from the canonical org copy in kornia/.github,
# or if the org file is gone (HTTP 404). Other download failures (DNS, timeout,
# 5xx) are a warning, not an error, so a GitHub outage cannot block a pull request.
set -euo pipefail

url="${AI_POLICY_URL:-https://raw.githubusercontent.com/kornia/.github/main/AI_POLICY.md}"
local_file="${1:-AI_POLICY.md}"
if [ ! -f "$local_file" ]; then
  echo "::error::$local_file not found; copy it unchanged from $url."
  exit 1
fi
canonical="$(mktemp)"
trap 'rm -f "$canonical"' EXIT

# Without -f, curl exits 0 on HTTP errors; the status code tells them apart.
status="$(curl -sSL --retry 3 --max-time 30 -o "$canonical" -w '%{http_code}' "$url")" || status="000"
case "$status" in
  200) ;;
  404)
    echo "::error::$url returned 404; the canonical AI policy is missing from kornia/.github."
    exit 1
    ;;
  *)
    echo "::warning::Could not fetch $url (HTTP $status); AI_POLICY.md not compared."
    exit 0
    ;;
esac

if ! diff -u "$canonical" "$local_file"; then
  echo "::error file=$local_file::AI_POLICY.md differs from $url. Change the canonical file in kornia/.github, then copy it here unchanged."
  exit 1
fi
echo "AI_POLICY.md matches $url"
