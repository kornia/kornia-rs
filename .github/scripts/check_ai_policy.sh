#!/usr/bin/env bash
# Fails if AI_POLICY.md differs from the canonical org copy in kornia/.github.
# A failed download (network, or the org file not there yet) is a warning, not
# an error, so a GitHub outage cannot block a pull request.
set -euo pipefail

url="${AI_POLICY_URL:-https://raw.githubusercontent.com/kornia/.github/main/AI_POLICY.md}"
local_file="${1:-AI_POLICY.md}"
if [ ! -f "$local_file" ]; then
  echo "::error::$local_file not found; copy it unchanged from $url."
  exit 1
fi
canonical="$(mktemp)"
trap 'rm -f "$canonical"' EXIT

if ! curl -fsSL --retry 3 --max-time 30 "$url" -o "$canonical"; then
  echo "::warning::Could not fetch $url; AI_POLICY.md not compared."
  exit 0
fi

if ! diff -u "$canonical" "$local_file"; then
  echo "::error file=$local_file::AI_POLICY.md differs from $url. Change the canonical file in kornia/.github, then copy it here unchanged."
  exit 1
fi
echo "AI_POLICY.md matches $url"
