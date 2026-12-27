#!/usr/bin/env bash
set -euo pipefail
repo="${1:?repository required}"
repo="${repo,,}"
TOKEN="$(curl -fsS --retry 3 -u "${GITHUB_ACTOR:?}:${GH_TOKEN:?}" \
  "https://ghcr.io/token?service=ghcr.io&scope=repository:${repo}:pull" | jq -er .token)"
body="$(mktemp)"; headers="$(mktemp)"
trap 'rm -f "$body" "$headers"' EXIT
path="/v2/${repo}/tags/list?n=1000"
for _ in $(seq 1 100); do
  status="$(curl -sS --retry 3 -o "$body" -D "$headers" -w '%{http_code}' \
    -H "Authorization: Bearer ${TOKEN}" "https://ghcr.io${path}")"
  if [ "$status" = 404 ] && jq -e '.errors[]? | select(.code == "NAME_UNKNOWN")' "$body" >/dev/null; then
    exit 0
  fi
  [ "$status" = 200 ] || { echo "Registry tag check failed: HTTP $status" >&2; exit 1; }
  jq -r '.tags // [] | .[]' "$body"
  path="$(tr -d '\r' <"$headers" | sed -n 's/^[Ll]ink: *<\(\/v2\/[^>]*\)>; *rel="next".*/\1/p' | tail -n1)"
  if [ -z "$path" ]; then
    if grep -qi '^link:' "$headers"; then echo "Unexpected registry pagination" >&2; exit 1; fi
    exit 0
  fi
done
echo "Too many registry tag pages" >&2
exit 1
