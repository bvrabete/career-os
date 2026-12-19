#!/usr/bin/env bash
set -euo pipefail

env_file="${1:-.env}"

if [[ ! -r "$env_file" ]]; then
  printf 'Cannot read environment file: %s\n' "$env_file" >&2
  exit 2
fi

read_env_value() {
  local key="$1"
  awk -v key="$key" '
    index($0, key "=") == 1 {
      value = substr($0, length(key) + 2)
      sub(/^[[:space:]]+/, "", value)
      sub(/[[:space:]]+$/, "", value)
      if (value ~ /^".*"$/ || value ~ /^\047.*\047$/) {
        value = substr(value, 2, length(value) - 2)
      }
      print value
      exit
    }
  ' "$env_file"
}

endpoint="$(read_env_value LANGSMITH_ENDPOINT)"
if [[ -z "$endpoint" ]]; then
  endpoint="$(read_env_value LANGCHAIN_ENDPOINT)"
fi
api_key="$(read_env_value LANGSMITH_API_KEY)"
if [[ -z "$api_key" ]]; then
  api_key="$(read_env_value LANGCHAIN_API_KEY)"
fi
workspace_id="$(read_env_value LANGSMITH_WORKSPACE_ID)"

if [[ -z "$endpoint" || -z "$api_key" ]]; then
  printf 'Missing LangSmith endpoint or API key in %s.\n' "$env_file" >&2
  printf 'Set LANGSMITH_ENDPOINT and LANGSMITH_API_KEY (or legacy aliases).\n' >&2
  exit 2
fi

endpoint="${endpoint%/}"
if [[ "$endpoint" != https://* ]]; then
  printf 'Refusing non-HTTPS LangSmith endpoint.\n' >&2
  exit 2
fi

curl_config="$(mktemp)"
trap 'rm -f "$curl_config"' EXIT
chmod 600 "$curl_config"
printf 'header = "x-api-key: %s"\n' "$api_key" > "$curl_config"
if [[ -n "$workspace_id" ]]; then
  printf 'header = "x-tenant-id: %s"\n' "$workspace_id" >> "$curl_config"
fi

printf 'Checking authenticated, read-only LangSmith access at %s ...\n' "$endpoint"
set +e
http_status="$(curl --silent --show-error --config "$curl_config" \
  --output /dev/null --write-out '%{http_code}' \
  --connect-timeout 10 --max-time 30 \
  --get --data-urlencode 'page_size=1' \
  "${endpoint}/api/v2/sessions")"
curl_status=$?
set -e

if [[ "$curl_status" -ne 0 ]]; then
  printf 'Request failed before receiving an HTTP response (curl exit %s).\n' "$curl_status" >&2
  exit "$curl_status"
fi

case "$http_status" in
  2*) printf 'Success: authenticated read request returned HTTP %s.\n' "$http_status" ;;
  401) printf 'LangSmith rejected the key: HTTP 401. Check key validity and region.\n' >&2; exit 1 ;;
  403) printf 'LangSmith denied this read request: HTTP 403. The key may lack read permission or workspace access.\n' >&2; exit 1 ;;
  *) printf 'LangSmith returned HTTP %s.\n' "$http_status" >&2; exit 1 ;;
esac
