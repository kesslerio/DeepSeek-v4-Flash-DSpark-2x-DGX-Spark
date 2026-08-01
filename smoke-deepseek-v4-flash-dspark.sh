#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ENV_FILE="${ENV_FILE:-$SCRIPT_DIR/.env.dspark}"
CHAT_URL="${CHAT_URL:-http://127.0.0.1:8888/v1/chat/completions}"
MODELS_URL="${MODELS_URL:-${CHAT_URL%/chat/completions}/models}"
CONCURRENCY="${CONCURRENCY:-4}"
MAX_TOKENS="${MAX_TOKENS:-32}"
SINGLE_STREAM_RECOVERY=0
DRY_RUN="${DRY_RUN:-0}"

case "${1:-}" in
  --single-stream-recovery)
    SINGLE_STREAM_RECOVERY=1
    shift
    ;;
  "") ;;
  *)
    echo "usage: $0 [--single-stream-recovery]" >&2
    exit 2
    ;;
esac
if [ "$#" -ne 0 ]; then
  echo "usage: $0 [--single-stream-recovery]" >&2
  exit 2
fi

if [ -f "$ENV_FILE" ]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

if ! [[ "$CONCURRENCY" =~ ^[1-9][0-9]*$ ]]; then
  echo "CONCURRENCY must be a positive integer: $CONCURRENCY" >&2
  exit 2
fi
if ! [[ "$MAX_TOKENS" =~ ^[1-9][0-9]*$ ]]; then
  echo "MAX_TOKENS must be a positive integer: $MAX_TOKENS" >&2
  exit 2
fi

MODEL="${SERVED_MODEL_NAME:-deepseek-v4-flash-0731}"
COMPAT_MODEL="${SERVED_MODEL_COMPAT_ALIAS:-deepseek-v4-flash-dspark}"

verify_model_list() {
  local file="$1"
  python3 - "$file" "$MODEL" "$COMPAT_MODEL" <<'PY'
import json
import sys

try:
    payload = json.loads(open(sys.argv[1], encoding="utf-8").read())
    ids = {str(item["id"]) for item in payload.get("data", [])}
except (OSError, ValueError, KeyError, TypeError) as exc:
    raise SystemExit(f"/v1/models returned malformed JSON: {exc}")
missing = [model for model in sys.argv[2:] if model not in ids]
if missing:
    joined = ", ".join(missing)
    raise SystemExit(f"/v1/models is missing required served model ids: {joined}")
PY
}

verify_chat_response() {
  local file="$1"
  local requested_model="$2"
  python3 - "$file" "$requested_model" "$MODEL" "$COMPAT_MODEL" "${DSPARK_MODEL:-deepseek-ai/DeepSeek-V4-Flash-0731}" <<'PY'
import json
import sys

try:
    payload = json.loads(open(sys.argv[1], encoding="utf-8").read())
except (OSError, ValueError) as exc:
    raise SystemExit(f"chat response was not valid JSON: {exc}")
choices = payload.get("choices")
if not isinstance(choices, list) or not choices:
    raise SystemExit("chat response contained no choices")
message = choices[0].get("message") or {}
content = message.get("content") or message.get("reasoning_content") or message.get("reasoning")
if not content:
    raise SystemExit("chat response contained no assistant content")
reported_model = payload.get("model")
if reported_model and reported_model not in set(sys.argv[2:]):
    raise SystemExit(f"chat response reported unexpected model: {reported_model}")
PY
}

verify_stream_response() {
  local file="$1"
  python3 - "$file" "$MODEL" "$COMPAT_MODEL" "${DSPARK_MODEL:-deepseek-ai/DeepSeek-V4-Flash-0731}" <<'PY'
import json
import sys

saw_done = False
saw_content = False
allowed = set(sys.argv[2:])
with open(sys.argv[1], encoding="utf-8") as stream:
    for raw in stream:
        line = raw.strip()
        if not line.startswith("data: "):
            continue
        if line == "data: [DONE]":
            saw_done = True
            continue
        try:
            event = json.loads(line[6:])
        except ValueError as exc:
            raise SystemExit(f"stream event was not valid JSON: {exc}")
        reported_model = event.get("model")
        if reported_model and reported_model not in allowed:
            raise SystemExit(f"stream reported unexpected model: {reported_model}")
        choices = event.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content"):
                saw_content = True
if not saw_content:
    raise SystemExit("stream contained no assistant content")
if not saw_done:
    raise SystemExit("stream did not contain terminal [DONE] event")
PY
}
if [ "$SINGLE_STREAM_RECOVERY" -eq 1 ]; then
  if [ "$DRY_RUN" = "1" ]; then
    echo "DRY RUN: one bounded streaming request against $CHAT_URL"
    exit 0
  fi
  response="$(mktemp)"
  trap 'rm -f "$response"' EXIT
  curl -N -fsS --max-time 180 "$CHAT_URL" \
    -H "Content-Type: application/json" \
    -d '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Reply with OK."}],"stream":true,"max_tokens":8,"temperature":0.0}' \
    >"$response"
  verify_stream_response "$response"
  echo "Recovery streaming verification passed: 1/1 request completed."
  exit 0
fi

if [ "$DRY_RUN" = "1" ]; then
  echo "DRY RUN: ${CONCURRENCY}-way smoke against primary=$MODEL alias=$COMPAT_MODEL at $CHAT_URL"
  exit 0
fi

tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT

echo "Running ${CONCURRENCY}-way smoke test against ${CHAT_URL}"

curl -fsS --max-time 30 "$MODELS_URL" >"$tmpdir/models.json"
verify_model_list "$tmpdir/models.json"

for i in $(seq 1 "$CONCURRENCY"); do
  (
    curl -fsS --max-time 180 "$CHAT_URL" \
      -H "Content-Type: application/json" \
      -d '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Reply with OK and the number '"$i"'."}],"max_tokens":'"$MAX_TOKENS"',"temperature":0.0}' \
      >"$tmpdir/$i.json"
  ) &
done

fail=0
for job in $(jobs -p); do
  if ! wait "$job"; then
    fail=1
  fi
done

if [ "$fail" -ne 0 ]; then
  echo "Smoke test failed. Responses are in $tmpdir until this script exits." >&2
  exit 1
fi

for i in $(seq 1 "$CONCURRENCY"); do
  verify_chat_response "$tmpdir/$i.json" "$MODEL"
done

if [ "$COMPAT_MODEL" != "$MODEL" ]; then
  echo "Verifying stable compatibility alias $COMPAT_MODEL..."
  if ! curl -fsS --max-time 180 "$CHAT_URL" \
    -H "Content-Type: application/json" \
    -d '{"model":"'"$COMPAT_MODEL"'","messages":[{"role":"user","content":"Reply with OK for compatibility-alias verification."}],"max_tokens":8,"temperature":0.0}' \
    >"$tmpdir/compat.json"; then
    echo "Stable compatibility alias request failed." >&2
    cat "$tmpdir/compat.json" >&2 || true
    exit 1
  fi
  verify_chat_response "$tmpdir/compat.json" "$COMPAT_MODEL"
fi

echo "Smoke test passed: ${CONCURRENCY}/${CONCURRENCY} primary requests plus compatibility alias verification."
