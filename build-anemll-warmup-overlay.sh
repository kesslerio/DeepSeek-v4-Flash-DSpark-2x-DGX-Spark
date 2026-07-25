#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BASE_IMAGE="${BASE_IMAGE:-ghcr.io/anemll/dspark-vllm-gx10:0.1.1}"
OUTPUT_IMAGE="${OUTPUT_IMAGE:-ds4-anemll-warmup:local}"

docker build \
  --build-arg "BASE_IMAGE=$BASE_IMAGE" \
  --file "$SCRIPT_DIR/recipe/Dockerfile.anemll-warmup-overlay" \
  --tag "$OUTPUT_IMAGE" \
  "$SCRIPT_DIR"

docker run --rm --entrypoint /usr/bin/python3 "$OUTPUT_IMAGE" -c \
  "import vllm.model_executor.warmup.kernel_warmup as k; assert callable(k.kernel_warmup); print(k.__file__)"
