# Environment matrix

The protected GA path uses the prebuilt Anemll image:

```text
ghcr.io/anemll/dspark-vllm-gx10:0.1.1
```

The protected `.env.dspark.example` resolves that tag to the arm64 digest
`sha256:a83948492cf13df455170fb42885f5ef4db54fefe0feff0f841ecbff464ac9d8`.

The default compose file only passes runtime settings used by that image and
the local lifecycle guard. Historical Stage-C overlay switches are isolated in
`docker-compose.stage-c.override.yml`; do not add them to the GA path just to
silence or reproduce an old benchmark.

## Default GA path

The important serving inputs are:

| Variable | Protected value | Purpose |
| --- | --- | --- |
| `DSPARK_MODEL` | `deepseek-ai/DeepSeek-V4-Flash-0731` | GA checkpoint |
| `DSPARK_MODEL_REVISION` | `9e165c30e2704aec5d9d593cce3eebd58bbef1cb` | immutable Hub snapshot |
| `SERVED_MODEL_NAME` | `deepseek-v4-flash-0731` | canonical API name |
| `SERVED_MODEL_COMPAT_ALIAS` | `deepseek-v4-flash-dspark` | stable caller alias |
| `MTP_NUM_TOKENS` | `5` | GA DSpark block size |
| `VLLM_USE_BREAKABLE_CUDAGRAPH` | `0` | regular CUDA graph path |
| `VLLM_USE_FLASHINFER_SAMPLER` | `1` | sampler implementation |
| `VLLM_USE_B12X_MOE` | `1` | GB10 MoE path |
| `CUTE_DSL_ARCH` | `sm_121a` | GB10 CuTeDSL target |

`VLLM_HOST`, `VLLM_PORT`, `DSPARK_MODEL`, and the served names are compose
substitution variables; they are not a substitute for model provenance. The
launcher rejects an unpinned checkpoint, unexpected model id, or unexpected
served names.

## Stage-C-only path

The following settings belong only in the optional Stage-C override and are
not part of the protected GA image contract:

```text
VLLM_USE_B12X_WO_PROJECTION
VLLM_DSPARK_CONFIDENCE_THRESHOLD
VLLM_DSPARK_CONFIDENCE_SCHEDULER
VLLM_DSPARK_LOCAL_ARGMAX
VLLM_DSPARK_REPLICATE_MARKOV_W1
VLLM_DSPARK_FUSED_MARKOV_ARGMAX
VLLM_DSPARK_GPU_REJECTED_CONTEXT_MASK
VLLM_DSPARK_REFERENCE_KV_QUANT_DEQUANT
VLLM_DSPARK_HARDWARE_SCHEDULER_EARLY_STOP
VLLM_DSV4_B12X_COMPRESSED_MLA
VLLM_DSV4_DSPARK_DEFER_TARGET_CAPTURE
VLLM_DSV4_DSPARK_DEFER_TARGET_CAPTURE_EXACT
DSPARK_SLOT_CLAMP
B12X_W4A16_TC_DECODE
```

Use the override only with the historical locally built image:

```bash
docker compose --env-file .env.dspark \
  -f docker-compose.dspark.yml \
  -f docker-compose.stage-c.override.yml \
  up -d
```

Do not use the Stage-C override during GA promotion. An environment variable
being accepted by compose does not prove that the runtime image registered or
honors it.

## Cache preparation

Run `prepare-dspark-model-cache.sh` on both nodes. It downloads with the exact
Hub revision, verifies every shard in `model.safetensors.index.json`, and
requires `encoding/encoding_dsv4.py`. Keep serving offline after both caches
are complete so an accidental Hub update cannot alter a canary.
