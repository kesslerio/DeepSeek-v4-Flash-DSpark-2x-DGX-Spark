# Setup — GA 0731 two-node serving and historical A/B notes

## Hardware / fabric

- 4× NVIDIA DGX Spark (GB10, SM121, 128 GB unified each), 200 Gb RoCE fabric.
- Two independent **TP=2** replicas (one GPU per node, 2 nodes per replica).
- Fabric interface `enp1s0f1np1`, HCA `rocep1s0f1`, `NCCL_IB_GID_INDEX=3`.

## Model (same weights for both replicas)

| | |
|---|---|
| Model | `deepseek-ai/DeepSeek-V4-Flash-0731` at revision `9e165c30e2704aec5d9d593cce3eebd58bbef1cb` (MLA + sparse indexer, FP8 weights, DSpark block size 5) |
| KV cache | `nvfp4_ds_mla` |
| Speculative | `{"method":"dspark","num_speculative_tokens":5}` |
| Context | `max-model-len 1048576` (protected GA profile; lower locally for smoke tests if needed) |

> Historical A/B notes below refer to earlier preview recipes. The current GA
> lane serves the **same** pinned DeepSeek-V4-Flash-0731 weights on both ranks.
> The ranks differ
> only in **packaging/launch recipe** (and, for B, the concurrency patch). There is
> no separate "rafael model" vs "tonyd2wild model" — same checkpoint, two recipes.

## Runtime image (both)

The historical runtime was `vllm-dspark-runtime:clean` — a **thin overlay** (`COPY` the DSpark vLLM source files
+ `py_compile`) on the prebuilt base `ghcr.io/bjk110/vllm-spark:unholy-fusion-prod-ready`
(mirror of `aidendle94/sparkrun-vllm-ds4-gb10:production-ready`, the "unholy-fusion"
build carrying the B12X MoE kernels for GB10). The DSpark overlay source is Rafael
Caricio's integration; the TonyD2Wild repo vendors those same files.

## Replica A — Rafael Caricio stack (control, unpatched)

| | |
|---|---|
| Repo | `rafaelcaricio/spark_vllm_docker` + `rafaelcaricio/vllm` (fork `codex/dspark-harness-integration`) |
| Nodes | head `10.100.10.4:8000`, worker `10.100.10.1` |
| Launch | compose + `unholy` entrypoint + a wrapper that rewrites `method:mtp → dspark` at start |
| `max-num-seqs` | 1 (control) |
| Single-stream | ~52–54 tok/s |

## Replica B — TonyD2Wild packaged recipe (frontier sandbox, **patched**)

| | |
|---|---|
| Repo | `tonyd2wild/DeepSeek-v4-Flash-DSpark-60-tok-s-900K-ctx-2x-DGX-Spark` (vendors Rafael's overlay; MiaAI-Lab worker-first launch) |
| Nodes | head `10.100.10.2:8888`, worker `10.100.10.3` |
| Launch | self-contained compose, direct `vllm serve ... method:dspark`, worker-first start script |
| `max-num-seqs` | swept 1 → 16 (with this patch) |
| Single-stream | ~52 tok/s |

---

## Step-by-step (applies to anyone's DSpark + DeepSeek-V4 setup)

1. **Stand up a working DSpark replica** using either recipe above (build
   `vllm-dspark-runtime:clean`, copy the model, configure `.env`, launch
   worker-first). Confirm single-stream works at `max-num-seqs=1`.

2. **Apply the patch** to your overlay checkout (the dir containing `vllm/`):
   ```bash
   git apply -p1 patches/keys-concurrency.patch
   ```

3. **Rebuild the runtime image on every node** (the overlay is baked at build time):
   ```bash
   ./build-dspark-vllm-runtime.sh      # builds head + worker
   ```

4. **Configure for concurrency** in your `.env`:
   ```
   MAX_NUM_SEQS=16
   VLLM_DSPARK_GPU_REJECTED_CONTEXT_MASK=1   # required for the ragged path
   ```

5. **Restart worker-first**, wait for `/v1/models` → 200 (~5 min: load + cudagraph).

6. **Verify** with the included smoke test (or any OpenAI-compatible client):
   ```bash
   ./smoke-deepseek-v4-flash-dspark.sh
   curl -fsS http://<head>:<port>/v1/models
   ```

7. **Scale out (optional):** run a second patched TP=2 replica and put a
   least-connections router in front for ~2× aggregate / concurrency.
