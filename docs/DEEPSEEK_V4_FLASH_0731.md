# DeepSeek V4 Flash GA 0731

This checkout promotes the GA checkpoint behind the existing DSpark route. The
route identity remains `deepseek-v4-flash-dspark` for callers that already use
it; the canonical served name is `deepseek-v4-flash-0731`.

## Immutable serving inputs

| Input | Value |
| --- | --- |
| Hugging Face model | `deepseek-ai/DeepSeek-V4-Flash-0731` |
| Tested Hub revision | `9e165c30e2704aec5d9d593cce3eebd58bbef1cb` |
| Runtime image | `ghcr.io/anemll/dspark-vllm-gx10:0.1.1` pinned to `sha256:a83948492cf13df455170fb42885f5ef4db54fefe0feff0f841ecbff464ac9d8` |
| Upstream recipe commit | `914c35bd7d5607560048e4467c3fdd42e892e297` |
| Canonical served name | `deepseek-v4-flash-0731` |
| Stable compatibility alias | `deepseek-v4-flash-dspark` |
| Topology | two DGX Spark ranks, tensor parallel size 2 |

The revision pin is required on both nodes. A moving Hub ref is not acceptable
for rollback, benchmark attribution, or model-serving evidence.

## Protected profile

The production-safe profile intentionally starts below the upstream six-slot
recipe until the internal canary proves memory and latency headroom:

```text
MAX_MODEL_LEN=1048576
MAX_NUM_SEQS=4
MAX_NUM_BATCHED_TOKENS=8192
GPU_MEMORY_UTILIZATION=0.80
MTP_NUM_TOKENS=5
VLLM_USE_BREAKABLE_CUDAGRAPH=0
kv_cache_dtype=nvfp4_ds_mla
```

MTP-5 is not an arbitrary tuning value: the GA checkpoint advertises a DSpark
block size of 5. The capture surface is `MAX_NUM_SEQS * (MTP_NUM_TOKENS + 1)`.

The local launcher retains the following safety behavior from the existing
deployment: worker-first startup, no independent container restart policy,
single lifecycle lock, host-guard local-rank stop, monitor capability checks,
fresh startup verification, and a bounded agent-shaped readiness request.

## Encoder and reasoning compatibility

The GA checkpoint contains `encoding/encoding_dsv4.py` in the Hub snapshot. The
compose command copies that file into the vLLM tokenizer package before import.
It also applies the upstream compatibility mapping for `low`, `high`, and
`max` reasoning effort to the tokenizer wrapper shipped in the 0.1.1 image.

`prepare-dspark-model-cache.sh` downloads and verifies the exact revision and
fails if the encoder or any indexed safetensor shard is missing. Do not treat a
successful model-weight load as proof that multi-turn roles, reasoning content,
tool calls, or argument JSON are correct.

## Promotion checks

Run these checks on the two-node canary before changing the serving target:

1. Validate the rendered compose profile on head and worker.
2. Start worker first, then head, with the lifecycle script.
3. Confirm `/v1/models`, a primary-name chat request, and a stable-alias chat
   request.
4. Run the protected four-way smoke and the single-stream recovery smoke.
5. Exercise low/high/max reasoning, multi-turn role boundaries, tool calls,
   malformed requests, and a long-context agent-shaped request.
6. Compare correctness and latency against the internal preview baseline.
7. Record image digest, Hub revision, rendered config hash, model-list output,
   smoke results, and recovery evidence before promotion.

The X post's throughput figures are useful capacity context, not a correctness
or safety gate. This repository does not claim local GA acceptance until the
checks above have been run and recorded.

## Benchmark helper

The reproducible streaming sweep is intentionally separate from the bounded
promotion smoke:

```bash
python3 scripts/benchmark-0731.py \
  --base-url http://127.0.0.1:8888/v1 \
  --model deepseek-v4-flash-0731 \
  --output results/deepseek-v4-flash-0731.json
```

It measures TTFT, prefill throughput, per-request decode throughput, and
aggregate decode throughput. Do not commit benchmark output that lacks the
model revision and runtime image identity.

## References

- [Upstream DSpark recipe](https://github.com/MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark)
- [GA checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731)
- [Announcement post](https://x.com/MiaAI_lab/status/2083326111144906836)
