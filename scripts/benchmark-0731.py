#!/usr/bin/env python3
"""Measure the GA 0731 OpenAI-compatible endpoint without extra packages."""

import argparse
import asyncio
import json
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path


MODEL_REVISION = "9e165c30e2704aec5d9d593cce3eebd58bbef1cb"
CANONICAL_MODEL = "deepseek-ai/DeepSeek-V4-Flash-0731"
SUPPORTED_SERVED_MODELS = ("deepseek-v4-flash-0731", "deepseek-v4-flash-dspark")
RUNTIME_IMAGE = (
    "ghcr.io/anemll/dspark-vllm-gx10@"
    "sha256:a83948492cf13df455170fb42885f5ef4db54fefe0feff0f841ecbff464ac9d8"
)


def request_json(url: str, body: dict, timeout: float = 3600) -> dict:
    encoded = json.dumps(body).encode()
    for attempt in range(4):
        request = urllib.request.Request(
            url,
            data=encoded,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.URLError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def get_json(url: str, timeout: float = 30) -> dict:
    for attempt in range(4):
        request = urllib.request.Request(url)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.URLError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def verify_model_contract(base_url: str) -> list[str]:
    payload = get_json(f"{base_url.rstrip('/')}/models")
    ids = sorted(str(item["id"]) for item in payload.get("data", []))
    missing = sorted(set(SUPPORTED_SERVED_MODELS) - set(ids))
    if missing:
        raise RuntimeError(
            "endpoint does not advertise the pinned served-model contract; "
            f"missing={','.join(missing)} advertised={','.join(ids)}"
        )
    return ids


def tokenize_url(base_url: str) -> str:
    return base_url.removesuffix("/v1") + "/tokenize"


def build_prompt(base_url: str, model: str, target: int, nonce: str) -> str:
    unit = "benchmark context datum "
    text = f"unique request {nonce} " + unit * max(1, target // 3)
    while True:
        result = request_json(tokenize_url(base_url), {"model": model, "prompt": text})
        count = int(result.get("count", 0))
        if count >= target:
            return text
        text += unit * max(1, (target - count) // 3)


def stream_one(base_url: str, model: str, prompt: str) -> dict:
    instruction = "\nReturn exactly 128 numbered lowercase English words, then stop."
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt + instruction}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.6,
        "top_p": 0.95,
    }
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    first_token = None
    usage = None
    output_parts = []
    with urllib.request.urlopen(request, timeout=3600) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            choices = event.get("choices") or []
            delta = choices[0].get("delta", {}) if choices else {}
            if first_token is None and any(
                delta.get(key) for key in ("content", "reasoning", "reasoning_content")
            ):
                first_token = time.perf_counter()
            output_parts.append(delta.get("reasoning") or delta.get("reasoning_content") or "")
            output_parts.append(delta.get("content") or "")
            if event.get("usage"):
                usage = event["usage"]
    finished = time.perf_counter()
    first = first_token or finished
    if usage:
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        output_tokens = int(usage.get("completion_tokens", 0))
    else:
        measured = request_json(
            tokenize_url(base_url),
            {"model": model, "prompt": "".join(output_parts)},
        )
        prompt_tokens = 0
        output_tokens = int(measured.get("count", 0))
    return {
        "ttft_s": first - started,
        "elapsed_s": finished - started,
        "prompt_tokens": prompt_tokens,
        "prefill_tok_s": prompt_tokens / max(0.001, first - started),
        "output_tokens": output_tokens,
        "output_tok_s": output_tokens / max(0.001, finished - first),
    }


async def run_case(base_url: str, model: str, prompt_tokens: int, concurrency: int) -> dict:
    prompts = await asyncio.gather(
        *(
            asyncio.to_thread(
                build_prompt,
                base_url,
                model,
                prompt_tokens,
                f"p{prompt_tokens}-c{concurrency}-r{index}",
            )
            for index in range(concurrency)
        )
    )
    started = time.perf_counter()
    results = await asyncio.gather(
        *(asyncio.to_thread(stream_one, base_url, model, prompt) for prompt in prompts)
    )
    elapsed = time.perf_counter() - started
    total = sum(item["output_tokens"] for item in results)
    return {
        "target_prompt_tokens": prompt_tokens,
        "concurrency": concurrency,
        "elapsed_s": elapsed,
        "aggregate_tok_s": total / max(0.001, elapsed),
        "median_ttft_s": statistics.median(item["ttft_s"] for item in results),
        "median_prefill_tok_s": statistics.median(
            item["prefill_tok_s"] for item in results
        ),
        "median_output_tok_s": statistics.median(
            item["output_tok_s"] for item in results
        ),
        "requests": results,
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    parser.add_argument("--model", choices=SUPPORTED_SERVED_MODELS, default=SUPPORTED_SERVED_MODELS[0])
    parser.add_argument("--prompt-lengths", default="256,2048,8192,32768,131072")
    parser.add_argument("--concurrency", default="1,2,4")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    served_model_ids = verify_model_contract(args.base_url)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "model": args.model,
        "canonical_model": CANONICAL_MODEL,
        "model_revision": MODEL_REVISION,
        "runtime_image": RUNTIME_IMAGE,
        "base_url": args.base_url,
        "served_model_ids": served_model_ids,
        "cases": [],
    }
    for prompt_tokens in (int(value) for value in args.prompt_lengths.split(",")):
        for concurrency in (int(value) for value in args.concurrency.split(",")):
            case = await run_case(args.base_url, args.model, prompt_tokens, concurrency)
            report["cases"].append(case)
            output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
            print(json.dumps(case, sort_keys=True), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
