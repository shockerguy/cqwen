#!/usr/bin/env python3
"""Benchmark the local Qwen3.6 server: prefill, decode, and concurrency.

  python bench/bench.py                    # default scenario sweep
  python bench/bench.py --concurrency 1 4 16
  python bench/bench.py --tag fp8-spec1 --json logs/bench-fp8-spec1.json

Decode rate is measured as completion_tokens / (total - ttft), so prefill time
is excluded. With speculative decoding on, the script also reports the draft
acceptance rate scraped from /metrics, which is what actually determines
whether MTP is paying for itself.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cli"))
from qwen import read_server_config  # noqa: E402

# A deterministic filler that tokenizes densely, used to build long prompts.
FILLER = (
    "The memory bandwidth of an accelerator bounds decode throughput for "
    "mixture-of-experts models because each generated token must read the "
    "active expert weights from device memory. "
)


@dataclass
class Result:
    scenario: str
    concurrency: int
    prompt_tokens: int
    completion_tokens: int
    ttft_p50: float
    ttft_p95: float
    decode_tok_s: float
    total_tok_s: float
    wall_s: float


def build_prompt(target_tokens: int) -> str:
    """Approximate a token budget; ~4 chars/token is close enough for Qwen."""
    if target_tokens <= 64:
        return "Explain why mixture-of-experts models decode faster than dense models of the same total size."
    reps = max(1, (target_tokens * 4) // len(FILLER))
    return (
        FILLER * reps
        + "\n\nSummarize the passage above in exactly three sentences."
    )


async def one_request(
    client: httpx.AsyncClient, url: str, headers: dict, body: dict
) -> tuple[float, float, int, int]:
    """Returns (ttft, total, prompt_tokens, completion_tokens)."""
    start = time.perf_counter()
    ttft = 0.0
    prompt_tokens = completion_tokens = 0

    async with client.stream("POST", url, headers=headers, json=body) as resp:
        if resp.status_code != 200:
            await resp.aread()
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if usage := chunk.get("usage"):
                prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                completion_tokens = usage.get("completion_tokens", completion_tokens)
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                if (delta.get("content") or delta.get("reasoning_content")) and not ttft:
                    ttft = time.perf_counter() - start
    return ttft, time.perf_counter() - start, prompt_tokens, completion_tokens


async def run_scenario(
    base_url: str,
    headers: dict,
    model: str,
    name: str,
    prompt_tokens: int,
    max_tokens: int,
    concurrency: int,
    think: bool,
) -> Result:
    prompt = build_prompt(prompt_tokens)
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": think},
        "max_tokens": max_tokens,
        # Greedy so every run generates comparable work.
        "temperature": 0.0,
        "ignore_eos": True,
    }
    url = f"{base_url}/chat/completions"

    async with httpx.AsyncClient(timeout=1800.0) as client:
        wall_start = time.perf_counter()
        results = await asyncio.gather(
            *(one_request(client, url, headers, body) for _ in range(concurrency))
        )
        wall = time.perf_counter() - wall_start

    ttfts = sorted(r[0] for r in results)
    decode_rates = [
        r[3] / (r[1] - r[0]) for r in results if r[1] > r[0] and r[3]
    ]
    total_completion = sum(r[3] for r in results)

    return Result(
        scenario=name,
        concurrency=concurrency,
        prompt_tokens=results[0][2],
        completion_tokens=results[0][3],
        ttft_p50=statistics.median(ttfts),
        ttft_p95=ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))],
        decode_tok_s=statistics.median(decode_rates) if decode_rates else 0.0,
        total_tok_s=total_completion / wall if wall else 0.0,
        wall_s=wall,
    )


async def spec_acceptance(base_url: str, headers: dict) -> dict | None:
    """Scrape speculative decoding counters from the Prometheus endpoint."""
    metrics_url = base_url.rsplit("/v1", 1)[0] + "/metrics"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            text = (await client.get(metrics_url, headers=headers)).text
    except Exception:
        return None

    def total(metric: str) -> float:
        return sum(
            float(m.group(1))
            for m in re.finditer(rf"^vllm:{metric}(?:\{{[^}}]*\}})?\s+([0-9.e+-]+)$",
                                 text, re.M)
        )

    drafts = total("spec_decode_num_draft_tokens_total")
    accepted = total("spec_decode_num_accepted_tokens_total")
    if drafts <= 0:
        return None
    return {"draft_tokens": drafts, "accepted_tokens": accepted,
            "acceptance_rate": accepted / drafts}


async def main() -> int:
    default_url, default_key, default_model = read_server_config()
    p = argparse.ArgumentParser()
    p.add_argument("--url", default=default_url)
    p.add_argument("--api-key", default=default_key)
    p.add_argument("--model", default=default_model)
    p.add_argument("--tag", default="run", help="label for this configuration")
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--think", action="store_true",
                   help="benchmark with reasoning mode on (default off, for stable token counts)")
    p.add_argument("--json", type=Path, help="write raw results here")
    args = p.parse_args()

    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    print(f"{'scenario':<22}{'conc':>5}{'in':>8}{'out':>6}"
          f"{'ttft p50':>10}{'ttft p95':>10}{'decode/s':>10}{'total/s':>10}")
    print("-" * 81)

    results: list[Result] = []

    # Warmup so torch.compile / cudagraph replay costs do not land in the numbers.
    await run_scenario(args.url, headers, args.model, "warmup", 64, 32, 1, args.think)

    for prompt_tokens, label in ((64, "short-prompt"), (8192, "8k-prefill")):
        for conc in args.concurrency:
            r = await run_scenario(args.url, headers, args.model, label,
                                   prompt_tokens, args.max_tokens, conc, args.think)
            results.append(r)
            print(f"{r.scenario:<22}{r.concurrency:>5}{r.prompt_tokens:>8}"
                  f"{r.completion_tokens:>6}{r.ttft_p50:>9.3f}s{r.ttft_p95:>9.3f}s"
                  f"{r.decode_tok_s:>10.1f}{r.total_tok_s:>10.1f}")

    spec = await spec_acceptance(args.url, headers)
    if spec:
        print(f"\nspeculative decoding: {spec['acceptance_rate'] * 100:.1f}% of "
              f"{spec['draft_tokens']:.0f} draft tokens accepted")
    else:
        print("\nspeculative decoding: not active")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(
            {"tag": args.tag, "spec": spec, "results": [asdict(r) for r in results]},
            indent=2))
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
