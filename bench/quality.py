#!/usr/bin/env python3
"""Quality spot-check for comparing quantizations.

Not a benchmark suite -- a small, automatically-scored probe aimed at the
failure mode INT4 is most likely to show on this model: long reasoning chains
where small per-token errors compound. Run it against each profile and diff.

  python bench/quality.py --tag fp8  --json logs/quality-fp8.json
  python bench/quality.py --tag awq  --json logs/quality-awq.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cli"))
from qwen import read_server_config  # noqa: E402


def has_number(target: float, tol: float = 1e-6):
    """Accept if the final answer contains the expected number."""
    def check(text: str) -> bool:
        for raw in re.findall(r"-?\d[\d,]*\.?\d*", text.replace("$", "")):
            try:
                if abs(float(raw.replace(",", "")) - target) <= tol:
                    return True
            except ValueError:
                continue
        return False
    return check


def in_order(*needles: str):
    """Accept if the needles appear in this order, adjacent, on some line."""
    pattern = re.compile(r"\W+".join(re.escape(n) for n in needles), re.I)

    def check(text: str) -> bool:
        return bool(pattern.search(text))
    return check


# (name, prompt, checker). Answers are deterministic and checkable.
PROBES = [
    (
        "arith-chain",
        "A tank holds 4800 L. It drains at 37 L/min for 45 minutes, then is "
        "refilled at 52 L/min for 28 minutes, then drains again at 19 L/min "
        "for 61 minutes. How many litres remain? Give the final number alone "
        "on the last line.",
        has_number(4800 - 37 * 45 + 52 * 28 - 19 * 61),
    ),
    (
        "modular",
        "Compute 7^222 mod 13. Show your reasoning, then give the final "
        "number alone on the last line.",
        has_number(pow(7, 222, 13)),
    ),
    (
        "combinatorics",
        "How many distinct arrangements are there of the letters in "
        "MISSISSIPPI? Give the final number alone on the last line.",
        has_number(34650),
    ),
    (
        "word-logic",
        "Five houses in a row are painted red, blue, green, white, yellow. "
        "The green house is immediately left of the white house. The red "
        "house is first. The blue house is immediately right of the yellow "
        "house. The yellow house is not second. List the five colours in "
        "order, left to right, on the last line separated by spaces.",
        in_order("red", "green", "white", "yellow", "blue"),
    ),
    (
        "code-trace",
        "What does this print?\n\n"
        "```python\n"
        "xs = [3, 1, 4, 1, 5, 9, 2, 6]\n"
        "acc = 0\n"
        "for i, x in enumerate(xs):\n"
        "    if i % 2 == 0:\n"
        "        acc += x * i\n"
        "    else:\n"
        "        acc -= x\n"
        "print(acc)\n"
        "```\n"
        "Give the final number alone on the last line.",
        has_number(sum(x * i if i % 2 == 0 else -x
                       for i, x in enumerate([3, 1, 4, 1, 5, 9, 2, 6]))),
    ),
    (
        "instruction-following",
        "Reply with exactly three words, all lowercase, no punctuation, "
        "describing what a compiler does.",
        lambda t: len(t.strip().split()) == 3 and t.strip() == t.strip().lower(),
    ),
    (
        "unit-conversion",
        "A GPU reads 1.5 GiB of weights per generated token and has 864 GB/s "
        "of memory bandwidth. Using 1 GiB = 1.073741824 GB, what is the "
        "theoretical maximum tokens per second? Give the final number alone "
        "on the last line, rounded to the nearest integer.",
        has_number(round(864 / (1.5 * 1.073741824)), tol=1.5),
    ),
    (
        "long-context-recall",
        "Here is a list of facts:\n"
        + "\n".join(f"- Item {i} has serial number {i * 7919 % 10007}."
                    for i in range(1, 121))
        + "\n\nWhat is the serial number of Item 93? Give the number alone "
          "on the last line.",
        has_number(93 * 7919 % 10007),
    ),
]


async def run_probe(client: httpx.AsyncClient, url: str, headers: dict,
                    model: str, prompt: str, think: bool, max_tokens: int) -> str:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": think},
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    r = await client.post(f"{url}/chat/completions", headers=headers, json=body)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] or ""


async def main() -> int:
    default_url, default_key, default_model = read_server_config()
    p = argparse.ArgumentParser()
    p.add_argument("--url", default=default_url)
    p.add_argument("--api-key", default=default_key)
    p.add_argument("--model", default=default_model)
    p.add_argument("--tag", default="run")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--no-think", dest="think", action="store_false", default=True)
    p.add_argument("--json", type=Path)
    args = p.parse_args()

    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    rows = []
    passed = 0
    async with httpx.AsyncClient(timeout=1800.0) as client:
        for name, prompt, check in PROBES:
            try:
                answer = await run_probe(client, args.url, headers, args.model,
                                         prompt, args.think, args.max_tokens)
                ok = bool(check(answer))
            except Exception as exc:
                answer, ok = f"ERROR: {exc}", False
            passed += ok
            print(f"{'PASS' if ok else 'FAIL'}  {name}")
            if not ok:
                tail = answer.strip().splitlines()[-3:]
                for line in tail:
                    print(f"        {line[:100]}")
            rows.append({"probe": name, "passed": ok, "answer": answer})

    print(f"\n{args.tag}: {passed}/{len(PROBES)} passed")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(
            {"tag": args.tag, "passed": passed, "total": len(PROBES), "rows": rows},
            indent=2))
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
