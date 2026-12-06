#!/usr/bin/env python
"""One LLM call through the call registry (llm/adhoc.py).

    scripts/llm-ask --model kimi-k3 "프롬프트"
    scripts/llm-ask --model deepseek-flash --system "번역가" < input.txt

The answer goes to stdout; model, tokens and estimated cost go to stderr.
Exit 1 when the call failed or the output was cut short.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("prompt", nargs="?", help="omit to read the prompt from stdin")
    p.add_argument("--model", required=True)
    p.add_argument("--system")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--label", help="audit label (default: llm_ask.py)")
    args = p.parse_args(argv)

    prompt = args.prompt if args.prompt is not None else sys.stdin.read()
    if not prompt.strip():
        p.error("empty prompt")

    from llm import adhoc

    answer = adhoc.ask(prompt, model=args.model, system=args.system, label=args.label,
                       max_tokens=args.max_tokens, timeout=args.timeout)
    if answer.text:
        print(answer.text)
    cost = "unknown" if answer.cost_usd is None else f"${answer.cost_usd:.5f}"
    print(f"[llm-ask] {answer.model}: in {answer.usage.get('tokens_in', 0)}, "
          f"out {answer.usage.get('tokens_out', 0)}, est. {cost}, {answer.latency_ms} ms",
          file=sys.stderr)
    if not answer.ok:
        reason = answer.error or ("output truncated at --max-tokens" if answer.truncated else "empty")
        print(f"[llm-ask] FAILED ({answer.error_kind or 'truncated'}): {reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
