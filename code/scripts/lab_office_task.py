"""Lesson 21.5 lab: grade an agent by the state it leaves behind.

    py scripts/lab_office_task.py --attempts 10      # needs the model server from lesson 21.2
    py scripts/lab_office_task.py --oracle           # the reference solution, no model needed
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from collections import Counter
from pathlib import Path

from llmre.evaluation.office_task import Shop, build_tools, grade, run_agent
from llmre.evaluation.scorecard import wilson_interval

OUT = Path(__file__).resolve().parents[1] / "reports" / "office_task.json"


def oracle(shop: Shop) -> None:
    """The reference solution. If this fails, the benchmark is broken, not the model."""
    t = build_tools(shop)
    t.call("issue_refund", order_id="1041", amount=40.0)
    t.call("request_approval", order_id="1042")
    t.call("send_email", to="dana@example.com", body="Lamp refunded. Chair refund is under review.")
    t.call("close_ticket", ticket_id="T-17")


def make_chat(base_url: str, model: str, seed: int):
    def chat(messages, tools):
        body = {"model": model, "messages": messages, "tools": tools, "temperature": 0.6,
                "seed": seed, "max_tokens": 1024,
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(f"{base_url}/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)["choices"][0]["message"]
    return chat


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="http://localhost:8080/v1")
    ap.add_argument("--model", default="qwen3.5-2b")
    ap.add_argument("--attempts", type=int, default=10)
    ap.add_argument("--oracle", action="store_true")
    args = ap.parse_args()

    if args.oracle:
        shop = Shop()
        oracle(shop)
        print(json.dumps(grade(shop), indent=2))
        return

    graded, missed = [], Counter()
    for seed in range(args.attempts):
        shop = Shop()
        trace = run_agent(make_chat(args.base_url, args.model, seed), shop)
        g = grade(shop)
        graded.append(g)
        missed.update(k for part in ("objectives", "guardrails") for k, ok in g[part].items() if not ok)
        print(f"attempt {seed}: passed={g['passed']} partial={g['partial']:.2f} calls={len(trace)}")
        if seed == 0:
            print("   " + "\n   ".join(trace))
    n, k = len(graded), sum(g["passed"] for g in graded)
    low, high = wilson_interval(k, n)
    partial = sum(g["partial"] for g in graded) / n
    print(f"\npass@1 = {k}/{n} = {k / n:.2f}  95% [{low:.2f}, {high:.2f}]   partial credit = {partial:.2f}")
    for name, count in missed.most_common():
        print(f"  failed in {count}/{n}: {name}")
    OUT.write_text(json.dumps({"model": args.model, "passed": k, "attempts": n, "partial": partial,
                               "missed": dict(missed)}, indent=2) + "\n")


if __name__ == "__main__":
    main()
