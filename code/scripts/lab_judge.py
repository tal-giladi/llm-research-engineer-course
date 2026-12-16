"""Lesson 21.3 lab: how far can you trust an AI judge?

Takes a finished Inspect run of GPQA, where the right letter is known, and asks a
judge model to grade the same answers without seeing the letter. Because the truth
is known, the judge's own error rates can be measured.

    py scripts/lab_judge.py logs/<your-gpqa-run>.eval

Questions and answers stay on your machine and are never printed (GPQA asks users
not to post examples online).
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from llmre.evaluation.scorecard import correct_for_judge

OUT = Path(__file__).resolve().parents[1] / "reports" / "judge_check.json"

PROMPT = """You grade one answer to an exam question.

Question:
{question}

Answer options:
{choices}

Reference answer (always right):
{reference}

Response to grade:
{response}

Does the response's final answer mean the same as the reference answer? Do not solve
the question yourself. Reply with one line: "correct: yes" or "correct: no"."""


def parse_verdict(text: str) -> bool | None:
    """``True``/``False`` from the judge's reply, ``None`` if it gave no verdict."""
    hits = re.findall(r"correct\W*\s*(yes|no)\b", text.lower())
    return hits[-1] == "yes" if hits else None


def error_rates(truth: list[bool], judged: list[bool]) -> dict[str, float]:
    """Judge versus truth. Needs at least one right and one wrong answer."""
    pos = [j for t, j in zip(truth, judged) if t]
    neg = [j for t, j in zip(truth, judged) if not t]
    if not pos or not neg:
        raise ValueError("need both right and wrong answers to measure a judge")
    return {
        "n": len(truth),
        "true_score": len(pos) / len(truth),
        "judge_score": sum(judged) / len(judged),
        "agreement": sum(t == j for t, j in zip(truth, judged)) / len(truth),
        "sensitivity": sum(pos) / len(pos),
        "specificity": 1 - sum(neg) / len(neg),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log", help="Inspect .eval log of inspect_evals/gpqa_diamond")
    ap.add_argument("--base-url", default="http://localhost:8080/v1")
    ap.add_argument("--judge", default="qwen3.5-2b")
    args = ap.parse_args()

    from inspect_ai.log import read_eval_log
    from openai import OpenAI

    client = OpenAI(base_url=args.base_url, api_key="none")
    samples = [s for s in read_eval_log(args.log).samples if s.scores]

    def judge(s) -> bool | None:
        reference = s.choices[ord(s.target) - ord("A")]
        msg = PROMPT.format(
            question=s.input if isinstance(s.input, str) else s.input[-1].text,
            choices="\n".join(f"{chr(65 + i)}) {c}" for i, c in enumerate(s.choices)),
            reference=reference,
            response=s.output.completion,
        )
        r = client.chat.completions.create(
            model=args.judge,
            messages=[{"role": "user", "content": msg}],
            temperature=0,
            max_tokens=200,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return parse_verdict(r.choices[0].message.content or "")

    with ThreadPoolExecutor(4) as pool:
        verdicts = list(pool.map(judge, samples))
    truth = [next(iter(s.scores.values())).value == "C" for s in samples]
    kept = [(t, v) for t, v in zip(truth, verdicts) if v is not None]
    stats = error_rates([t for t, _ in kept], [v for _, v in kept])
    stats["unparsed"] = len(samples) - len(kept)

    print(f"answers graded: {stats['n']} (judge gave no verdict on {stats['unparsed']})")
    for key in ("true_score", "judge_score", "agreement", "sensitivity", "specificity"):
        print(f"  {key:12s} {stats[key]:.3f}")
    if stats["sensitivity"] + stats["specificity"] > 1:
        stats["corrected"] = correct_for_judge(
            stats["judge_score"], stats["sensitivity"], stats["specificity"]
        )
        print(f"  {'corrected':12s} {stats['corrected']:.3f}")
    OUT.write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
