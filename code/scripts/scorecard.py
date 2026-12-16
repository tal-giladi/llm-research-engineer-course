"""Lesson 21.6: one page with every score and the settings that produced it.

    py scripts/scorecard.py --model qwen3.5-2b --gpqa logs/run.eval --harbor jobs/<job> --office
    py scripts/scorecard.py --model capstone --base

Pass only what you ran. The scorecard is written to ``reports/scorecard_<model>.md``.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from llmre.evaluation.scorecard import Result, render_scorecard, repeated_score, wilson_interval

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def interval(trials: list[list[float]]) -> tuple[float, float, float]:
    """Score and 95% interval: Wilson for one attempt per task, between-task error otherwise."""
    if all(len(t) == 1 for t in trials):
        k, n = sum(t[0] for t in trials), len(trials)
        return (k / n, *wilson_interval(int(k), n))
    mean, se = repeated_score(trials)
    return mean, max(0.0, mean - 1.96 * se), min(1.0, mean + 1.96 * se)


def base_results(model: str) -> list[Result]:
    """Scores saved by lab_base_benchmarks.py."""
    rows = json.loads((REPORTS / "base_benchmarks.json").read_text())[model]
    return [
        Result(r["task"], r["metric"], r["score"], r["low"], r["high"], r["n"], r["n_total"], 1,
               r["harness"], "0-shot, log-likelihood", "exact match", r["chance"],
               f"{r['truncated']:.1%} of prompts truncated" if r.get("truncated") else "")
        for r in rows
    ]


def gpqa_result(path: str) -> Result:
    """Score from an Inspect log of inspect_evals/gpqa_diamond."""
    from inspect_ai.log import read_eval_log

    log = read_eval_log(path)
    by_task: dict[str, list[float]] = {}
    cut = 0
    for s in log.samples:
        by_task.setdefault(str(s.id), []).append(float(next(iter(s.scores.values())).value == "C"))
        cut += s.output.stop_reason == "max_tokens"
    trials = list(by_task.values())
    g = log.eval.model_generate_config.model_copy()
    if log.plan and log.plan.config:
        g = log.plan.config
    style = "chain of thought" if log.eval.task_args.get("cot", True) else "letter only"
    return Result("GPQA", "Diamond", *interval(trials), len(trials), 198, len(trials[0]),
                  f"Inspect {log.eval.packages.get('inspect_ai', '?')}",
                  f"{style}, temperature {g.temperature}, max {g.max_tokens} tokens",
                  "letter match", 0.25, f"{cut} answers cut off at the token limit")


def harbor_result(job: str, n_total: int) -> Result:
    """Score from a Harbor job folder (Terminal-Bench)."""
    trials: dict[str, list[float]] = {}
    agent, errors = "?", 0
    for p in sorted(Path(job).glob("*/result.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        rewards = (r.get("verifier_result") or {}).get("rewards") or {}
        errors += bool(r.get("exception_info"))
        trials.setdefault(r["task_name"], []).append(float(rewards.get("reward", 0.0)))
        agent = r["agent_info"]["name"]
    if not trials:
        raise SystemExit(f"no finished trials in {job}")
    ts = list(trials.values())
    return Result("Terminal-Bench", "4.x", *interval(ts), len(ts), n_total, len(ts[0]),
                  f"Harbor, agent {agent}", "see the job's config.json", "task's own tests",
                  None, f"{errors} trials ended with an error")


def office_result() -> Result:
    r = json.loads((REPORTS / "office_task.json").read_text())
    k, n = r["passed"], r["attempts"]
    return Result("Office task", "course", k / n, *wilson_interval(k, n), 1, 1, n,
                  "llmre office_task", "temperature 0.6, 15 turns", "final state",
                  None, f"partial credit {r['partial']:.2f}; one task, so this covers only luck between attempts")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--base", action="store_true", help="include HellaSwag and ARC")
    ap.add_argument("--gpqa", metavar="LOG")
    ap.add_argument("--harbor", metavar="JOB_DIR")
    ap.add_argument("--harbor-total", type=int, default=66, help="tasks in the full benchmark")
    ap.add_argument("--office", action="store_true")
    args = ap.parse_args()

    results: list[Result] = []
    if args.base:
        results += base_results(args.model)
    if args.gpqa:
        results.append(gpqa_result(args.gpqa))
    if args.harbor:
        results.append(harbor_result(args.harbor, args.harbor_total))
    if args.office:
        results.append(office_result())
    if not results:
        ap.error("nothing to report: pass --base, --gpqa, --harbor or --office")

    text = render_scorecard(args.model, date.today().isoformat(), results)
    out = REPORTS / f"scorecard_{args.model.replace('/', '_')}.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
